"""Predict canonical action logits and relative outcome logits."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional


class ResidualBlock(nn.Module):
    """Refine the spatial features while preserving a skip connection."""

    def __init__(self, channels: int, *, global_pooling: bool = False) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.global_pool = (
            nn.Linear(2 * channels, channels) if global_pooling else None
        )
        if self.global_pool is not None:
            nn.init.zeros_(self.global_pool.weight)
            nn.init.zeros_(self.global_pool.bias)

    def forward(self, features: Tensor) -> Tensor:
        residual = self.layers(features)
        if self.global_pool is not None:
            mean = residual.mean(dim=(2, 3))
            # The indexed maximum sends the gradient to one fixed location.
            maximum = residual.flatten(2).max(dim=2).values
            bias = self.global_pool(torch.cat((mean, maximum), dim=1))
            residual = residual + bias[:, :, None, None]
        return (features + residual).relu()


class Network(nn.Module):
    """Use the same weights on all board sizes in the NN encoding."""

    def __init__(
        self,
        blocks: int,
        channels: int,
        *,
        aux_opponent_policy: bool = False,
        aux_moves_left: bool = False,
        global_pooling: int = 0,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(16, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            *(
                ResidualBlock(
                    channels,
                    global_pooling=(
                        global_pooling > 0 and index % global_pooling == 0
                    ),
                )
                for index in range(1, blocks + 1)
            ),
        )
        self.policy = nn.Conv2d(channels, 3, 1)
        self.pass_logit = nn.Linear(channels, 1)
        self.value = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.ReLU(),
            nn.Linear(channels, 5),
        )
        self.opponent_policy = (
            nn.Conv2d(channels, 3, 1) if aux_opponent_policy else None
        )
        self.opponent_pass_logit = (
            nn.Linear(channels, 1) if aux_opponent_policy else None
        )
        self.moves_left = (
            nn.Linear(2 * channels, 1) if aux_moves_left else None
        )

    def forward(
        self, features: Tensor, *, auxiliary: bool = False
    ) -> (
        tuple[Tensor, Tensor]
        | tuple[Tensor, Tensor, Tensor | None, Tensor | None]
    ):
        """Predict policy and value, with optional logits for training."""
        spatial = self.trunk(features)
        mean = spatial.mean(dim=(2, 3))
        maximum = spatial.amax(dim=(2, 3))
        policy = torch.cat(
            (self.policy(spatial).flatten(1), self.pass_logit(mean)), dim=1
        )
        pooled = torch.cat((mean, maximum), dim=1)
        value = self.value(pooled)
        if not auxiliary:
            return policy, value
        opponent = None
        if self.opponent_policy is not None:
            assert self.opponent_pass_logit is not None
            opponent = torch.cat(
                (
                    self.opponent_policy(spatial).flatten(1),
                    self.opponent_pass_logit(mean),
                ),
                dim=1,
            )
        moves_left = (
            self.moves_left(pooled).squeeze(1)
            if self.moves_left is not None
            else None
        )
        return policy, value, opponent, moves_left


def masked_log_softmax(logits: Tensor, legal_mask: Tensor) -> Tensor:
    """Normalize in FP32 and give illegal actions zero probability."""
    mask = legal_mask.bool()
    legal_logits = logits.float().masked_fill(~mask, -torch.inf)
    legal_logits = legal_logits.masked_fill(~mask.any(dim=1, keepdim=True), 0)
    return legal_logits.log_softmax(dim=1).masked_fill(~mask, -torch.inf)


@dataclass(frozen=True)
class Losses:
    """Hold the training loss and the diagnostics for one batch."""

    policy: Tensor
    value: Tensor
    policy_entropy: Tensor
    value_accuracy: Tensor
    value_result: Tensor

    @property
    def total(self) -> Tensor:
        return self.policy + self.value


def training_loss(
    policy_logits: Tensor,
    value_logits: Tensor,
    legal_mask: Tensor,
    visits: Tensor,
    outcome: Tensor,
    *,
    root_value: Tensor | None = None,
    value_mix: float = 0.0,
) -> Losses:
    """Score the visit and outcome targets using cross-entropy."""
    mask = legal_mask.bool()
    log_probs = masked_log_softmax(policy_logits, mask)
    safe_logs = log_probs.masked_fill(~mask, 0)
    legal_rows = mask.any(dim=1).sum().clamp_min(1)
    policy = -(visits * safe_logs).sum() / legal_rows
    value, value_result = _value_losses(
        value_logits.float(), outcome, root_value, value_mix
    )
    with torch.no_grad():
        entropy = -(log_probs.exp() * safe_logs).sum() / legal_rows
        accuracy = (value_logits.argmax(dim=1) == outcome).float().mean()
    return Losses(policy, value, entropy, accuracy, value_result)


def _value_losses(
    logits: Tensor,
    outcome: Tensor,
    root_value: Tensor | None,
    value_mix: float,
) -> tuple[Tensor, Tensor]:
    if root_value is None or value_mix == 0:
        value = functional.cross_entropy(logits, outcome)
        return value, value.detach()
    result = functional.cross_entropy(logits, outcome, reduction="none")
    search = functional.cross_entropy(logits, root_value, reduction="none")
    mixed = torch.where(
        root_value.any(dim=1), result.lerp(search, value_mix), result
    )
    return mixed.mean(), result.detach().mean()


def opponent_policy_loss(
    logits: Tensor, legal_mask: Tensor, target: Tensor
) -> Tensor:
    """Score replies over the next position's legal actions and valid rows."""
    mask = legal_mask.bool()
    safe_logs = masked_log_softmax(logits, mask).masked_fill(~mask, 0)
    legal_rows = mask.any(dim=1).sum().clamp_min(1)
    return -(target * safe_logs).sum() / legal_rows


def moves_left_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Regress normalized plies with a sigmoid, ignoring missing targets."""
    missing = target < 0
    prediction = logits.float().masked_fill(missing, 0).sigmoid()
    error = (prediction - target).masked_fill(missing, 0)
    return error.square().sum() / (~missing).sum().clamp_min(1)
