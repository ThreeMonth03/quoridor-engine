"""Run a folded network snapshot for native search and self-play."""

from bisect import bisect_left
from collections.abc import Callable
from copy import deepcopy
from typing import Self

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn.utils import fuse_conv_bn_eval

from quoridor.nn.config import InferenceConfig, ModelConfig
from quoridor.nn.model import Network

type Evaluation = tuple[NDArray[np.float32], NDArray[np.float32]]
type Evaluate = Callable[[NDArray[np.float32], NDArray[np.uint8]], Evaluation]

SEARCH_BATCH_SIZE = 8
SEARCH_INFERENCE = InferenceConfig(batch_buckets=(1, 2, 4, SEARCH_BATCH_SIZE))
_DEFAULT_INFERENCE = InferenceConfig()


def resolve_device(requested: str) -> torch.device:
    """Select CPU or CUDA and check explicit CUDA requests."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(requested)


def _layout(device: torch.device) -> torch.memory_format:
    return (
        torch.channels_last
        if device.type == "cuda"
        else torch.contiguous_format
    )


def feature_tensor(
    features: np.ndarray,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Transfer native features to the layout used for convolutions."""
    return torch.from_numpy(features).to(
        device=device, dtype=dtype, memory_format=_layout(device)
    )


class FoldedNetwork(nn.Module):
    """Copy the search heads and fold running BN statistics into the trunk."""

    def __init__(self, model: Network) -> None:
        super().__init__()
        self.trunk = deepcopy(model.trunk)
        self.policy = deepcopy(model.policy)
        self.pass_logit = deepcopy(model.pass_logit)
        self.value = deepcopy(model.value)
        self.eval().float().requires_grad_(False)
        for layers in self.trunk.modules():
            if isinstance(layers, nn.Sequential):
                for index in range(1, len(layers)):
                    norm = layers[index]
                    if isinstance(norm, nn.BatchNorm2d):
                        convolution = layers[index - 1]
                        assert isinstance(convolution, nn.Conv2d)
                        layers[index - 1] = fuse_conv_bn_eval(
                            convolution, norm
                        )
                        layers[index] = nn.Identity()

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        spatial = self.trunk(features)
        mean = spatial.mean(dim=(2, 3))
        maximum = spatial.amax(dim=(2, 3))
        policy = torch.cat(
            (self.policy(spatial).flatten(1), self.pass_logit(mean)), dim=1
        )
        value = self.value(torch.cat((mean, maximum), dim=1))
        return policy, value


class Evaluator:
    """Return policy logits and value probabilities to native search."""

    def __init__(
        self,
        model: Network,
        device: torch.device,
        config: InferenceConfig = _DEFAULT_INFERENCE,
    ) -> None:
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.batch_buckets = config.batch_buckets
        self.model = (
            FoldedNetwork(model)
            .to(device=device, dtype=self.dtype)
            .to(memory_format=_layout(device))
        )
        self.compiled = config.compile and device.type == "cuda"
        self.forward = (
            torch.compile(self.model, mode="max-autotune", fullgraph=True)
            if self.compiled
            else self.model
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: dict,
        device: torch.device,
        config: InferenceConfig | None = None,
    ) -> Self:
        """Restore the trained weights and the configured CPU thread count."""
        settings = checkpoint["config"]
        torch.set_num_threads(settings["cpu_threads"])
        model = Network(**ModelConfig(**settings["model"]).network_options())
        model.load_state_dict(checkpoint["model"])
        if config is None:
            config = InferenceConfig(**settings.get("inference", {}))
        return cls(model, device, config)

    def refresh(self, model: Network) -> None:
        """Load updated weights in place so CUDA graphs can reuse them."""
        self.model.load_state_dict(FoldedNetwork(model).state_dict())

    def _pad(self, inputs: Tensor) -> Tensor:
        buckets = self.batch_buckets
        if buckets is None:
            return inputs
        count = len(inputs)
        index = bisect_left(buckets, count)
        if index == len(buckets):
            raise ValueError(f"batch of {count} exceeds bucket {buckets[-1]}")
        width = buckets[index]
        if width == count:
            return inputs
        padded = torch.empty(
            (width, *inputs.shape[1:]),
            device=self.device,
            dtype=self.dtype,
            memory_format=_layout(self.device),
        )
        padded[:count].copy_(inputs)
        padded[count:].zero_()
        return padded

    @torch.inference_mode()
    def __call__(
        self, features: np.ndarray, legal_mask: np.ndarray
    ) -> Evaluation:
        # Native search uses legal_mask to normalize the policy logits.
        del legal_mask
        inputs = self._pad(feature_tensor(features, self.device, self.dtype))
        if self.compiled:
            torch.compiler.cudagraph_mark_step_begin()
        policy, value = self.forward(inputs)
        count = len(features)
        return (
            policy[:count].float().contiguous().cpu().numpy(),
            value[:count].float().softmax(dim=1).contiguous().cpu().numpy(),
        )
