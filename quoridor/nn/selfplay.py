"""Feed native MCTS pools with batches from one network evaluator."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from time import perf_counter
from typing import Self

import numpy as np
import torch
from torch import Tensor

from quoridor import _core
from quoridor.nn.config import ModelConfig, SelfPlayConfig
from quoridor.nn.model import Network

type Evaluation = tuple[np.ndarray, np.ndarray]


def resolve_device(requested: str) -> torch.device:
    """Select CPU or CUDA and check explicit CUDA requests."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(requested)


def feature_tensor(features: np.ndarray, device: torch.device) -> Tensor:
    """Transfer native features to the layout used for convolutions."""
    layout = (
        torch.channels_last
        if device.type == "cuda"
        else torch.contiguous_format
    )
    return torch.from_numpy(features).to(device=device, memory_format=layout)


class Evaluator:
    """Adapt a PyTorch model to the native search evaluator contract."""

    def __init__(self, model: Network, device: torch.device) -> None:
        self.model = model.eval()
        self.device = device

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, device: torch.device) -> Self:
        """Restore the trained weights and the configured CPU thread count."""
        settings = checkpoint["config"]
        torch.set_num_threads(settings["cpu_threads"])
        model = Network(**ModelConfig(**settings["model"]).network_options())
        model.load_state_dict(checkpoint["model"])
        layout = (
            torch.channels_last
            if device.type == "cuda"
            else torch.contiguous_format
        )
        model.to(device=device, memory_format=layout)
        return cls(model, device)

    @torch.inference_mode()
    def __call__(
        self, features: np.ndarray, legal_mask: np.ndarray
    ) -> Evaluation:
        # Native search uses legal_mask to normalize the policy logits.
        inputs = feature_tensor(features, self.device)
        with torch.autocast(
            self.device.type,
            dtype=torch.float16,
            enabled=self.device.type == "cuda",
        ):
            policy, value = self.model(inputs)
        return (
            policy.float().contiguous().cpu().numpy(),
            value.float().softmax(dim=1).contiguous().cpu().numpy(),
        )


class _Pool:
    def __init__(
        self,
        native: _core.SelfPlayConfig,
        size: int,
        width: int,
        games: int,
        seed: int,
    ) -> None:
        self.pool = _core.SelfPlayPool(native, games=games, seed=seed)
        self.size = size
        self.features = np.empty((width, 16, size, size), dtype=np.float32)
        self.legal_mask = np.empty(
            (width, 3 * size * size + 1), dtype=np.uint8
        )

    def advance(
        self, prediction: Evaluation | None = None
    ) -> tuple[int, list[dict]]:
        if prediction is not None:
            self.pool.submit(*prediction)
        count = self.pool.collect(self.features, self.legal_mask)
        return count, self.pool.take_results()


@dataclass
class SizeStats:
    """Count completed games, plies, and training positions at one size."""

    games: int = 0
    plies: int = 0
    positions: int = 0


@dataclass
class SelfPlayResult:
    """Report a generation's training targets and throughput counters."""

    samples: list[dict] = field(default_factory=list)
    games: int = 0
    plies: int = 0
    draws: int = 0
    leaves: int = 0
    batches: int = 0
    elapsed: float = 0.0
    evaluator_seconds: float = 0.0
    pool_wait_seconds: float = 0.0
    by_size: dict[int, SizeStats] = field(default_factory=dict)

    def record(self, size: int, games: list[dict]) -> None:
        """Count all finished games, including those without samples."""
        stats = self.by_size[size]
        stats.games += len(games)
        self.games += len(games)
        for game in games:
            samples, plies = game["samples"], game["plies"]
            self.samples.extend(samples)
            self.plies += plies
            self.draws += game["winner"] is None
            stats.plies += plies
            stats.positions += len(samples)


def _game_counts(config: SelfPlayConfig) -> list[int]:
    weights = config.size_weights or (1,) * len(config.board_sizes)
    shares = [Fraction(str(weight)) for weight in weights]
    total = sum(shares)
    quotas = [config.games * share / total for share in shares]
    counts = [int(quota) for quota in quotas]
    # Give spare games to the largest remainders, with stable ties.
    order = sorted(
        range(len(counts)),
        key=lambda index: quotas[index] - counts[index],
        reverse=True,
    )
    for index in order[: config.games - sum(counts)]:
        counts[index] += 1
    return counts


def self_play(
    config: SelfPlayConfig, evaluate: Evaluator, rng: np.random.Generator
) -> SelfPlayResult:
    """Overlap native tree work with evaluation in a stable pool order."""
    started = perf_counter()
    sizes = config.board_sizes
    result = SelfPlayResult(by_size={size: SizeStats() for size in sizes})
    counts = _game_counts(config)
    pool_counts = [min(config.pools, games) for games in counts]
    with ThreadPoolExecutor(max_workers=sum(pool_counts)) as workers:
        pending = deque()
        for board, (size, games, pools) in enumerate(
            zip(sizes, counts, pool_counts, strict=True)
        ):
            if not pools:
                continue
            native = config.native(board)
            base, extra = divmod(games, pools)
            for index in range(pools):
                seed = int(rng.integers(0, 2**64, dtype=np.uint64))
                pool = _Pool(
                    native,
                    size,
                    config.batch_size,
                    base + (index < extra),
                    seed,
                )
                pending.append((pool, workers.submit(pool.advance)))

        while pending:
            pool, future = pending.popleft()
            wait_started = perf_counter()
            count, games_finished = future.result()
            result.pool_wait_seconds += perf_counter() - wait_started
            result.record(pool.size, games_finished)
            if count:
                evaluation_started = perf_counter()
                prediction = evaluate(
                    pool.features[:count], pool.legal_mask[:count]
                )
                result.evaluator_seconds += perf_counter() - evaluation_started
                result.leaves += count
                result.batches += 1
                pending.append(
                    (pool, workers.submit(pool.advance, prediction))
                )

    result.elapsed = perf_counter() - started
    return result
