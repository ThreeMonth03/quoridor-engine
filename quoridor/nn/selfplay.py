"""Feed native MCTS pools with batches from one network evaluator."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from time import perf_counter

import numpy as np

from quoridor import _core
from quoridor.nn.config import SelfPlayConfig
from quoridor.nn.inference import Evaluate, Evaluation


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
    ) -> tuple[int, list[_core._GameResult]]:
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

    samples: list[_core._Sample] = field(default_factory=list)
    games: int = 0
    plies: int = 0
    draws: int = 0
    leaves: int = 0
    batches: int = 0
    elapsed: float = 0.0
    evaluator_seconds: float = 0.0
    pool_wait_seconds: float = 0.0
    by_size: dict[int, SizeStats] = field(default_factory=dict)

    def record(self, size: int, games: list[_core._GameResult]) -> None:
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
    config: SelfPlayConfig, evaluate: Evaluate, rng: np.random.Generator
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
