"""Store self-play examples in bounded, append-only replay shards."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from quoridor import _core

FIELDS = ("features", "legal_mask", "policy", "value_category", "players")


def mirror_rows(batch: dict[str, np.ndarray], rows: np.ndarray) -> None:
    """Mirror selected rows in place using the canonical encoding helpers."""
    if not rows.any():
        return
    size = batch["features"].shape[-1]
    batch["features"][rows] = _core.mirror_features(batch["features"][rows])
    for name in ("legal_mask", "policy"):
        batch[name][rows] = _core.mirror_policy(batch[name][rows], size)
    four_player = rows & (batch["players"] == 4)
    categories = batch["value_category"]
    targets = np.eye(5, dtype=np.uint8)[categories[four_player]]
    categories[four_player] = _core.mirror_value(targets, 4).argmax(axis=1)


@dataclass(frozen=True)
class Shard:
    """Index an immutable shard by its half-open sample range."""

    start: int
    stop: int
    path: Path

    @classmethod
    def open(cls, path: Path) -> Self:
        start, stop = map(int, path.stem.split("-"))
        return cls(start, stop, path)


class ReplayBuffer:
    """Sample uniformly from the most recent positions across shards."""

    def __init__(
        self, directory: Path, window: int, shard_size: int, cursor: int = 0
    ) -> None:
        self.directory = directory
        self.window = window
        self.shard_size = shard_size
        self.cursor = cursor
        directory.mkdir(exist_ok=True)
        shards = [Shard.open(path) for path in directory.glob("*.npz")]
        self.shards = sorted(
            (shard for shard in shards if self.first < shard.stop <= cursor),
            key=lambda shard: shard.start,
        )
        self.cache: dict[Path, dict[str, np.ndarray]] = {}
        self._check_coverage()
        for shard in shards:
            if shard.start >= cursor or shard.stop <= self.first:
                shard.path.unlink()

    @property
    def first(self) -> int:
        return max(0, self.cursor - self.window)

    def _check_coverage(self) -> None:
        start = self.shards[0].start if self.shards else self.cursor
        if start > self.first:
            raise ValueError(
                "replay shards do not cover the checkpoint window"
            )
        for shard in self.shards:
            if shard.start != start or shard.stop <= shard.start:
                raise ValueError(f"invalid replay range in {shard.path}")
            start = shard.stop
        if start != self.cursor:
            raise ValueError(
                "replay shards do not reach the checkpoint cursor"
            )

    def append(self, samples: list[dict]) -> None:
        """Publish new samples without deleting the previous replay window."""
        for offset in range(0, len(samples), self.shard_size):
            chunk = samples[offset : offset + self.shard_size]
            arrays = {
                name: np.stack([sample[name] for sample in chunk])
                for name in FIELDS
            }
            stop = self.cursor + len(chunk)
            path = self.directory / f"{self.cursor:012d}-{stop:012d}.npz"
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as destination:
                np.savez(destination, **arrays)
            temporary.replace(path)
            self.shards.append(Shard(self.cursor, stop, path))
            self.cursor = stop

    def _load(self, shard: Shard) -> dict[str, np.ndarray]:
        if shard.path not in self.cache:
            with np.load(shard.path, allow_pickle=False) as arrays:
                self.cache[shard.path] = {
                    name: arrays[name] for name in FIELDS
                }
        return self.cache[shard.path]

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """Draw with replacement and independently mirror half the rows."""
        indices = rng.integers(self.first, self.cursor, size=batch_size)
        stops = [shard.stop for shard in self.shards]
        shard_ids = np.searchsorted(stops, indices, side="right")
        selected = np.unique(shard_ids)
        example = self._load(self.shards[selected[0]])
        batch = {
            name: np.empty((batch_size, *array.shape[1:]), dtype=array.dtype)
            for name, array in example.items()
        }
        for shard_id in selected:
            rows = shard_ids == shard_id
            shard = self.shards[shard_id]
            local = indices[rows] - shard.start
            for name, array in self._load(shard).items():
                batch[name][rows] = array[local]
        mirror_rows(batch, rng.random(batch_size) < 0.5)
        return batch

    def prune(self) -> None:
        """Remove obsolete shards after the new checkpoint is published."""
        for shard in self.shards:
            if shard.stop <= self.first:
                shard.path.unlink()
                self.cache.pop(shard.path, None)
        self.shards = [
            shard for shard in self.shards if shard.stop > self.first
        ]
