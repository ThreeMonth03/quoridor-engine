"""Store self-play examples in bounded, append-only replay shards."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby, islice
from pathlib import Path
from typing import Literal, Self

import numpy as np

from quoridor import _core

FIELDS = ("features", "legal_mask", "policy", "value_category", "players")
OPPONENT_FIELDS = ("opponent_policy", "opponent_legal_mask")

type _ReplayField = Literal[
    "features",
    "legal_mask",
    "policy",
    "value_category",
    "players",
    "opponent_policy",
    "opponent_legal_mask",
    "moves_left",
    "root_value",
]


def _board_size(sample: Mapping) -> int:
    return sample["features"].shape[-1]


def mirror_rows(batch: dict[str, np.ndarray], rows: np.ndarray) -> None:
    """Mirror selected rows in place using the canonical encoding helpers."""
    if not rows.any():
        return
    size = batch["features"].shape[-1]
    batch["features"][rows] = _core.mirror_features(batch["features"][rows])
    for name in ("legal_mask", "policy"):
        batch[name][rows] = _core.mirror_policy(batch[name][rows], size)
    four_player = rows & (batch["players"] == 4)
    if "opponent_policy" in batch:
        two_player = rows & ~four_player
        for name in OPPONENT_FIELDS:
            batch[name][two_player] = _core.mirror_policy(
                batch[name][two_player], size
            )
            # Reflection swaps relative seats 1 and 3 on four-player boards.
            batch[name][four_player] = 0
    categories = batch["value_category"]
    targets = np.eye(5, dtype=np.uint8)[categories[four_player]]
    categories[four_player] = _core.mirror_value(targets, 4).argmax(axis=1)
    if "root_value" in batch:
        values = batch["root_value"]
        values[four_player] = _core.mirror_value(values[four_player], 4)


def _empty_auxiliary_targets(
    policy: np.ndarray,
) -> dict[_ReplayField, np.ndarray]:
    return {
        "opponent_policy": np.zeros(policy.shape, dtype=np.float32),
        "opponent_legal_mask": np.zeros(policy.shape, dtype=np.uint8),
        "moves_left": np.full(len(policy), -1, dtype=np.float32),
    }


@dataclass(frozen=True)
class Shard:
    """Index an immutable shard by its half-open sample range."""

    start: int
    stop: int
    path: Path
    size: int | None = None

    @classmethod
    def open(cls, path: Path) -> Self:
        start, stop, *suffix = path.stem.split("-", maxsplit=2)
        size = int(suffix[0].removeprefix("s")) if suffix else None
        return cls(int(start), int(stop), path, size)


type SizeWindow = tuple[list[Shard], np.ndarray]


class ReplayBuffer:
    """Keep the most recent positions and draw batches of a single size."""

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
        self._size_windows: list[SizeWindow] = []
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

    def append(self, samples: Sequence[Mapping]) -> None:
        """Publish new samples without deleting the previous replay window."""
        self._size_windows.clear()
        for size, group in groupby(samples, key=_board_size):
            while chunk := list(islice(group, self.shard_size)):
                self._append_shard(size, chunk)

    def _append_shard(self, size: int, samples: list[Mapping]) -> None:
        arrays: dict[_ReplayField, np.ndarray] = {
            name: np.stack([sample[name] for sample in samples])
            for name in FIELDS
        }
        arrays.update(_empty_auxiliary_targets(arrays["policy"]))
        if any(sample.get("root_value") is not None for sample in samples):
            arrays["root_value"] = np.zeros(
                (len(samples), 5), dtype=np.float32
            )
        for row, sample in enumerate(samples):
            if sample.get("opponent_policy") is not None:
                for field in OPPONENT_FIELDS:
                    arrays[field][row] = sample[field]
            if "moves_left" in sample:
                arrays["moves_left"][row] = sample["moves_left"]
            root_value = sample.get("root_value")
            if root_value is not None:
                arrays["root_value"][row] = root_value
        stop = self.cursor + len(samples)
        name = f"{self.cursor:012d}-{stop:012d}-s{size}.npz"
        path = self.directory / name
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as destination:
            np.savez(destination, **arrays)
        temporary.replace(path)
        self.shards.append(Shard(self.cursor, stop, path, size))
        self.cursor = stop

    def _load(self, shard: Shard) -> dict[str, np.ndarray]:
        if shard.path not in self.cache:
            with np.load(shard.path, allow_pickle=False) as arrays:
                data = {name: arrays[name] for name in FIELDS}
                auxiliary = (
                    {
                        name: arrays[name]
                        for name in (*OPPONENT_FIELDS, "moves_left")
                    }
                    if "moves_left" in arrays
                    else _empty_auxiliary_targets(data["policy"])
                )
                # An all-zero row has no search value.
                data["root_value"] = (
                    arrays["root_value"]
                    if "root_value" in arrays
                    else np.zeros((shard.stop - shard.start, 5), np.float32)
                )
                self.cache[shard.path] = data | auxiliary
        return self.cache[shard.path]

    def _index_window(self) -> list[SizeWindow]:
        by_size: dict[int, list[Shard]] = defaultdict(list)
        for shard in self.shards:
            if shard.stop > self.first:
                size = shard.size
                if size is None:
                    size = _board_size(self._load(shard))
                by_size[size].append(shard)
        return [
            (
                shards,
                np.cumsum(
                    [
                        shard.stop - max(shard.start, self.first)
                        for shard in shards
                    ]
                ),
            )
            for shards in by_size.values()
        ]

    def _choose_window(self, rng: np.random.Generator) -> SizeWindow:
        if self.cursor == self.first:
            raise ValueError("cannot sample empty replay")
        if not self._size_windows:
            self._size_windows = self._index_window()
        if len(self._size_windows) == 1:
            return self._size_windows[0]
        # Each position in the active window contributes one ticket.
        index = rng.integers(self.cursor - self.first)
        for shards, stops in self._size_windows:
            if index < stops[-1]:
                return shards, stops
            index -= stops[-1]
        raise AssertionError("replay size counts do not cover the window")

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """Choose a size by sample count, then draw and mirror its rows."""
        shards, stops = self._choose_window(rng)
        indices = rng.integers(stops[-1], size=batch_size)
        shard_ids = np.searchsorted(stops, indices, side="right")
        selected = np.unique(shard_ids)
        example = self._load(shards[selected[0]])
        batch = {
            name: np.empty((batch_size, *array.shape[1:]), dtype=array.dtype)
            for name, array in example.items()
        }
        for shard_id in selected:
            rows = shard_ids == shard_id
            shard = shards[shard_id]
            previous_stop = stops[shard_id - 1] if shard_id else 0
            offset = max(self.first - shard.start, 0)
            local = indices[rows] - previous_stop + offset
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
