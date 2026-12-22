"""Read the model, self-play, and training settings from TOML."""

import math
import tomllib
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TypedDict

from quoridor import _core

DEFAULT_BATCH_BUCKETS = (1, 8, 32, 64)
# Above 64 leaves, default buckets step by 128 so padding wastes little work.
BATCH_BUCKET_STEP = 128


def _positive_ints(**fields: int) -> None:
    for name, value in fields.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def _nonnegative_ints(**fields: int) -> None:
    for name, value in fields.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")


class _NetworkOptions(TypedDict):
    blocks: int
    channels: int
    aux_opponent_policy: bool
    aux_moves_left: bool
    global_pooling: int


@dataclass(frozen=True)
class ModelConfig:
    """Configure the residual trunk and optional training heads."""

    blocks: int = 2
    channels: int = 32
    aux_opponent_policy: bool = False
    aux_moves_left: bool = False
    aux_opponent_policy_weight: float = 0.15
    aux_moves_left_weight: float = 0.05
    global_pooling: int = 0

    def __post_init__(self) -> None:
        _positive_ints(blocks=self.blocks, channels=self.channels)
        _nonnegative_ints(global_pooling=self.global_pooling)
        for name in ("aux_opponent_policy", "aux_moves_left"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
            weight = getattr(self, f"{name}_weight")
            if (
                type(weight) not in (int, float)
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    f"{name}_weight must be finite and nonnegative"
                )

    def network_options(self) -> _NetworkOptions:
        """Return the settings that determine the network architecture."""
        return {
            "blocks": self.blocks,
            "channels": self.channels,
            "aux_opponent_policy": self.aux_opponent_policy,
            "aux_moves_left": self.aux_moves_left,
            "global_pooling": self.global_pooling,
        }


@dataclass(frozen=True)
class SelfPlayConfig:
    """Set game and search rules plus the number and width of pools."""

    size: int | None = None
    players: int = 2
    walls: int | tuple[int, ...] | None = None
    max_plies: int | tuple[int, ...] | None = None
    full_visits: int = 16
    fast_visits: int | None = None
    full_probability: float = 1.0
    temperature_plies: int = 8
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    games: int = 32
    pools: int = 2
    batch_size: int = 128
    sizes: tuple[int, ...] | None = None
    size_weights: tuple[float, ...] | None = None
    root: str = "puct"
    gumbel_actions: int = 16
    solve_races: bool = False
    opening_plies: int = 0

    def __post_init__(self) -> None:
        _positive_ints(
            games=self.games,
            pools=self.pools,
            batch_size=self.batch_size,
            gumbel_actions=self.gumbel_actions,
        )
        if self.pools > self.games:
            raise ValueError("pools cannot exceed games")
        if type(self.solve_races) is not bool:
            raise ValueError("solve_races must be a boolean")
        if type(self.opening_plies) is not int or self.opening_plies < 0:
            raise ValueError("opening_plies must be a nonnegative integer")
        if self.sizes is None:
            if self.size_weights is not None:
                raise ValueError("size_weights requires sizes")
            if self.size is None:
                object.__setattr__(self, "size", 3)
            if self.max_plies is None:
                object.__setattr__(self, "max_plies", 48)
        else:
            self._validate_sizes()
        for index in range(len(self.board_sizes)):
            self.native(index)

    def _validate_sizes(self) -> None:
        if self.size is not None:
            raise ValueError("set size or sizes, not both")
        if not isinstance(self.sizes, (list, tuple)) or not self.sizes:
            raise ValueError("sizes must be a nonempty list")
        if any(
            type(size) is not int or not 3 <= size <= 9 for size in self.sizes
        ):
            raise ValueError("sizes must be integers between 3 and 9")
        if len(set(self.sizes)) != len(self.sizes):
            raise ValueError("sizes must be distinct")
        object.__setattr__(self, "sizes", tuple(self.sizes))
        for name in ("size_weights", "walls", "max_plies"):
            self._validate_per_size(name, len(self.sizes))

    def _validate_per_size(self, name: str, count: int) -> None:
        values = getattr(self, name)
        if values is None:
            return
        if not isinstance(values, (list, tuple)) or len(values) != count:
            raise ValueError(f"{name} must have one entry per size")
        if name == "size_weights":
            if any(
                type(value) not in (int, float)
                or value <= 0
                or (type(value) is float and not math.isfinite(value))
                for value in values
            ):
                raise ValueError("size_weights must be finite and positive")
        elif any(type(value) is not int for value in values):
            raise ValueError(f"{name} entries must be integers")
        object.__setattr__(self, name, tuple(values))

    @property
    def board_sizes(self) -> tuple[int, ...]:
        """List board sizes in configuration order."""
        if self.sizes is not None:
            return self.sizes
        assert self.size is not None
        return (self.size,)

    def native(self, index: int = 0) -> _core.SelfPlayConfig:
        """Pass the selected board and shared search settings to a pool."""
        fields = asdict(self)
        for name in ("games", "pools", "batch_size", "sizes", "size_weights"):
            del fields[name]
        if self.sizes is not None:
            size = self.sizes[index]
            standard_walls = 5 if self.players == 4 else 10
            walls, max_plies = self.walls, self.max_plies
            assert walls is None or isinstance(walls, tuple)
            assert max_plies is None or isinstance(max_plies, tuple)
            fields.update(
                size=size,
                walls=max(1, round(standard_walls * size / 9))
                if walls is None
                else walls[index],
                max_plies=16 * size if max_plies is None else max_plies[index],
            )
        return _core.SelfPlayConfig(**fields)


@dataclass(frozen=True)
class TrainingConfig:
    """Set the replay window and optimizer schedule."""

    batch_size: int = 128
    replay_samples: int = 16_384
    shard_size: int = 1024
    train_to_sample: float = 4.0
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    learning_rate_schedule: str = "constant"
    warmup_steps: int = 0
    decay_steps: int = 0
    final_learning_rate: float = 0.0
    ema_decay: float = 0.0
    value_mix: float = 0.0
    gradient_clip: float = 0.0

    def __post_init__(self) -> None:
        _positive_ints(
            batch_size=self.batch_size,
            replay_samples=self.replay_samples,
            shard_size=self.shard_size,
        )
        for name in (
            "train_to_sample",
            "learning_rate",
            "weight_decay",
            "final_learning_rate",
            "ema_decay",
            "value_mix",
            "gradient_clip",
        ):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (
                    name in ("train_to_sample", "learning_rate") and value == 0
                )
            ):
                raise ValueError(f"invalid {name}")
        if self.ema_decay >= 1:
            raise ValueError("ema_decay must be less than 1")
        if self.value_mix > 1:
            raise ValueError("value_mix must be at most 1")
        self._validate_schedule()

    def _validate_schedule(self) -> None:
        _nonnegative_ints(
            warmup_steps=self.warmup_steps, decay_steps=self.decay_steps
        )
        if self.learning_rate_schedule not in ("constant", "cosine"):
            raise ValueError(
                "learning_rate_schedule must be constant or cosine"
            )
        if self.learning_rate_schedule == "cosine":
            if self.decay_steps <= max(1, self.warmup_steps):
                raise ValueError("decay_steps must exceed warmup_steps and 1")
            if self.final_learning_rate > self.learning_rate:
                raise ValueError("final_learning_rate exceeds learning_rate")

    def rate_at_step(self, step: int) -> float:
        """Return the learning rate for the given one-based update step."""
        if self.learning_rate_schedule == "constant":
            return self.learning_rate
        if step <= self.warmup_steps:
            return self.learning_rate * (step / self.warmup_steps)
        if step >= self.decay_steps:
            return self.final_learning_rate
        peak = max(1, self.warmup_steps)
        progress = (step - peak) / (self.decay_steps - peak)
        fraction = 0.5 * (1 + math.cos(math.pi * progress))
        return (
            self.final_learning_rate
            + (self.learning_rate - self.final_learning_rate) * fraction
        )


@dataclass(frozen=True)
class InferenceConfig:
    """Set CUDA compilation and the fixed widths used for evaluation."""

    compile: bool = False
    batch_buckets: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if type(self.compile) is not bool:
            raise ValueError("inference compile must be a boolean")
        buckets = self.batch_buckets
        if buckets is None:
            return
        if not isinstance(buckets, (list, tuple)) or not buckets:
            raise ValueError("batch_buckets must be a nonempty list")
        if any(type(width) is not int or width <= 0 for width in buckets):
            raise ValueError("batch_buckets must contain positive integers")
        if any(left >= right for left, right in pairwise(buckets)):
            raise ValueError("batch_buckets must be strictly increasing")
        object.__setattr__(self, "batch_buckets", tuple(buckets))


@dataclass(frozen=True)
class RunConfig:
    """Set the reproducible training parameters and generation limit."""

    seed: int = 0
    generations: int = 8
    device: str = "auto"
    cpu_threads: int = 4
    model: ModelConfig = field(default_factory=ModelConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def __post_init__(self) -> None:
        _positive_ints(
            generations=self.generations, cpu_threads=self.cpu_threads
        )
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu, or cuda")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError(
                "seed must be a nonnegative signed 64-bit integer"
            )
        width = self.self_play.batch_size
        buckets = self.inference.batch_buckets
        if buckets is None:
            buckets = tuple(
                b for b in DEFAULT_BATCH_BUCKETS if b < width
            ) + tuple(range(BATCH_BUCKET_STEP, width, BATCH_BUCKET_STEP))
            object.__setattr__(
                self,
                "inference",
                InferenceConfig(self.inference.compile, (*buckets, width)),
            )
        elif buckets[-1] != width:
            raise ValueError("largest batch bucket must equal batch_size")


def load_config(path: Path) -> RunConfig:
    """Load the run settings and reject unknown TOML keys."""
    with path.open("rb") as source:
        fields = tomllib.load(source)
    return RunConfig(
        model=ModelConfig(**fields.pop("model", {})),
        self_play=SelfPlayConfig(**fields.pop("self_play", {})),
        training=TrainingConfig(**fields.pop("training", {})),
        inference=InferenceConfig(**fields.pop("inference", {})),
        **fields,
    )
