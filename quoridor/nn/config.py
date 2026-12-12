"""Read the model, self-play, and training settings from TOML."""

import math
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from quoridor import _core


def _positive_ints(**fields: int) -> None:
    for name, value in fields.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ModelConfig:
    """Size the residual trunk."""

    blocks: int = 2
    channels: int = 32

    def __post_init__(self) -> None:
        _positive_ints(**asdict(self))


@dataclass(frozen=True)
class SelfPlayConfig:
    """Set game and search rules plus the number and width of pools."""

    size: int = 3
    players: int = 2
    walls: int | None = None
    max_plies: int = 48
    full_visits: int = 16
    fast_visits: int | None = None
    full_probability: float = 1.0
    temperature_plies: int = 8
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    games: int = 32
    pools: int = 2
    batch_size: int = 128

    def __post_init__(self) -> None:
        _positive_ints(
            games=self.games, pools=self.pools, batch_size=self.batch_size
        )
        if self.pools > self.games:
            raise ValueError("pools cannot exceed games")
        self.native()

    def native(self) -> _core.SelfPlayConfig:
        """Pass game and search settings to the native pool unchanged."""
        fields = asdict(self)
        for name in ("games", "pools", "batch_size"):
            del fields[name]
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

    def __post_init__(self) -> None:
        _positive_ints(
            batch_size=self.batch_size,
            replay_samples=self.replay_samples,
            shard_size=self.shard_size,
        )
        for name in ("train_to_sample", "learning_rate", "weight_decay"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (name != "weight_decay" and value == 0)
            ):
                raise ValueError(f"invalid {name}")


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


def load_config(path: Path) -> RunConfig:
    """Load the run settings and reject unknown TOML keys."""
    with path.open("rb") as source:
        fields = tomllib.load(source)
    return RunConfig(
        model=ModelConfig(**fields.pop("model", {})),
        self_play=SelfPlayConfig(**fields.pop("self_play", {})),
        training=TrainingConfig(**fields.pop("training", {})),
        **fields,
    )
