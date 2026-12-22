"""Read and validate arena configuration."""

import math
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

from quoridor.reference.rules import Config


class GoLimits(TypedDict, total=False):
    """Store optional limits for QTP go commands."""

    movetime: int
    depth: int
    nodes: int


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Identify an engine command, options, and limits."""

    name: str
    command: tuple[str, ...]
    options: dict[str, str | int]
    go: GoLimits
    timeout: float


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    """Define the competitors, game configuration, and schedule settings."""

    game: Config
    engines: tuple[EngineConfig, ...]
    games: int
    seed: int
    opening_plies: int
    anchor: str


def _table(value, keys: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Expected a TOML table")
    unknown = value.keys() - keys.split()
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    return value


def _int(value, label: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _engine(value: dict) -> EngineConfig:
    fields = _table(value, "name command options go timeout")
    name = fields.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Each engine needs a name")
    command = fields.get("command")
    if (
        not isinstance(command, list)
        or not command
        or any(
            not isinstance(word, str) or not word or "\0" in word
            for word in command
        )
    ):
        raise ValueError(f"{name}: command must be a nonempty string array")
    options = fields.get("options", {})
    if not isinstance(options, dict) or any(
        type(value) not in (str, int) for value in options.values()
    ):
        raise ValueError(
            f"{name}: options must be a table of strings or integers"
        )
    go = _table(fields.get("go", {}), "movetime depth nodes")
    for key, value in go.items():
        _int(value, f"{name}: go.{key}", 0)
    timeout = fields.get("timeout", 2 + go.get("movetime", 0) / 200)
    if (
        type(timeout) not in (int, float)
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(f"{name}: timeout must be positive seconds")
    resolved = tuple(
        word.replace("{python}", sys.executable) for word in command
    )
    return EngineConfig(name, resolved, options, cast(GoLimits, go), timeout)


def load_config(
    path: Path, *, games: int | None = None, seed: int | None = None
) -> ArenaConfig:
    """Load a TOML file, applying optional game count and seed overrides."""
    with path.open("rb") as source:
        fields = _table(tomllib.load(source), "game arena engines")
    game_fields = _table(
        fields.get("game", {}), "size players walls max_plies"
    )
    players = game_fields.get("players", 2)
    game = Config(
        game_fields.get("size", 9),
        players,
        game_fields.get("walls", 5 if players == 4 else 10),
        game_fields.get("max_plies", 200),
    )
    entries = fields.get("engines", [])
    if not isinstance(entries, list) or len(entries) < players:
        raise ValueError(f"At least {players} engines are required")
    engines = tuple(map(_engine, entries))
    names = {engine.name for engine in engines}
    if len(names) != len(engines):
        raise ValueError("Engine names must be unique")
    settings = _table(
        fields.get("arena", {}), "games seed opening_plies anchor"
    )
    anchor = settings.get("anchor", engines[0].name)
    if not isinstance(anchor, str) or anchor not in names:
        raise ValueError("The anchor must name a configured engine")
    count = settings.get("games", 20) if games is None else games
    seed = settings.get("seed", 0) if seed is None else seed
    return ArenaConfig(
        game,
        engines,
        _int(count, "games", 1),
        _int(seed, "seed", 0),
        _int(settings.get("opening_plies", 2 * players), "opening_plies", 0),
        anchor,
    )
