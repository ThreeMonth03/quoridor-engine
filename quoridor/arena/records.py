"""Store and write replayable game records."""

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from quoridor.reference.rules import Config


@dataclass(frozen=True, slots=True)
class GameRecord:
    """Record the configuration, actions, timing, and outcome of one game."""

    game: int
    config: Config
    engines: tuple[str, ...]
    engine_seeds: tuple[int, ...]
    opening: Sequence[str]
    record: list[str]
    result: str
    winner: int | None
    reason: str
    move_times_ms: list[float]
    loser: int | None = None


def _reason_category(game: GameRecord) -> str:
    if game.result != "forfeit":
        return game.reason
    if game.reason.startswith("illegal move: "):
        return "illegal_move"
    # The QTP client exposes transport failure types in its messages.
    detail = game.reason.removeprefix("move: ")
    if detail.startswith("Timed out "):
        return "timeout"
    if detail.startswith(("Engine exited ", "Could not write ")):
        return "crash"
    return "qtp_error"


def count_end_reasons(games: Iterable[GameRecord]) -> Counter[str]:
    """Count game endings by category, including categories with zero games."""
    counts: Counter[str] = Counter(
        dict.fromkeys(
            (
                "goal",
                "max_plies",
                "crash",
                "timeout",
                "illegal_move",
                "qtp_error",
            ),
            0,
        )
    )
    counts.update(map(_reason_category, games))
    return counts


def write_records(path: Path, games: Iterable[GameRecord]) -> None:
    """Write game records as one JSON object per line."""
    with path.open("w", encoding="ascii", newline="\n") as output:
        for game in games:
            output.write(json.dumps(asdict(game), allow_nan=False) + "\n")
