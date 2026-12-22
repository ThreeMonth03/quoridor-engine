import os
import random
from collections.abc import Iterator
from itertools import cycle, islice, product

import pytest

from quoridor.reference import rules

_core = pytest.importorskip(
    "quoridor._core", reason="quoridor._core is unavailable (run make build)"
)

DEFAULT_SEED = 60326
WALL_COUNTS = (0, 1, 2, 5, 10, 20)
GAMES_PER_CONFIG = {3: 40, 4: 22, 5: 12, 6: 6, 7: 2, 8: 1, 9: 1}
DEFAULT_GAMES = sum(GAMES_PER_CONFIG.values()) * len(WALL_COUNTS) * 4


def _select_action(
    rng: random.Random, actions: list[str], favor_walls: bool
) -> str:
    if favor_walls and rng.random() < 0.75:
        walls = [action for action in actions if action.endswith(("h", "v"))]
        if walls:
            return rng.choice(walls)
    return rng.choice(actions)


def _mismatch(
    config: rules.Config,
    record: list[str],
    seed: int,
    native_actions: list[str],
    reference_actions: list[str],
) -> str:
    native_only = sorted(set(native_actions) - set(reference_actions))
    reference_only = sorted(set(reference_actions) - set(native_actions))
    return (
        f"Configuration: {config}\n"
        f"Seed: {seed}\n"
        f"Record: {' '.join(record)!r}\n"
        f"Actions only in C++: {native_only}\n"
        f"Actions only in Python: {reference_only}"
    )


def _play_game(
    config: rules.Config, seed: int, favor_walls: bool
) -> tuple[int, int]:
    rng = random.Random(seed)
    native = _core.GameState(
        config.size, config.players, config.walls, config.max_plies
    )
    reference = rules.new_game(config)
    record: list[str] = []
    passes = diagonal_jumps = 0

    while True:
        native_actions = native.legal_actions()
        reference_actions = rules.legal_actions(reference)
        expected = {
            "pawns": [
                f"{chr(ord('a') + column)}{row + 1}"
                for column, row in reference.pawns
            ],
            "walls_left": list(reference.walls_left),
            "ply": reference.ply,
            "winner": reference.winner,
            "is_terminal": reference.is_terminal,
        }
        if not reference.is_terminal:
            expected["current_player"] = reference.current_player
        actual = {field: getattr(native, field) for field in expected}
        if actual != expected or native_actions != reference_actions:
            pytest.fail(
                _mismatch(
                    config, record, seed, native_actions, reference_actions
                )
                + f"\nC++ state: {actual}\nPython state: {expected}"
                + f"\nC++ actions: {native_actions}"
                + f"\nPython actions: {reference_actions}"
            )
        if reference.is_terminal:
            return passes, diagonal_jumps

        action = _select_action(rng, reference_actions, favor_walls)
        seat = reference.current_player
        old_column, old_row = reference.pawns[seat]
        try:
            native.apply(action)
            reference = rules.apply_action(reference, action)
        except ValueError as error:
            raise AssertionError(
                _mismatch(
                    config, record, seed, native_actions, reference_actions
                )
                + f"\nRejected listed action: {action!r}"
            ) from error
        record.append(action)
        new_column, new_row = reference.pawns[seat]
        passes += action == "pass"
        diagonal_jumps += new_column != old_column and new_row != old_row


def _game_configs() -> Iterator[tuple[rules.Config, bool]]:
    for size, repetitions in GAMES_PER_CONFIG.items():
        for players, walls, limit in product((2, 4), WALL_COUNTS, (0, 12)):
            config = rules.Config(size, players, walls, limit)
            for repeat in range(repetitions):
                yield config, repeat % 2 == 0


def test_random_games(capsys: pytest.CaptureFixture[str]) -> None:
    seed = int(os.environ.get("QUORIDOR_RANDOM_SEED", str(DEFAULT_SEED)))
    games = int(os.environ.get("QUORIDOR_RANDOM_GAMES", str(DEFAULT_GAMES)))
    assert games >= 2000, "QUORIDOR_RANDOM_GAMES must be at least 2000"
    with capsys.disabled():
        print(f"\nRandom differential test seed {seed}, {games} games")
        print(
            f"Repeat with QUORIDOR_RANDOM_SEED={seed} "
            f"QUORIDOR_RANDOM_GAMES={games} python -m pytest -q "
            "tests/differential/test_random_games.py::test_random_games",
            flush=True,
        )

    passes = diagonal_jumps = 0
    configs = islice(cycle(_game_configs()), games)
    for index, (config, favor_walls) in enumerate(configs):
        game_passes, game_diagonals = _play_game(
            config, seed + index, favor_walls
        )
        passes += game_passes
        diagonal_jumps += game_diagonals

    assert passes > 0, "The random games did not exercise a forced pass"
    assert diagonal_jumps > 0, (
        "The random games did not exercise a diagonal jump"
    )
    with capsys.disabled():
        print(
            f"\n{games} games, 0 mismatches, {passes} passes, "
            f"{diagonal_jumps} diagonal jumps"
        )
