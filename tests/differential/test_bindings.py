import os

import pytest

from quoridor.reference import rules

_core = pytest.importorskip(
    "quoridor._core", reason="quoridor._core is unavailable (run make build)"
)


def test_game_state_binding() -> None:
    state = _core.GameState(size=5, players=4, walls=2)
    assert state.current_player == state.ply == 0
    assert state.winner is None
    assert not state.is_terminal
    assert state.pawns == ["c1", "a3", "c5", "e3"]
    assert state.walls_left == [2, 2, 2, 2]
    assert state.distance_to_goal(seat=0) == 4

    actions = state.legal_actions()
    assert actions == sorted(set(actions))
    with pytest.raises(IndexError):
        state.distance_to_goal(4)
    with pytest.raises(ValueError):
        state.perft(-1)

    child = state.copy()
    child.apply("a1h")
    assert child.current_player == child.ply == 1
    assert child.walls_left == [1, 2, 2, 2]
    assert state.ply == 0
    assert state.legal_actions() == actions


@pytest.mark.parametrize("action", ["pass", "C2", "f1", "e1h", "c5", b"c2"])
def test_invalid_action_leaves_position_intact(action: str | bytes) -> None:
    state = _core.GameState(5, 2, 2)
    actions = state.legal_actions()
    with pytest.raises(ValueError):
        state.apply(action)
    assert state.ply == 0
    assert state.legal_actions() == actions


def test_notation_round_trips() -> None:
    assert _core.parse_square("c2", 5) == 7
    assert _core.format_square(7, 5) == "c2"
    for notation, kind in (
        ("c2", _core.ActionKind.MOVE),
        ("b3h", _core.ActionKind.HWALL),
        ("a2v", _core.ActionKind.VWALL),
        ("pass", _core.ActionKind.PASS),
    ):
        action = _core.parse_action(notation, 5)
        assert action.kind == kind
        assert _core.format_action(action, 5) == notation


@pytest.mark.parametrize(
    ("config", "depth", "expected"),
    [
        (rules.Config(9, 2, 10, 0), 1, 131),
        (rules.Config(9, 2, 10, 0), 2, 16677),
        (rules.Config(5, 4, 2, 0), 2, 1109),
        (rules.Config(3, 2, 1, 0), 4, 1172),
        (rules.Config(3, 4, 0, 1), 2, 0),
    ],
)
def test_perft(config: rules.Config, depth: int, expected: int) -> None:
    native = _core.GameState(
        config.size, config.players, config.walls, config.max_plies
    )
    assert native.perft(0) == rules.perft(rules.new_game(config), 0) == 1
    assert native.perft(depth) == expected
    assert rules.perft(rules.new_game(config), depth) == expected


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("QUORIDOR_SLOW_TESTS") != "1",
    reason="set QUORIDOR_SLOW_TESTS=1 to run the 9x9 depth-three comparison",
)
def test_standard_start_perft_depth_three() -> None:
    native = _core.GameState(9, 2, 10)
    reference = rules.new_game(rules.Config(9, 2, 10, 0))
    assert native.perft(3) == rules.perft(reference, 3) == 2062264
