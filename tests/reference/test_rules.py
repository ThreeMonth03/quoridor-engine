"""Check the reference implementation against the rules specification."""

from dataclasses import FrozenInstanceError, replace

import pytest

from quoridor.reference import rules

STANDARD = rules.Config(size=9, players=2, walls=10, max_plies=0)


def play(config: rules.Config, record: str) -> rules.State:
    state = rules.new_game(config)
    for action in record.split():
        state = rules.apply_action(state, action)
    return state


def pawn_moves(state: rules.State) -> list[str]:
    return [
        action for action in rules.legal_actions(state) if len(action) == 2
    ]


def assert_illegal(state: rules.State, action: str) -> None:
    assert action not in rules.legal_actions(state)
    with pytest.raises(rules.IllegalActionError):
        rules.apply_action(state, action)


def test_example_1_start_position():
    state = rules.new_game(STANDARD)
    assert state.current_player == 0
    assert state.pawns == ((4, 0), (4, 8))
    assert state.walls_left == (10, 10)
    assert state.ply == 0
    assert state.winner is None
    assert not state.is_terminal
    assert pawn_moves(state) == ["d1", "e2", "f1"]
    actions = rules.legal_actions(state)
    assert actions == sorted(set(actions))
    assert len(actions) == 131


def test_example_2_straight_jump():
    state = play(STANDARD, "e2 e8 e3 e7 e4 e6 e5")
    assert state.current_player == 1
    assert pawn_moves(state) == ["d6", "e4", "e7", "f6"]


def test_example_3_diagonal_jump_around_wall():
    state = play(STANDARD, "e2 e8 e3 e7 e4 e6 e3h e5 a8h")
    assert state.current_player == 1
    assert state.walls_left == (8, 10)
    assert pawn_moves(state) == ["d4", "d5", "e6", "f4", "f5"]


def test_example_4_diagonal_jump_at_board_edge():
    state = play(rules.Config(5, 2, 3, 0), "c2 b5 c3 c5 c4 a1h")
    assert state.current_player == 0
    assert pawn_moves(state) == ["b4", "b5", "c3", "d4", "d5"]
    for action in ("b5", "d5"):
        finished = rules.apply_action(state, action)
        assert finished.winner == 0
        assert finished.is_terminal


def test_example_5_no_jump_over_two_pawns():
    state = play(rules.Config(5, 4, 2, 0), "c2 b3 c4 d3 a4h c3 d1h a1h")
    assert state.current_player == 0
    assert pawn_moves(state) == ["b2", "c1", "d2"]


def test_example_6_forced_pass():
    state = play(rules.Config(3, 4, 1, 0), "b1v b2 a1v c3")
    assert state.current_player == 0
    assert state.walls_left[0] == 0
    assert rules.legal_actions(state) == ["pass"]
    assert rules.perft(state, 1) == 1

    passed = rules.apply_action(state, "pass")
    assert passed.current_player == 1
    assert passed.ply == state.ply + 1
    assert passed.pawns == state.pawns
    assert passed.walls == state.walls
    assert passed.walls_left == state.walls_left
    assert passed.winner is None
    assert not passed.is_terminal
    assert rules.perft(state, 2) == rules.perft(passed, 1) > 0


def test_example_7_horizontal_wall_overlap():
    state = play(STANDARD, "e3h")
    assert state.current_player == 1
    for action in ("d3h", "e3h", "f3h", "e3v"):
        assert_illegal(state, action)
    assert {"c3h", "g3h", "d3v", "f3v"} <= set(rules.legal_actions(state))


def test_example_8_wall_that_would_cut_a_path():
    state = play(rules.Config(3, 2, 2, 0), "a1h")
    assert state.current_player == 1
    assert_illegal(state, "b1v")
    assert_illegal(state, "b2v")
    assert "b2h" in rules.legal_actions(state)


def test_example_9_win_by_jumping():
    state = play(rules.Config(3, 2, 0, 0), "b2 b1")
    assert state.pawns == ((1, 1), (1, 0))
    assert state.winner == 1
    assert state.is_terminal
    assert rules.legal_actions(state) == []
    assert_illegal(state, "b3")
    assert_illegal(state, "pass")
    assert rules.perft(state, 0) == 1
    assert rules.perft(state, 1) == 0
    assert rules.perft(state, 2) == 0


def test_example_10_draw_at_ply_limit():
    config = replace(STANDARD, max_plies=2)
    before_limit = play(config, "e2")
    assert not before_limit.is_terminal
    assert before_limit.ply == 1

    drawn = rules.apply_action(before_limit, "e8")
    assert drawn.ply == 2
    assert drawn.winner is None
    assert drawn.is_terminal
    assert rules.legal_actions(drawn) == []
    assert_illegal(drawn, "e3")


@pytest.mark.parametrize(
    ("size", "players", "expected"),
    [
        (9, 4, ((4, 0), (0, 4), (4, 8), (8, 4))),
        (4, 4, ((2, 0), (0, 1), (1, 3), (3, 2))),
        (4, 2, ((2, 0), (1, 3))),
    ],
)
def test_rotated_start_squares(size, players, expected):
    state = rules.new_game(rules.Config(size, players, 0, 0))
    assert state.pawns == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("size", 2),
        ("size", 10),
        ("size", 9.0),
        ("players", 3),
        ("walls", -1),
        ("walls", 21),
        ("walls", True),
        ("max_plies", -1),
    ],
)
def test_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        replace(STANDARD, **{field: value})


def test_wall_inventory_upper_bound():
    state = rules.new_game(rules.Config(3, 4, 20, 0))
    assert state.walls_left == (20, 20, 20, 20)


def test_state_and_config_are_immutable():
    start = rules.new_game(STANDARD)
    moved = rules.apply_action(start, "e2")
    walled = rules.apply_action(moved, "e3v")

    assert start == rules.new_game(STANDARD)
    assert moved.pawns == ((4, 1), (4, 8))
    assert moved.walls_left == (10, 10)
    assert moved.walls == frozenset()
    assert moved.current_player == 1
    assert moved.ply == 1
    assert walled.pawns == moved.pawns
    assert walled.walls_left == (10, 9)
    assert walled.walls == frozenset({(4, 2, "v")})
    assert walled.current_player == 0
    assert walled.ply == 2
    with pytest.raises(FrozenInstanceError):
        walled.ply = 0
    with pytest.raises(FrozenInstanceError):
        walled.config.size = 3


def test_vertical_wall_overlap():
    state = play(STANDARD, "e3v")
    for action in ("e2v", "e3v", "e4v", "e3h"):
        assert_illegal(state, action)
    assert {"e1v", "e5v", "e2h", "e4h"} <= set(rules.legal_actions(state))


@pytest.mark.parametrize(
    ("placed", "cutting"),
    [
        pytest.param("a1h", "b1v", id="south"),
        pytest.param("a2v", "a1h", id="west"),
        pytest.param("b2h", "a2v", id="north"),
        pytest.param("b1v", "b2h", id="east"),
    ],
)
def test_wall_placement_checks_paths_for_every_seat(placed, cutting):
    # The barriers isolate two squares at one edge. Rotate for each seat.
    config = rules.Config(3, 4, 2, 0)
    assert cutting in rules.legal_actions(rules.new_game(config))
    state = play(config, placed)
    assert state.current_player == 1
    assert_illegal(state, cutting)


@pytest.mark.parametrize(
    ("record", "winner"),
    [("a1 b2 a3 c3 b1 c2", 1), ("a1 b2 b1", 2), ("a1 b2 a3 a2", 3)],
)
def test_four_player_goal_lines(record, winner):
    state = play(rules.Config(3, 4, 0, 0), record)
    assert state.winner == winner
    assert rules.legal_actions(state) == []


def test_win_takes_priority_on_last_ply():
    state = play(rules.Config(3, 2, 0, 2), "b2 b1")
    assert state.ply == 2
    assert state.is_terminal
    assert state.winner == 1


def test_pass_counts_toward_ply_limit():
    state = play(rules.Config(3, 4, 1, 5), "b1v b2 a1v c3 pass")
    assert state.ply == 5
    assert state.winner is None
    assert state.is_terminal
    assert rules.legal_actions(state) == []


def test_pass_when_walls_remain_but_no_placement_is_legal():
    state = play(rules.Config(3, 4, 2, 0), "b1v b2 a1v c3")
    assert state.walls_left[0] == 1
    assert rules.legal_actions(state) == ["pass"]


def test_pass_is_illegal_when_only_wall_placements_are_legal():
    state = play(rules.Config(5, 4, 3, 0), "c1v b3 c4 e2 b1v c3 c2 e3")
    assert pawn_moves(state) == []
    assert "a1h" in rules.legal_actions(state)
    assert_illegal(state, "pass")


def test_wall_is_illegal_without_inventory():
    state = rules.new_game(rules.Config(5, 2, 0, 0))
    assert rules.legal_actions(state) == ["b1", "c2", "d1"]
    assert_illegal(state, "a1h")
    assert_illegal(state, "pass")


@pytest.mark.parametrize(
    "action",
    [
        "",
        "e",
        "E2",
        "e02",
        "e2 ",
        " e2",
        "e2\n",
        "e\u0662",
        "\uff452",
        "e2H",
        "a1x",
        "a1vv",
        "PASS",
        "pass",
        "e0",
        "e10",
        "j1",
        "a9v",
        "i1h",
        "e1",
        "e3",
        "e9",
    ],
)
def test_rejects_malformed_or_illegal_action_strings(action):
    assert_illegal(rules.new_game(STANDARD), action)


def test_rejects_notation_outside_a_smaller_board():
    state = rules.new_game(rules.Config(3, 2, 2, 0))
    for action in ("d1", "a4", "c1v", "a3h"):
        assert_illegal(state, action)


def test_illegal_action_is_a_value_error():
    assert issubclass(rules.IllegalActionError, ValueError)


@pytest.mark.parametrize(
    ("config", "depth", "expected"),
    [
        pytest.param(STANDARD, 1, 131, id="9x9-two-player-depth-1"),
        pytest.param(STANDARD, 2, 16677, id="9x9-two-player-depth-2"),
        pytest.param(
            rules.Config(5, 4, 2, 0), 2, 1109, id="5x5-four-player-depth-2"
        ),
        pytest.param(
            rules.Config(3, 2, 1, 0), 4, 1172, id="3x3-two-player-depth-4"
        ),
    ],
)
def test_start_position_perft(config, depth, expected):
    assert rules.perft(rules.new_game(config), depth) == expected
