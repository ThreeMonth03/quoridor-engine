import random
import sys
from textwrap import dedent

import pytest

from contrib.great_escape.referee import (
    Board,
    IllegalActionError,
    Pawn,
    Wall,
    parse_action,
    play_match,
    random_board,
)


def make_board(*walls: Wall) -> Board:
    return Board([Pawn((0, 1), 10), Pawn((8, 2), 10)], list(walls))


def test_published_wall_blocks_both_edges_in_both_directions():
    board = make_board()
    assert not board.apply(0, Wall(1, 1, "V"))
    assert board.blocked == {((0, 1), (1, 1)), ((0, 2), (1, 2))}
    pawn = board.pawns[0]
    assert pawn is not None
    for row in (1, 2):
        for start, step in ((0, "RIGHT"), (1, "LEFT")):
            pawn.cell = (start, row)
            with pytest.raises(IllegalActionError, match="crosses a wall"):
                board.apply(0, step)
            assert pawn.cell == (start, row)
    pawn.cell = (0, 3)
    assert not board.apply(0, "RIGHT")
    assert pawn.cell == (1, 3)


@pytest.mark.parametrize("wall", [Wall(1, 1, "V"), Wall(1, 2, "V")])
def test_exact_and_partial_overlap(wall):
    board = make_board(Wall(1, 1, "V"))
    with pytest.raises(IllegalActionError, match="overlaps"):
        board.apply(0, wall)
    assert board.walls == [Wall(1, 1, "V")]


@pytest.mark.parametrize("reverse", [False, True])
def test_wall_midpoints_cannot_cross(reverse):
    walls = [Wall(0, 2, "H"), Wall(1, 1, "V")]
    if reverse:
        walls.reverse()
    board = make_board(walls[0])
    with pytest.raises(IllegalActionError, match="crosses another wall"):
        board.apply(0, walls[1])


def test_vertical_fits_between_two_horizontal_walls():
    board = make_board(Wall(0, 2, "H"), Wall(2, 2, "H"))
    wall = Wall(2, 1, "V")
    assert not board.apply(0, wall)
    assert board.walls[-1] == wall
    assert len(board.blocked) == 6


@pytest.mark.parametrize(
    "wall",
    [
        Wall(8, 2, "H"),
        Wall(1, 0, "H"),
        Wall(1, 9, "H"),
        Wall(7, 8, "V"),
        Wall(0, 1, "V"),
        Wall(9, 1, "V"),
    ],
)
def test_wall_edge_overflow(wall):
    board = make_board()
    with pytest.raises(IllegalActionError, match="wall leaves the board"):
        board.apply(0, wall)
    assert not board.blocked


def test_boundary_movement_and_no_inventory():
    board = make_board()
    with pytest.raises(IllegalActionError, match="movement leaves the board"):
        board.apply(0, "LEFT")
    pawn = board.pawns[0]
    assert pawn is not None
    pawn.walls_left = 0
    with pytest.raises(IllegalActionError, match="no walls left"):
        board.apply(0, Wall(1, 1, "V"))


@pytest.mark.parametrize(
    ("player", "actor", "corner", "vertical", "horizontal"),
    [
        (0, 1, (0, 0), Wall(1, 0, "V"), Wall(0, 2, "H")),
        (1, 0, (8, 0), Wall(8, 0, "V"), Wall(7, 2, "H")),
        (2, 0, (8, 0), Wall(8, 0, "V"), Wall(7, 2, "H")),
        (2, 2, (0, 0), Wall(1, 0, "V"), Wall(0, 2, "H")),
    ],
)
def test_wall_cannot_cut_any_active_players_last_path(
    player, actor, corner, vertical, horizontal
):
    pawns = [Pawn((0, 4), 6), Pawn((8, 4), 6), Pawn((4, 0), 6)]
    pawns[player].cell = corner
    board = Board(pawns, [vertical])
    with pytest.raises(IllegalActionError, match=rf"cuts player {player}"):
        board.apply(actor, horizontal)
    assert board.walls == [vertical]
    assert board.blocked == set(vertical.edges())
    assert pawns[actor].walls_left == 6
    assert board.shortest_path(corner, player) is not None
    if player != actor:
        board.pawns[player] = None
        assert not board.apply(actor, horizontal)


def test_pawns_can_share_a_cell_and_do_not_jump():
    board = Board([Pawn((3, 4), 10), Pawn((4, 4), 10)])
    assert not board.apply(0, "RIGHT")
    assert board.pawns == [Pawn((4, 4), 10), Pawn((4, 4), 10)]
    assert not board.apply(1, "LEFT")
    assert board.pawns == [Pawn((4, 4), 10), Pawn((3, 4), 10)]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("RIGHT", "RIGHT"),
        ("DOWN with a message", "DOWN"),
        ("1 1 V", Wall(1, 1, "V")),
        ("0 2 H " + "x" * 20, Wall(0, 2, "H")),
    ],
)
def test_parse_action(line, expected):
    assert parse_action(line) == expected


@pytest.mark.parametrize(
    "line",
    [
        "",
        "JUMP",
        "left",
        "0 0 X",
        "-1 1 H",
        "2 3 4 V",
        "UP " + "x" * 21,
        "UP hello\x00",
        "UP\nDOWN",
    ],
)
def test_invalid_action_lines(line):
    with pytest.raises(IllegalActionError):
        parse_action(line)


def test_protocol_rows_and_three_player_wall_option():
    rng = random.Random(63)
    board = random_board(3, rng, 4)
    assert board.pawns == [Pawn((0, 7), 4), Pawn((8, 7), 4), Pawn((4, 0), 4)]
    board.walls.append(Wall(1, 1, "V"))
    board.pawns[1] = None
    assert board.turn_input() == b"0 7 4\n-1 -1 -1\n4 0 4\n1\n1 1 V\n"


STUB = """\
import sys
width, height, players, seat = (int(input()) for _ in range(4))
assert (width, height) == (9, 9)
round_number = 0
while first := sys.stdin.readline():
    pawns = [first.split(), *(input().split() for _ in range(players - 1))]
    walls = [input() for _ in range(int(input()))]
    round_number += 1
"""


def stub(action: str) -> list[str]:
    body = "\n".join(
        "    " + line for line in dedent(action).strip().splitlines()
    )
    return [sys.executable, "-u", "-c", STUB + body]


@pytest.mark.parametrize(
    ("script", "kind", "reason"),
    [
        (
            "import time\nprint('RIGHT', end='')\ntime.sleep(5)",
            "timeout",
            "output line",
        ),
        ("print('NOT A MOVE')", "illegal", "syntax"),
        ("print('LEFT')", "illegal", "leaves the board"),
        ("sys.stdout.buffer.write(b'UP\\nUP\\n')", "illegal", "more than one"),
        ("sys.stdout.buffer.write(b'\\xff\\n')", "illegal", "UTF-8"),
        ("sys.exit(0)", "illegal", "without an output line"),
    ],
)
def test_process_forfeit(script, kind, reason):
    result = play_match(
        [stub(script), stub("print('LEFT')")],
        rng=random.Random(63),
        timeout_ms=250,
    )
    assert result.places == (2, 1)
    assert result.rounds == 1
    (forfeit,) = result.forfeits
    assert (forfeit.player, forfeit.kind) == (0, kind)
    assert reason in forfeit.reason
    if kind == "timeout":
        assert result.worst_ms[0] >= 250


def test_three_player_removals_are_reported_before_remaining_turns():
    south = stub("""
        assert pawns[1] == ['-1', '-1', '-1']
        if round_number == 8:
            assert pawns[0] == ['-1', '-1', '-1']
        print('DOWN')
    """)
    result = play_match(
        [stub("print('RIGHT')"), stub("print('INVALID')"), south],
        rng=random.Random(63),
        timeout_ms=250,
    )
    assert result.places == (1, 3, 2)
    assert result.rounds == 8
    assert [forfeit.player for forfeit in result.forfeits] == [1]


@pytest.mark.parametrize("players", [2, 3])
def test_round_limit_ties_remaining_pawns(players):
    vertical = stub("print('DOWN' if pawns[seat][1] == '0' else 'UP')")
    horizontal = stub("print('RIGHT' if pawns[seat][0] == '0' else 'LEFT')")
    commands = (
        [vertical, vertical]
        if players == 2
        else [
            stub("print('RIGHT')"),
            vertical,
            horizontal,
        ]
    )
    result = play_match(commands, rng=random.Random(6), timeout_ms=250)
    assert result.places == ((1, 1) if players == 2 else (1, 2, 2))
    assert result.rounds == 100
    assert not result.forfeits
