"""Verify the external QTP adapter against the Python rules."""

import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from quoridor.reference import rules

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    not os.environ.get("QUORIDOR_GORISANSON_DIR") or NODE is None,
    reason="requires Node and QUORIDOR_GORISANSON_DIR",
)


def session(commands: list[str]) -> list[str]:
    result = subprocess.run(
        [NODE, ROOT / "contrib/external/gorisanson_qtp.js"],
        input="\n".join(commands) + "\n",
        capture_output=True,
        text=True,
        encoding="ascii",
        check=True,
        timeout=10,
    )
    assert not result.stderr
    return result.stdout.splitlines()


def legal_line(state: rules.State) -> str:
    return " ".join(["ok", *rules.legal_actions(state)])


@pytest.mark.parametrize("seed,walls", [(5, 0), (17, 1), (23, 10), (37, 20)])
def test_legal_at_every_ply(seed: int, walls: int) -> None:
    rng = random.Random(seed)
    state = rules.new_game(rules.Config(9, 2, walls, 48))
    commands = [f"newgame walls={walls} max_plies=48"]
    expected = ["ok"]
    while True:
        legal = rules.legal_actions(state)
        commands.append("legal")
        expected.append(" ".join(["ok", *legal]))
        if state.is_terminal:
            break
        action = rng.choice(legal)
        commands.append(f"play {action}")
        expected.append("ok")
        state = rules.apply_action(state, action)
    assert session(commands) == expected


@pytest.mark.parametrize(
    "record,pawn_moves",
    [
        ("e2 e8 e3 e7 e4 e6 e5", "d6 e4 e7 f6"),
        ("e2 e8 e3 e7 e4 e6 e3h e5 a8h", "d4 d5 e6 f4 f5"),
        ("e2 d9 e3 a1h e4 d8 e5 d9 e6 d8 e7 d9 e8 e9", "d8 d9 e7 f8 f9"),
    ],
    ids=["straight-jump", "wall-diagonal", "edge-diagonal"],
)
def test_legal_jump_positions(record: str, pawn_moves: str) -> None:
    state = rules.new_game(rules.Config(9, 2, 10, 0))
    for action in record.split():
        state = rules.apply_action(state, action)
    reply = session([f"position {record}", "legal"])
    assert reply == ["ok", legal_line(state)]
    assert [move for move in reply[1].split()[1:] if len(move) == 2] == (
        pawn_moves.split()
    )


def test_every_opening_action_replays() -> None:
    state = rules.new_game(rules.Config(9, 2, 10, 0))
    commands = ["legal"]
    expected = [legal_line(state)]
    for action in rules.legal_actions(state):
        commands.extend([f"position {action}", "legal"])
        expected.extend(["ok", legal_line(rules.apply_action(state, action))])
    assert session(commands) == expected


def test_wall_that_would_cut_a_path() -> None:
    record = "a1h a8h c1h c8h e1h e8h g1h"
    state = rules.new_game(rules.Config(9, 2, 10, 0))
    for action in record.split():
        state = rules.apply_action(state, action)
    legal = legal_line(state)
    assert "h1v" not in legal.split()
    assert session([f"position {record}", "play h1v", "legal"]) == [
        "ok",
        "error illegal action h1v",
        legal,
    ]


def test_rejected_position_and_config_preserve_state() -> None:
    initial = (
        "ok size=9 players=2 walls=3 max_plies=3 ply=2 to_move=0 "
        "result=ongoing winner=- pawns=e2,e8 walls_left=3,3 "
        "distances=7,7 placed=- record=e2,e8"
    )
    draw = (
        "ok size=9 players=2 walls=3 max_plies=3 ply=3 to_move=- "
        "result=draw winner=- pawns=e2,e8 walls_left=2,3 "
        "distances=8,8 placed=e3h record=e2,e8,e3h"
    )
    assert session(
        [
            "newgame walls=3 max_plies=3",
            "play e2",
            "play e8",
            "position a1v a1h",
            "newgame size=5",
            "newgame players=4",
            "play i1v",
            "state",
            "play e3h",
            "state",
            "legal",
            "go",
            "undo",
            "state",
        ]
    ) == [
        "ok",
        "ok",
        "ok",
        "error illegal action a1h at ply 1",
        "error unsupported configuration",
        "error unsupported configuration",
        "error illegal action i1v",
        initial,
        "ok",
        draw,
        "ok",
        "error game over",
        "ok",
        initial,
    ]


def test_win_takes_precedence_over_ply_limit() -> None:
    record = "e2 d9 e3 a1h e4 d8 e5 d9 e6 d8 e7 d9 e8 e9 d9"
    _, _, state, legal = session(
        [
            "newgame max_plies=15",
            f"position {record}",
            "state",
            "legal",
        ]
    )
    assert "ply=15 to_move=- result=win winner=0 pawns=d9,e9" in state
    assert "distances=0,8" in state
    assert legal == "ok"


def test_search_limits_and_seed() -> None:
    responses = session(
        [
            "position e2 e8 e3h",
            "legal",
            "setoption seed=23",
            "go nodes=100",
            "setoption seed=23",
            "go nodes=100",
            "go depth=1 nodes=100",
            "go nodes=1",
        ]
    )
    legal = responses[1].split()[1:]
    searches = [line for line in responses if line.startswith("info ")]
    bestmoves = [
        line.split()[1] for line in responses if line.startswith("bestmove ")
    ]
    assert len(searches) == len(bestmoves) == 4
    assert all(move in legal for move in bestmoves)
    assert bestmoves[0] == bestmoves[1]
    assert all(" nodes 100 " in info for info in searches[:2])
    assert searches[2].startswith("info depth 1 nodes 2 ")
    assert " nodes 1 " in searches[3]


def test_stop_and_movetime() -> None:
    responses = session(
        [
            "position e2 e8 e3h",
            "legal",
            "setoption simulations=200000",
            "stop",
            "go",
            "state",
            "stop",
            "go movetime=50",
        ]
    )
    position, legal, option, idle = responses[:4]
    stopped, first, state, timed, second = responses[4:]
    assert position == option == idle == "ok"
    for info, response in [(stopped, first), (timed, second)]:
        command, action = response.split()
        assert command == "bestmove"
        assert action in legal.split()[1:]
        assert int(info.split(" time ")[1].split()[0]) < 250
    assert state.startswith("ok size=9")
    assert state.endswith("placed=e3h record=e2,e8,e3h")


def test_quit_during_search_with_stdin_open() -> None:
    with subprocess.Popen(
        [NODE, ROOT / "contrib/external/gorisanson_qtp.js"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="ascii",
    ) as process:
        assert process.stdin and process.stdout and process.stderr
        try:
            process.stdin.write(
                "position e2 e8 e3h\nsetoption simulations=200000\ngo\nquit\n"
            )
            process.stdin.flush()
            assert process.wait(timeout=2) == 0
            assert process.stdout.read().splitlines() == ["ok", "ok"]
            assert not process.stderr.read()
        finally:
            if process.poll() is None:
                process.kill()
