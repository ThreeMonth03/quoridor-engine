"""Exercise every QTP command and its documented responses."""

import re
from time import monotonic

import pytest

from quoridor.qtp import QtpError
from quoridor.reference.rules import Config, legal_actions, new_game


def test_handshake_and_implicit_newgame(engine):
    identity = engine.qtp()
    assert identity == engine.identity
    assert identity.name and identity.version
    assert identity.options["player"].kind == "combo"
    assert set(identity.options["player"].choices) >= {
        "search",
        "greedy",
        "random",
    }
    seed = identity.options["seed"]
    assert seed.kind == "spin" and seed.minimum <= seed.default <= seed.maximum
    assert engine.state() == {
        "size": 9,
        "players": 2,
        "walls": 10,
        "max_plies": 0,
        "ply": 0,
        "to_move": 0,
        "result": "ongoing",
        "winner": None,
        "pawns": ["e1", "e9"],
        "walls_left": [10, 10],
        "distances": [8, 8],
        "placed": None,
        "record": None,
    }


def test_state_fields_wall_order_and_undo(engine):
    engine.newgame(size=9, players=2, walls=4, max_plies=20)
    for action in ("e2", "e8", "e3h", "a8h"):
        engine.play(action)
    assert engine.state() == {
        "size": 9,
        "players": 2,
        "walls": 4,
        "max_plies": 20,
        "ply": 4,
        "to_move": 0,
        "result": "ongoing",
        "winner": None,
        "pawns": ["e2", "e8"],
        "walls_left": [3, 3],
        "distances": [8, 8],
        "placed": ["e3h", "a8h"],
        "record": ["e2", "e8", "e3h", "a8h"],
    }
    assert engine.show()
    engine.undo()
    assert engine.state()["placed"] == ["e3h"]
    engine.position()
    assert engine.state()["record"] is None
    engine.newgame(players=4, size=4)
    assert engine.state()["pawns"] == ["c1", "a2", "b4", "d3"]
    assert engine.state()["walls_left"] == [5, 5, 5, 5]


def test_legal_is_sorted_and_includes_forced_pass(engine):
    expected = legal_actions(new_game(Config(9, 2, 10, 0)))
    assert len(expected) == 131
    assert engine.legal() == expected
    engine.newgame(size=3, players=4, walls=1)
    engine.position(["b1v", "b2", "a1v", "c3"])
    assert engine.legal() == ["pass"]
    engine.play("pass")
    assert engine.state()["to_move"] == 1
    assert engine.state()["record"][-1] == "pass"


@pytest.mark.parametrize(
    ("actions", "result", "winner"),
    [
        (["b2", "b1"], "win", 1),
        (["b2", "a3"], "draw", None),
    ],
)
def test_terminal_state(engine, actions, result, winner):
    engine.newgame(size=3, walls=0, max_plies=2)
    engine.position(actions)
    state = engine.state()
    assert (state["ply"], state["to_move"], state["result"]) == (
        2,
        None,
        result,
    )
    assert state["winner"] == winner
    assert engine.legal() == []
    with pytest.raises(QtpError, match="^game over$"):
        engine.go()
    engine.undo()
    assert engine.state()["result"] == "ongoing"


@pytest.mark.parametrize("player", ["search", "greedy", "random"])
def test_options_search_and_idle_stop(engine, player):
    engine.set_option("player", player)
    seed = engine.identity.options["seed"].default
    engine.set_option("seed", seed)
    prior = engine.state()
    infos = []
    action = engine.go(movetime=200, depth=1, nodes=100, on_info=infos.append)
    assert action in engine.legal()
    assert engine.state() == prior
    assert all(info.depth >= 0 for info in infos)
    if player != "search":
        engine.set_option("seed", seed)
        assert engine.go(movetime=200, depth=1, nodes=100) == action
    engine.stop()
    engine.play(action)
    assert engine.state()["record"] == [action]
    engine.quit()


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("bogus arg", "unknown command bogus"),
        ("newgame size=2", None),
        ("newgame size=10", None),
        ("newgame players=3", None),
        ("newgame walls=21", None),
        ("newgame max_plies=-1", None),
        ("newgame size=large", None),
        ("newgame box=5", None),
        ("setoption no_such_option=99", None),
        ("setoption player=unknown", None),
        ("setoption player", None),
        ("go depth=-1", None),
        ("go depth=oops", None),
        ("go wrong=5", None),
        ("play", None),
        ("play e9", "illegal action e9"),
        ("play J2", "illegal action J2"),
        ("position e2 J2", "illegal action J2 at ply 1"),
        ("position e2 e1", "illegal action e1 at ply 1"),
        ("state extra", None),
    ],
)
def test_errors_leave_state_unchanged(engine, command, message):
    engine.play("d1")
    prior = engine.state()
    pattern = r"^.+$" if message is None else f"^{re.escape(message)}$"
    with pytest.raises(QtpError, match=pattern):
        engine._request(command)
    assert engine.state() == prior


def test_undo_at_start(engine):
    with pytest.raises(QtpError, match="^nothing to undo$"):
        engine.undo()
    assert engine.state()["ply"] == 0


def test_wire_ignores_empty_lines_and_defers_state_during_go(engine):
    deadline = monotonic() + 5
    engine._send("")
    engine._send("go depth=1")
    engine._send("state")
    line = engine._read("go", deadline)
    while line.startswith("info depth "):
        line = engine._read("go", deadline)
    assert re.fullmatch(r"bestmove (d1|e2|f1|[a-h][1-8][hv])", line)
    assert engine._read("state", deadline) == (
        "ok size=9 players=2 walls=10 max_plies=0 ply=0 to_move=0"
        " result=ongoing winner=- pawns=e1,e9 walls_left=10,10"
        " distances=8,8 placed=- record=-"
    )
    assert engine._request("stop") == ("", [])
    payload, board = engine._request("show", ("#",))
    assert payload == "" and board
    engine.quit()
    assert engine._process.returncode == 0
