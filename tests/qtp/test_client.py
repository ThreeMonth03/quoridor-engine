"""Check search streaming, transport errors, and reference engine behavior."""

import sys
from pathlib import Path
from threading import Event, Thread

import pytest

from quoridor.qtp import Engine, Info, QtpError

_REFERENCE = [sys.executable, "-m", "quoridor.reference.engine"]
_STUB = [sys.executable, str(Path(__file__).with_name("engine_stub.py"))]


@pytest.mark.parametrize("mode", ["active", "late"])
def test_info_fields_and_stop_keeps_next_response_aligned(mode):
    with Engine([*_STUB, mode]) as engine:
        assert engine.identity.options["log"].default == "quiet"
        received = []

        def on_info(info):
            received.append(info)
            if info.depth == 1:
                engine.stop()

        assert engine.go(on_info=on_info) == "e2"
        assert received == [
            Info(1, "cp", -5, 6, 2000, 3, ("e2", "e8")),
            Info(2, "win", 7, pv=("e2",)),
            Info(3, "loss", 8),
        ]
        assert engine.state()["ply"] == 0


def test_stop_from_another_thread():
    with Engine([*_STUB, "active"], timeout=2) as engine:
        searching = Event()
        result = []

        def search():
            result.append(engine.go(on_info=lambda _: searching.set()))

        worker = Thread(target=search)
        worker.start()
        try:
            assert searching.wait(1)
            engine.stop()
        finally:
            worker.join(timeout=3)
        assert result == ["e2"]


def test_ranked_search_routes_alternates_away_from_the_best_line():
    with Engine([*_STUB, "ranked"]) as engine:
        latest = []
        assert engine.go(on_info=latest.append) == "e2"
        assert [(info.depth, info.multipv) for info in latest] == [
            (1, 1),
            (2, 1),
        ]
        alternate = []
        assert engine.go(on_variation=alternate.append) == "e2"
        assert alternate[-1] == Info(2, "cp", -10, pv=("d1", "e8"), multipv=2)


def test_rank_zero_is_invalid():
    with (
        Engine([*_STUB, "bad_rank"]) as engine,
        pytest.raises(QtpError, match="Invalid search info"),
    ):
        engine.go()


def test_timeout_and_forced_shutdown():
    with Engine([*_STUB, "hang"], timeout=0.5) as engine:
        with pytest.raises(QtpError, match="Timed out waiting for 'go'"):
            engine.go(timeout=0.05)
        with pytest.raises(QtpError, match="closed or unusable"):
            engine.state()
    assert engine._process.poll() < 0
    engine.close()


def test_engine_crash_is_reported():
    with (
        Engine([*_STUB, "crash"]) as engine,
        pytest.raises(QtpError, match="Engine exited"),
    ):
        engine.go()


def test_timeout_includes_writing_a_long_command():
    with (
        Engine([*_STUB, "no_read"], timeout=0.5) as engine,
        pytest.raises(QtpError, match="Timed out sending 'position'"),
    ):
        engine.position(["e2"] * 100_000)
    assert engine._process.poll() < 0


def test_reference_search_streams_and_keeps_position():
    with Engine(_REFERENCE) as engine:
        engine.position(["e2", "e8", "e3h"])
        initial = engine.state()
        for player in ("greedy", "search", "random"):
            engine.set_option("player", player)
            engine.set_option("seed", 12)
            infos = []
            action = engine.go(on_info=infos.append)
            assert infos and infos[0].depth == 1
            assert infos[0].pv == (action,)
            assert action in engine.legal()
            if player in ("greedy", "search"):
                assert action == "e7"
            assert engine.state() == initial


def test_input_is_a_single_ascii_line():
    with Engine(_REFERENCE) as engine:
        with pytest.raises(QtpError, match="single printable ASCII words"):
            engine.play("e2\nquit")
        assert engine.state()["ply"] == 0
