"""Verify QTP conformance and legal play with a tiny network."""

import importlib
import os
import shlex
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import pytest

from quoridor.qtp import Engine
from quoridor.ui.game import Config, Game, Seat

pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
core = pytest.importorskip("quoridor._core", reason="run make build first")
model = importlib.import_module("quoridor.nn.model")


@pytest.fixture(scope="module")
def nn_checkpoint(tmp_path_factory):
    checkpoint = tmp_path_factory.mktemp("nn-engine") / "ckpt-0000.pt"
    settings = {"blocks": 1, "channels": 8}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(27)
        network = model.Network(**settings)
    torch.save(
        {
            "config": {"model": settings, "cpu_threads": 1},
            "model": network.state_dict(),
        },
        checkpoint,
    )
    return checkpoint


def command(checkpoint, device):
    return [
        sys.executable,
        "-m",
        "quoridor.nn.engine",
        "--checkpoint",
        str(checkpoint),
        "--device",
        device,
    ]


@pytest.fixture(scope="module")
def nn_command(nn_checkpoint):
    return command(nn_checkpoint, "cpu")


def test_nn_engine_passes_qtp_conformance(nn_command):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/qtp/test_conformance.py",
            "-k",
            "external",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=os.environ | {"QUORIDOR_ENGINE": shlex.join(nn_command)},
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_search_limits_and_four_player_progress(nn_command):
    with Engine(nn_command) as engine:
        assert engine.identity.options["simulations"].default == 800
        engine.newgame(size=4, players=4, walls=1)
        engine.play("c2")
        before = engine.state()
        assert before["to_move"] == 1
        legal = engine.legal()
        engine.set_option("simulations", 3)

        for limits, visits in (
            ({}, 3),
            ({"nodes": 11}, 11),
            ({"movetime": 1000, "nodes": 11, "depth": 1}, 1),
            ({"movetime": 30}, None),
        ):
            reports = []
            move = engine.go(**limits, on_info=reports.append)
            assert move in legal
            assert engine.state() == before
            final = reports[-1]
            assert final.score_type == "cp"
            assert -25 <= final.score <= 75
            if visits is not None:
                assert final.nodes == visits
            else:
                assert final.time >= 30
            if "depth" in limits:
                assert final.depth == limits["depth"]

            state = core.GameState(4, 4, 1)
            state.apply("c2")
            assert final.pv[0] == move
            for action in final.pv:
                state.apply(action)


def test_stop_interrupts_long_search_and_returns_legal_move(nn_command):
    with Engine(nn_command) as engine:
        legal = engine.legal()
        engine._send("go movetime=30000 nodes=1000000")
        assert engine._read("go", monotonic() + 5).startswith("info depth ")
        engine._send("state")
        deadline = monotonic() + 2
        engine._send("stop", deadline)
        assert engine._search_result("go", deadline, None) in legal
        assert engine._read("state", deadline).startswith("ok size=9 ")
        engine.stop()


def test_nn_engine_reports_a_solved_race(nn_command):
    with Engine(nn_command) as engine:
        engine.newgame(size=3, walls=0, max_plies=2)
        engine.play("b2")
        reports = []
        assert engine.go(nodes=800, on_info=reports.append) == "b1"
        (report,) = reports
        assert report.depth == 1 and report.nodes == 0
        assert report.score_type == "cp" and report.score == 100
        assert report.pv == ("b1",)


def test_ranked_network_search_keeps_the_move_and_reports_branch_values(
    nn_command,
):
    with Engine(nn_command) as engine:
        assert engine.identity.options["multipv"].default == 1
        engine.newgame(size=5, walls=2)
        expected = []
        move = engine.go(nodes=800, on_info=expected.append)
        engine.set_option("multipv", 1)
        single = []
        assert engine.go(nodes=800, on_info=single.append) == move
        old, new = expected[-1], single[-1]
        assert (old.depth, old.pv, old.score, old.nodes) == (
            new.depth,
            new.pv,
            new.score,
            new.nodes,
        )
        assert new.multipv is None

        engine.set_option("multipv", 3)
        reports = []
        assert (
            engine.go(
                nodes=800, on_info=reports.append, on_variation=reports.append
            )
            == move
        )
        final = reports[-3:]
        assert [line.multipv for line in final] == [1, 2, 3]
        assert all(line.depth == final[0].depth for line in final)
        assert all(line.nodes == 800 for line in final)
        assert final[0].pv == single[-1].pv
        assert len({line.pv[0] for line in final}) == 3
        assert len({line.score for line in final}) > 1
        for line in final:
            state = core.GameState(5, 2, 2)
            for action in line.pv:
                state.apply(action)


def test_network_analyzer_returns_ranked_candidates_in_the_ui(nn_command):
    config = Config(5, 2, 2, (Seat("human"), Seat("human")))
    game = Game(nn_command, config, analysis_time_ms=1000)
    game.start()
    try:
        deadline = monotonic() + 10
        snapshot = game.snapshot()
        while snapshot["analysis_pending"] and monotonic() < deadline:
            sleep(0.02)
            snapshot = game.snapshot()
        assert snapshot["analysis_error"] is None
        (entry,) = snapshot["analysis"]
        assert entry["win_probability"][0] == (1 + entry["score"] / 100) / 2
        assert len(entry["candidates"]) == 3
        assert entry["candidates"][0]["action"] == entry["action"]
        assert len({move["action"] for move in entry["candidates"]}) == 3
        for move in entry["candidates"]:
            assert move["action"] in snapshot["legal"]
            assert move["pv"][0] == move["action"]
            assert sum(move["win_probability"]) == pytest.approx(1)
    finally:
        game.close()


def test_compile_flag_keeps_cpu_engine_playable(nn_command):
    with Engine([*nn_command, "--compile"]) as engine:
        assert engine.go(nodes=16) in engine.legal()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_nn_engine_plays_a_legal_game_over_qtp(nn_checkpoint, device):
    state = core.GameState(5, 2, 4, 24)
    with Engine(command(nn_checkpoint, device), timeout=30) as engine:
        engine.newgame(size=5, players=2, walls=4, max_plies=24)
        while not state.is_terminal:
            legal = set(state.legal_actions())
            assert set(engine.legal()) == legal
            action = engine.go(nodes=16)
            assert action in legal
            state.apply(action)
            engine.play(action)
        assert engine.state()["result"] == (
            "draw" if state.winner is None else "win"
        )
