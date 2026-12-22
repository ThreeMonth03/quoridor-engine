"""Verify the pinned network and its QTP adapter."""

import os
import shlex
import subprocess
import sys
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import pytest
import torch

from contrib.external.claustrophobia_qtp import WEIGHTS_ENV, Evaluator
from quoridor import _core
from quoridor.qtp import Engine, QtpError
from quoridor.reference.rules import Config, legal_actions, new_game

COMMAND = [sys.executable, "-m", "contrib.external.claustrophobia_qtp"]


@pytest.fixture(scope="module")
def weights():
    path = os.environ.get(WEIGHTS_ENV)
    if not path:
        pytest.skip("set QUORIDOR_CLAUSTROPHOBIA_WEIGHTS to champion.pt")
    return Path(path)


def test_rejects_unverified_weights(tmp_path, monkeypatch):
    path = tmp_path / "champion.pt"
    path.write_bytes(b"")

    def reject_load(*_args, **_kwargs):
        pytest.fail("TorchScript was called before verifying the digest")

    monkeypatch.setattr(torch.jit, "load", reject_load)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Evaluator(path, torch.device("cpu"))


def test_real_policy_mass_and_values(weights):
    rng = Random(94)
    states = []
    for index in range(64):
        state = _core.GameState(9, 2, 10)
        for _ in range(index % 36):
            legal = state.legal_actions()
            pawns = [action for action in legal if len(action) == 2]
            child = state.copy()
            child.apply(rng.choice(pawns if rng.random() < 0.5 else legal))
            if child.is_terminal:
                break
            state = child
        states.append(state)
    features = np.stack([state.features() for state in states])
    mask = np.stack([state.policy_mask() for state in states])
    evaluate = Evaluator(weights, torch.device("cpu"))
    logits, value = evaluate(features, mask)
    mass = (torch.from_numpy(logits).softmax(dim=1).numpy() * mask).sum(axis=1)
    assert mass.min() >= 0.99, mass
    assert value.shape == (64, 5)
    assert np.all(value >= 0)
    np.testing.assert_array_equal(value[:, 2:], 0)
    np.testing.assert_allclose(value.sum(axis=1), 1, atol=1e-7)


def test_passes_shared_qtp_conformance(weights):
    # Cases requiring small boards or four players have 9x9 checks below.
    selected = (
        "external and not test_state_fields_wall_order_and_undo "
        "and not test_legal_is_sorted_and_includes_forced_pass "
        "and not test_terminal_state"
    )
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
            selected,
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=os.environ
        | {
            "QUORIDOR_ENGINE": shlex.join(COMMAND),
            WEIGHTS_ENV: str(weights),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.usefixtures("weights")
def test_qtp_supported_games():
    with Engine(COMMAND) as engine:
        assert engine.identity.name == "claustrophobia"
        assert engine.legal() == legal_actions(new_game(Config(9, 2, 10, 0)))
        engine.newgame(size=9, walls=4, max_plies=20)
        engine.position(["e2", "e8", "e3h", "a8h"])
        before = engine.state()
        assert before["placed"] == ["e3h", "a8h"]
        assert before["walls_left"] == [3, 3]
        for unsupported in ({"size": 5}, {"players": 4}):
            with pytest.raises(
                QtpError, match="requires a 9x9 two-player game"
            ):
                engine.newgame(**unsupported)
            assert engine.state() == before
        engine.undo()
        assert engine.state()["placed"] == ["e3h"]
        engine.position()
        assert engine.state()["record"] is None

        engine.newgame(walls=0, max_plies=1)
        engine.play("d1")
        assert engine.state()["result"] == "draw"
        assert engine.legal() == []
        with pytest.raises(QtpError, match="^game over$"):
            engine.go()
        engine.undo()
        assert engine.state()["result"] == "ongoing"

        engine.newgame(walls=0, max_plies=15)
        engine.position(
            [
                "e2",
                "d9",
                "e3",
                "d8",
                "e4",
                "d7",
                "e5",
                "d6",
                "e6",
                "d5",
                "e7",
                "d4",
                "e8",
                "d3",
                "e9",
            ]
        )
        assert engine.state()["result"] == "win"
        assert engine.state()["winner"] == 0
        assert engine.legal() == []
        with pytest.raises(QtpError, match="^game over$"):
            engine.go()


@pytest.mark.usefixtures("weights")
def test_qtp_search_limits_and_stop():
    with Engine(COMMAND) as engine:
        legal = engine.legal()
        before = engine.state()
        engine.set_option("simulations", 3)
        for limits, visits in (({}, 3), ({"nodes": 8}, 8), ({"depth": 1}, 1)):
            reports = []
            move = engine.go(**limits, on_info=reports.append)
            assert move in legal
            assert reports[-1].nodes == visits
            assert reports[-1].pv[0] == move
            assert engine.state() == before
        engine._send("go movetime=30000 nodes=1000000")
        assert engine._read("go", monotonic() + 5).startswith("info depth ")
        engine._send("state")
        deadline = monotonic() + 2
        engine._send("stop", deadline)
        assert engine._search_result("go", deadline, None) in legal
        assert engine._read("state", deadline).startswith("ok size=9 ")
