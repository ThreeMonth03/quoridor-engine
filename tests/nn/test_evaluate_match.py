"""Check the checkpoint comparison command on a small CPU board."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("quoridor._core", reason="run make build first")
evaluate = importlib.import_module("quoridor.nn.evaluate")
model = importlib.import_module("quoridor.nn.model")


def test_evaluate_plays_two_games(tmp_path: Path) -> None:
    checkpoint = tmp_path / "network.pt"
    settings = {"blocks": 1, "channels": 8}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(27)
        network = model.Network(**settings)
    torch.save(
        {
            "config": {
                "model": settings,
                "cpu_threads": 1,
                "self_play": {
                    "size": 3,
                    "walls": 0,
                    "max_plies": 6,
                    "full_visits": 4,
                },
            },
            "model": network.state_dict(),
        },
        checkpoint,
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "quoridor.nn.evaluate",
            "--checkpoint",
            str(checkpoint),
            "--device",
            "cpu",
            "--games",
            "2",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    fields = dict(field.split("=", 1) for field in result.stdout.split())
    wins, losses, draws = (
        int(fields[name]) for name in ("wins", "losses", "draws")
    )
    assert fields["visits"] == "4"
    assert min(wins, losses, draws) >= 0
    assert wins + losses + draws == 2
    assert fields["score"] == f"{(wins + draws / 2) / 2:.3f}"


@pytest.mark.parametrize(
    ("self_play", "options", "message"),
    [
        pytest.param(
            {},
            ["--games", "0"],
            "games must be a positive even count",
            id="zero",
        ),
        pytest.param(
            {},
            ["--games", "3"],
            "games must be a positive even count",
            id="odd",
        ),
        pytest.param(
            {}, ["--seed", "-1"], "seed must be nonnegative", id="seed"
        ),
        pytest.param(
            {"players": 4},
            [],
            "the comparison needs two players and a finite ply limit",
            id="players",
        ),
        pytest.param(
            {"max_plies": 0},
            [],
            "the comparison needs two players and a finite ply limit",
            id="ply-limit",
        ),
        pytest.param(
            {}, ["--visits", "0"], "visits must be positive", id="visits"
        ),
        pytest.param(
            {},
            ["--device", "cuda"],
            "CUDA was requested but is unavailable",
            id="device",
        ),
    ],
)
def test_evaluate_rejects_invalid_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    self_play: dict[str, int],
    options: list[str],
    message: str,
) -> None:
    checkpoint = tmp_path / "network.pt"
    torch.save({"config": {"self_play": self_play}}, checkpoint)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys, "argv", ["evaluate", "--checkpoint", str(checkpoint), *options]
    )
    with pytest.raises(SystemExit) as error:
        evaluate.main()
    assert error.value.code == 2
    assert (
        capsys.readouterr().err.splitlines()[-1]
        == f"evaluate: error: {message}"
    )
