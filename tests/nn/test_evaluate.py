"""Check how paired evaluation reads training checkpoints."""

import importlib
import sys
from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip(
    "quoridor._core", reason="quoridor._core is unavailable (run make build)"
)
config_module = importlib.import_module("quoridor.nn.config")
evaluate = importlib.import_module("quoridor.nn.evaluate")
model_module = importlib.import_module("quoridor.nn.model")


def test_paired_evaluation_rejects_curriculum_checkpoint(
    tmp_path, monkeypatch, capsys
):
    checkpoint = tmp_path / "curriculum.pt"
    config = config_module.RunConfig(
        self_play=config_module.SelfPlayConfig(sizes=(5, 7, 9))
    )
    model = model_module.Network(**config.model.network_options())
    torch.save(
        {"config": asdict(config), "model": model.state_dict()}, checkpoint
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--checkpoint", str(checkpoint), "--device", "cpu"],
    )

    with pytest.raises(SystemExit) as error:
        evaluate.main()

    assert error.value.code == 2
    assert (
        "the comparison needs a single board size" in capsys.readouterr().err
    )
