"""Check single-size and curriculum training settings."""

import importlib
from pathlib import Path

import pytest

core = pytest.importorskip("quoridor._core", reason="run make build first")
config = importlib.import_module("quoridor.nn.config")


def test_curriculum_toml_resolves_defaults_and_per_size_settings(
    tmp_path, monkeypatch
):
    configs = []
    native = core.SelfPlayConfig

    def capture(**fields):
        configs.append(fields)
        return native(**fields)

    monkeypatch.setattr(core, "SelfPlayConfig", capture)
    path = tmp_path / "curriculum.toml"
    path.write_text("[self_play]\nsizes = [5, 7, 9]\n", encoding="ascii")
    settings = config.load_config(path).self_play
    assert settings.board_sizes == (5, 7, 9)
    assert settings.size_weights is None
    assert [(entry["walls"], entry["max_plies"]) for entry in configs] == [
        (6, 80),
        (8, 112),
        (10, 144),
    ]

    configs.clear()
    path.write_text(
        """[self_play]
sizes = [7, 5]
size_weights = [3, 1]
walls = [0, 6]
max_plies = [6, 4]
""",
        encoding="ascii",
    )
    settings = config.load_config(path).self_play
    assert settings.board_sizes == (7, 5)
    assert settings.size_weights == (3, 1)
    assert [
        (entry["size"], entry["walls"], entry["max_plies"])
        for entry in configs
    ] == [(7, 0, 6), (5, 6, 4)]


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"sizes": []}, "nonempty"),
        ({"sizes": "5"}, "nonempty"),
        ({"sizes": [5, 5]}, "distinct"),
        ({"sizes": [True, 5]}, "between 3 and 9"),
        ({"sizes": [2, 9]}, "between 3 and 9"),
        ({"sizes": [5], "size": 3}, "size or sizes"),
        ({"size_weights": [1]}, "requires sizes"),
        ({"sizes": [5, 7], "size_weights": [1]}, "one entry per size"),
        ({"sizes": [5], "size_weights": [0]}, "finite and positive"),
        ({"sizes": [5], "size_weights": [-1]}, "finite and positive"),
        (
            {"sizes": [5], "size_weights": [float("inf")]},
            "finite and positive",
        ),
        ({"sizes": [5], "size_weights": [True]}, "finite and positive"),
        ({"sizes": [5], "walls": 1}, "one entry per size"),
        ({"sizes": [5], "walls": [0.5]}, "must be integers"),
        ({"sizes": [5], "walls": [-1]}, "walls per player"),
        ({"sizes": [5], "max_plies": [1, 2]}, "one entry per size"),
        ({"sizes": [5], "max_plies": [-1]}, "ply limit"),
    ],
)
def test_rejects_invalid_curricula(fields, error):
    with pytest.raises(ValueError, match=error):
        config.SelfPlayConfig(**fields)


def test_single_size_settings_keep_existing_values():
    defaults = config.SelfPlayConfig()
    assert defaults.board_sizes == (3,)
    assert defaults.walls is None
    assert defaults.max_plies == 48
    path = Path(config.__file__).parent / "configs" / "5x5.toml"
    settings = config.load_config(path).self_play
    assert settings.board_sizes == (5,)
    assert (settings.walls, settings.max_plies) == (4, 96)
    assert (settings.games, settings.pools, settings.batch_size) == (
        1024,
        2,
        2048,
    )
