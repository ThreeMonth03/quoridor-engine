"""Check single-size and curriculum training settings."""

import importlib
from pathlib import Path

import pytest

core = pytest.importorskip("quoridor._core", reason="run make build first")
config = importlib.import_module("quoridor.nn.config")


def test_cosine_learning_rate_uses_absolute_steps():
    settings = config.TrainingConfig(
        learning_rate=0.008,
        learning_rate_schedule="cosine",
        warmup_steps=2,
        decay_steps=6,
        final_learning_rate=0.002,
    )
    assert settings.rate_at_step(1) == 0.004
    assert settings.rate_at_step(2) == 0.008
    assert settings.rate_at_step(4) == pytest.approx(0.005)
    assert settings.rate_at_step(6) == settings.rate_at_step(100) == 0.002
    without_warmup = config.TrainingConfig(
        learning_rate_schedule="cosine", decay_steps=3
    )
    assert without_warmup.rate_at_step(1) == without_warmup.learning_rate


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"learning_rate_schedule": "step"}, "learning_rate_schedule"),
        ({"warmup_steps": -1}, "warmup_steps"),
        ({"decay_steps": 2.5}, "decay_steps"),
        (
            {
                "learning_rate_schedule": "cosine",
                "warmup_steps": 2,
                "decay_steps": 2,
            },
            "decay_steps must exceed",
        ),
        (
            {
                "learning_rate_schedule": "cosine",
                "decay_steps": 5,
                "final_learning_rate": 1,
            },
            "final_learning_rate exceeds learning_rate",
        ),
        ({"ema_decay": 1}, "ema_decay must be less than 1"),
        ({"value_mix": 1.1}, "value_mix must be at most 1"),
        ({"gradient_clip": float("inf")}, "invalid gradient_clip"),
    ],
)
def test_rejects_invalid_training_options(fields, message):
    with pytest.raises(ValueError, match=message):
        config.TrainingConfig(**fields)


def test_global_pooling_must_be_a_nonnegative_integer():
    with pytest.raises(ValueError, match="global_pooling.*integer"):
        config.ModelConfig(global_pooling=True)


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
solve_races = true
opening_plies = 3
""",
        encoding="ascii",
    )
    settings = config.load_config(path).self_play
    assert settings.board_sizes == (7, 5)
    assert settings.size_weights == (3, 1)
    assert all(entry["solve_races"] for entry in configs)
    assert all(entry["opening_plies"] == 3 for entry in configs)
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
    assert not defaults.solve_races and defaults.opening_plies == 0
    path = Path(config.__file__).parent / "configs" / "5x5.toml"
    settings = config.load_config(path).self_play
    assert settings.board_sizes == (5,)
    assert (settings.walls, settings.max_plies) == (4, 96)
    assert (settings.games, settings.pools, settings.batch_size) == (
        1024,
        2,
        2048,
    )


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"opening_plies": -1}, "opening_plies must be a nonnegative integer"),
        (
            {"opening_plies": True},
            "opening_plies must be a nonnegative integer",
        ),
        ({"solve_races": 1}, "solve_races must be a boolean"),
    ],
)
def test_rejects_invalid_race_and_opening_settings(fields, error):
    with pytest.raises(ValueError, match=error):
        config.SelfPlayConfig(**fields)


def test_native_opening_limit_must_be_nonnegative():
    with pytest.raises(ValueError, match="opening_plies must be nonnegative"):
        core.SelfPlayConfig(opening_plies=-1)


def test_inference_toml_uses_configured_or_default_buckets(tmp_path):
    path = tmp_path / "inference.toml"
    path.write_text("[self_play]\nbatch_size = 17\n", encoding="ascii")
    defaults = config.load_config(path).inference
    assert not defaults.compile
    assert defaults.batch_buckets == (1, 8, 17)


def test_default_buckets_step_by_128_up_to_a_large_batch(tmp_path):
    path = tmp_path / "inference.toml"
    path.write_text("[self_play]\nbatch_size = 640\n", encoding="ascii")
    settings = config.load_config(path).inference
    assert settings.batch_buckets == (1, 8, 32, 64, 128, 256, 384, 512, 640)

    path.write_text(
        """[self_play]
batch_size = 2048
[inference]
compile = true
batch_buckets = [64, 256, 1024, 2048]
""",
        encoding="ascii",
    )
    settings = config.load_config(path).inference
    assert settings.compile
    assert settings.batch_buckets == (64, 256, 1024, 2048)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ("compile = 1", "boolean"),
        ('batch_buckets = "128"', "nonempty"),
        ("batch_buckets = []", "nonempty"),
        ("batch_buckets = [0, 128]", "positive integers"),
        ("batch_buckets = [true, 128]", "positive integers"),
        ("batch_buckets = [128, 128]", "strictly increasing"),
        ("batch_buckets = [128, 8]", "strictly increasing"),
        ("batch_buckets = [8, 64]", "must equal batch_size"),
        ("batch_buckets = [8, 256]", "must equal batch_size"),
    ],
)
def test_rejects_invalid_inference_toml(tmp_path, fields, error):
    path = tmp_path / "inference.toml"
    path.write_text(f"[inference]\n{fields}\n", encoding="ascii")
    with pytest.raises(ValueError, match=error):
        config.load_config(path)


def test_shipped_9x9_curriculum_keeps_its_published_settings():
    path = Path(config.__file__).parent / "configs" / "9x9.toml"
    settings = config.load_config(path)
    assert (settings.model.blocks, settings.model.channels) == (6, 64)
    play = settings.self_play
    assert play.board_sizes == (5, 7, 9)
    assert play.size_weights == (0.1, 0.2, 0.7)
    assert play.max_plies == (96, 128, 200)
    assert (play.root, play.gumbel_actions) == ("gumbel", 16)
    assert (play.full_visits, play.fast_visits) == (64, 16)
    assert settings.inference.compile
    assert settings.inference.batch_buckets[-1] == play.batch_size
