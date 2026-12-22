"""Check replay augmentation, persistence, and exact CPU continuation."""

import csv
import importlib
import subprocess
import sys
from collections import defaultdict
from dataclasses import replace

import pytest

from quoridor.qtp import Engine

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
core = pytest.importorskip("quoridor._core", reason="run make build first")
replay = importlib.import_module("quoridor.nn.replay")


def example(players=2, category=1, size=5):
    state = core.GameState(size, players, 1)
    state.apply("a1h")
    features, mask = state.features(), state.policy_mask()
    policy = np.zeros(mask.shape, dtype=np.float32)
    policy[np.flatnonzero(mask)[0]] = 1
    return {
        "features": features,
        "legal_mask": mask,
        "policy": policy,
        "value_category": category,
        "players": players,
    }


def test_replay_mirrors_policy_mask_features_and_four_player_outcome():
    examples = [example(2), example(4), example(4)]
    original = {
        name: np.stack([sample[name] for sample in examples])
        for name in replay.FIELDS
    }
    original["root_value"] = np.array(
        [
            [0.25, 0.5, 0, 0, 0.25],
            [0.1, 0.2, 0.3, 0.35, 0.05],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    batch = {name: array.copy() for name, array in original.items()}
    rows = np.array([True, True, False])
    replay.mirror_rows(batch, rows)
    np.testing.assert_array_equal(batch["value_category"], [1, 3, 1])
    expected_values = original["root_value"].copy()
    expected_values[1] = expected_values[1, [0, 3, 2, 1, 4]]
    np.testing.assert_array_equal(batch["root_value"], expected_values)
    np.testing.assert_array_equal(
        batch["features"][rows],
        core.mirror_features(original["features"][rows]),
    )
    for name in ("legal_mask", "policy"):
        np.testing.assert_array_equal(
            batch[name][rows], core.mirror_policy(original[name][rows], 5)
        )
    assert (batch["policy"][~batch["legal_mask"]] == 0).all()
    for name in batch:
        np.testing.assert_array_equal(
            batch[name][~rows], original[name][~rows]
        )
    replay.mirror_rows(batch, rows)
    for name in batch:
        np.testing.assert_array_equal(batch[name], original[name])


def test_replay_window_clips_a_shard_and_recovers_committed_cursor(tmp_path):
    buffer = replay.ReplayBuffer(tmp_path, window=4, shard_size=3)
    samples = [example() for _ in range(11)]
    for index, sample in enumerate(samples):
        sample["features"][10].fill(index)
    buffer.append(samples[:8])
    buffer.prune()
    buffer.append(samples[8:])
    recovered = replay.ReplayBuffer(tmp_path, window=4, shard_size=3, cursor=8)
    assert recovered.cursor == 8
    assert len(list(tmp_path.glob("*.npz"))) == 2
    drawn = recovered.sample(128, np.random.default_rng(27))
    assert set(drawn["features"][:, 10, 0, 0]) == set(range(4, 8))


def test_replay_mixes_legacy_and_auxiliary_shards(tmp_path):
    legacy = example()
    np.savez(
        tmp_path / "000000000000-000000000001-s5.npz",
        **{name: np.stack([value]) for name, value in legacy.items()},
    )
    replay_buffer = replay.ReplayBuffer(tmp_path, 10, 2, cursor=1)
    samples = [example(2), example(4)]
    for sample in samples:
        sample["opponent_policy"] = sample["policy"].copy()
        sample["opponent_legal_mask"] = sample["legal_mask"].copy()
        sample["moves_left"] = 0.25
    samples[1]["root_value"] = np.array([0, 1, 0, 0, 0], dtype=np.float32)
    replay_buffer.append(samples)
    batch = replay_buffer.sample(128, np.random.default_rng(27))

    missing = batch["moves_left"] == -1
    assert missing.any()
    assert (batch["moves_left"][~missing] == 0.25).all()
    assert not batch["opponent_legal_mask"][missing].any()
    assert not batch["opponent_policy"][missing].any()
    valid = batch["opponent_legal_mask"].any(axis=1)
    two_player = batch["players"] == 2
    np.testing.assert_array_equal(valid[two_player], ~missing[two_player])
    assert valid[~two_player].any() and (~valid[~two_player]).any()
    assert not batch["root_value"][two_player].any()
    np.testing.assert_array_equal(
        batch["root_value"][~two_player].argmax(axis=1),
        batch["value_category"][~two_player],
    )
    for name, source in zip(
        replay.OPPONENT_FIELDS, ("policy", "legal_mask"), strict=True
    ):
        np.testing.assert_array_equal(batch[name][valid], batch[source][valid])
        assert not batch[name][~valid].any()


def test_mixed_replay_draws_one_size_weighted_by_its_active_samples(tmp_path):
    buffer = replay.ReplayBuffer(tmp_path, window=7, shard_size=3)
    sizes = [7, 5, 5, 5, 7, 5, 9, 5, 9]
    samples = [example(size=size) for size in sizes]
    for index, sample in enumerate(samples):
        sample["features"][10].fill(index)
    buffer.append(samples)
    buffer.prune()
    # The size-less filename is the format used by existing checkpoints.
    legacy = tmp_path / "000000000001-000000000004-s5.npz"
    legacy.rename(tmp_path / "000000000001-000000000004.npz")
    buffer.append([example(size=3)])

    recovered = replay.ReplayBuffer(
        tmp_path, window=7, shard_size=3, cursor=len(samples)
    )
    assert not list(tmp_path.glob("*-s3.npz"))
    rng = np.random.default_rng(11)
    counts = defaultdict(int)
    seen = defaultdict(set)
    for _ in range(350):
        batch = recovered.sample(16, rng)
        size = batch["features"].shape[-1]
        assert batch["features"].shape == (16, 16, size, size)
        assert batch["policy"].shape == (16, 3 * size * size + 1)
        assert (batch["policy"][~batch["legal_mask"]] == 0).all()
        counts[size] += 1
        seen[size].update(batch["features"][:, 10, 0, 0])
    assert seen == {5: {2, 3, 5, 7}, 7: {4}, 9: {6, 8}}
    np.testing.assert_allclose(
        [counts[size] / 350 for size in (5, 7, 9)],
        np.array([4, 1, 2]) / 7,
        atol=0.05,
    )


def train_cli(config, directory, *options):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "quoridor.nn.train",
            "--config",
            str(config),
            "--run",
            str(directory),
            "--device",
            "cpu",
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def train(config, directory, *options):
    result = train_cli(config, directory, *options)
    assert result.returncode == 0, result.stderr


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def assert_checkpoint_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_checkpoint_equal(actual[key], value)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    ("boards", "games_by_size", "heads"),
    [
        ("size = 5\nwalls = 0\nmax_plies = 4", {5: 5}, ""),
        (
            "sizes = [5, 7, 9]\nsize_weights = [1, 2, 5]\n"
            "walls = [0, 1, 2]\nmax_plies = [1, 2, 3]",
            {5: 1, 7: 1, 9: 3},
            "",
        ),
        (
            "size = 5\nwalls = 0\nmax_plies = 4",
            {5: 5},
            "aux_opponent_policy = true\naux_moves_left = true",
        ),
    ],
    ids=["single-size", "mixed-sizes", "auxiliary-heads"],
)
def test_tiny_cli_checkpoint_round_trip_and_exact_resume(
    tmp_path, boards, games_by_size, heads
):
    config = tmp_path / "tiny.toml"
    config.write_text(
        f"""seed = 38
generations = 3
cpu_threads = 1
[model]
blocks = 1
channels = 8
{heads}
[self_play]
{boards}
games = 5
pools = 2
batch_size = 8
full_visits = 3
[training]
batch_size = 8
replay_samples = 15
shard_size = 5
train_to_sample = 3.5
[inference]
compile = true
batch_buckets = [1, 4, 8]
""",
        encoding="ascii",
    )
    continuous, split = tmp_path / "continuous", tmp_path / "split"
    train(config, continuous)
    train(config, split, "--generations", "1")
    if len(games_by_size) == 1:
        path = split / "ckpt-0001.pt"
        legacy = checkpoint(path)
        del legacy["config"]["inference"]
        torch.save(legacy, path)
    metrics = split / "metrics.csv"
    initial_row = list(csv.DictReader(metrics.read_text().splitlines()))[0]
    with metrics.open("a") as log:
        log.write("2,uncommitted\n")
    train(config, split, "--resume")

    first = checkpoint(split / "ckpt-0001.pt")
    final = checkpoint(split / "ckpt-0003.pt")
    assert first["step"] > 0
    assert final["step"] > first["step"]
    assert_checkpoint_equal(final, checkpoint(continuous / "ckpt-0003.pt"))
    shards = sorted((split / "replay").glob("*.npz"))
    assert shards
    assert [path.name for path in shards] == sorted(
        path.name for path in (continuous / "replay").glob("*.npz")
    )
    for path in shards:
        with (
            np.load(path) as actual,
            np.load(continuous / "replay" / path.name) as expected,
        ):
            assert actual.files == expected.files
            for name in actual.files:
                np.testing.assert_array_equal(actual[name], expected[name])
    rows = list(csv.DictReader(metrics.read_text().splitlines()))
    assert rows[0] == initial_row
    assert [row["generation"] for row in rows] == ["1", "2", "3"]
    for row in rows:
        assert float(row["average_game_length"]) == int(row["samples"]) / 5
        assert float(row["draw_rate"]) in {count / 5 for count in range(6)}
        positions_per_second = 0.0
        plies = 0.0
        for size, games in games_by_size.items():
            suffix = f"{size}x{size}"
            assert int(row[f"games_{suffix}"]) == games
            length = float(row[f"average_game_length_{suffix}"])
            plies += games * length
            positions_per_second += float(
                row[f"positions_per_second_{suffix}"]
            )
        assert plies == int(row["samples"])
        assert positions_per_second == pytest.approx(
            float(row["positions_per_second"])
        )


def test_legacy_checkpoint_loads_for_evaluation_and_resume(tmp_path):
    config = importlib.import_module("quoridor.nn.config")
    train_module = importlib.import_module("quoridor.nn.train")
    evaluator = importlib.import_module("quoridor.nn.inference").Evaluator
    settings = config.RunConfig(
        seed=38,
        device="cpu",
        cpu_threads=1,
        model=config.ModelConfig(blocks=1, channels=8),
        self_play=config.SelfPlayConfig(
            size=5, walls=0, max_plies=3, games=2, full_visits=2
        ),
        training=config.TrainingConfig(batch_size=4),
    )
    trainer = train_module.Trainer(settings, tmp_path, None)
    trainer.generation_step()
    current = checkpoint(tmp_path / "ckpt-0001.pt")
    legacy_config = dict(current["config"])
    legacy_config["model"] = {"blocks": 1, "channels": 8}
    legacy_config["training"] = {
        key: current["config"]["training"][key]
        for key in (
            "batch_size",
            "replay_samples",
            "shard_size",
            "train_to_sample",
            "learning_rate",
            "weight_decay",
        )
    }
    legacy_config["self_play"] = {
        name: value
        for name, value in current["config"]["self_play"].items()
        if name
        not in ("root", "gumbel_actions", "solve_races", "opening_plies")
    }
    legacy = current | {"config": legacy_config}
    state = example()
    inputs = (state["features"][None], state["legal_mask"][None])
    old = evaluator.from_checkpoint(legacy, torch.device("cpu"))
    new = evaluator.from_checkpoint(current, torch.device("cpu"))
    for actual, expected in zip(old(*inputs), new(*inputs), strict=True):
        np.testing.assert_array_equal(actual, expected)

    restored = train_module.Trainer(settings, tmp_path, legacy)
    assert restored.generation == 1
    assert restored.step == current["step"] > 0
    assert_checkpoint_equal(restored.model.state_dict(), current["model"])
    assert_checkpoint_equal(
        restored.optimizer.state_dict(), current["optimizer"]
    )
    assert "optimizer_model" not in current
    changed = replace(
        settings, training=replace(settings.training, value_mix=0.25)
    )
    with pytest.raises(ValueError, match="run settings differ"):
        train_module.Trainer(changed, tmp_path, legacy)


def test_optimizer_step_clips_gradients_and_uses_early_ema_decay(tmp_path):
    config = importlib.import_module("quoridor.nn.config")
    train_module = importlib.import_module("quoridor.nn.train")
    settings = config.RunConfig(
        device="cpu",
        cpu_threads=1,
        model=config.ModelConfig(blocks=1, channels=8),
        training=config.TrainingConfig(gradient_clip=0.1, ema_decay=0.95),
    )
    trainer = train_module.Trainer(settings, tmp_path, None)
    parameter = trainer.model.policy.bias
    before = parameter.detach().clone()
    trainer._optimizer_step(10 * parameter.sum())

    assert parameter.grad.norm().item() == pytest.approx(0.1)
    assert not torch.equal(parameter, before)
    torch.testing.assert_close(
        trainer.average.policy.bias, before.lerp(parameter.detach(), 0.9)
    )


def test_all_training_options_resume_exactly_across_board_sizes(
    tmp_path, monkeypatch
):
    config = importlib.import_module("quoridor.nn.config")
    train_module = importlib.import_module("quoridor.nn.train")
    real_self_play = train_module.self_play
    sample_batch = replay.ReplayBuffer.sample
    training_sizes = set()

    def with_search_targets(settings, evaluator, rng):
        result = real_self_play(settings, evaluator, rng)
        for index, sample in enumerate(result.samples):
            # Supply the same probabilities even with an older native build.
            sample.pop("root_value", None)
            if index % 2 == 0:
                sample["root_value"] = np.array(
                    [0.6, 0.3, 0, 0, 0.1], dtype=np.float32
                )
        return result

    monkeypatch.setattr(train_module, "self_play", with_search_targets)

    def record_size(buffer, batch_size, rng):
        batch = sample_batch(buffer, batch_size, rng)
        training_sizes.add(batch["features"].shape[-1])
        return batch

    monkeypatch.setattr(replay.ReplayBuffer, "sample", record_size)
    path = tmp_path / "options.toml"
    path.write_text(
        """seed = 38
generations = 3
device = "cpu"
cpu_threads = 1
[model]
blocks = 2
channels = 8
global_pooling = 2
[self_play]
sizes = [5, 7, 9]
walls = [0, 0, 0]
max_plies = [3, 4, 5]
games = 3
pools = 1
full_visits = 3
batch_size = 8
[training]
batch_size = 8
replay_samples = 25
shard_size = 5
learning_rate_schedule = "cosine"
warmup_steps = 8
decay_steps = 14
final_learning_rate = 0.0002
ema_decay = 0.95
value_mix = 0.4
gradient_clip = 0.1
""",
        encoding="ascii",
    )
    settings = config.load_config(path)
    continuous, split = tmp_path / "continuous", tmp_path / "split"
    train_module.run(settings, continuous)
    assert training_sizes == {5, 7, 9}
    train_module.run(replace(settings, generations=1), split)
    train_module.run(settings, split, resume=True)

    first = checkpoint(split / "ckpt-0001.pt")
    final_path = split / "ckpt-0003.pt"
    final = checkpoint(final_path)
    assert 0 < first["step"] < settings.training.warmup_steps
    assert final["step"] >= settings.training.decay_steps
    assert final["optimizer"]["param_groups"][0]["lr"] == 0.0002
    assert_checkpoint_equal(final, checkpoint(continuous / final_path.name))

    pooling = "trunk.4.global_pool.weight"
    assert final["model"][pooling].count_nonzero()
    for name in (pooling, "trunk.1.running_mean", "trunk.1.running_var"):
        assert not torch.equal(
            final["model"][name], final["optimizer_model"][name]
        )
    assert torch.equal(
        final["model"]["trunk.1.num_batches_tracked"],
        final["optimizer_model"]["trunk.1.num_batches_tracked"],
    )
    with (split / "metrics.csv").open(newline="") as metrics:
        for row in csv.DictReader(metrics):
            assert float(row["value_loss"]) != float(row["value_result_loss"])
            assert all(int(row[f"games_{size}x{size}"]) for size in (5, 7, 9))
    command = [
        sys.executable,
        "-m",
        "quoridor.nn.engine",
        "--checkpoint",
        str(final_path),
        "--device",
        "cpu",
    ]
    with Engine(command, timeout=30) as engine:
        for size in (5, 7, 9):
            engine.newgame(size=size, players=2, walls=1)
            assert engine.go(nodes=3) in engine.legal()


def test_init_copies_only_model_weights_between_board_sizes(tmp_path):
    config = tmp_path / "source.toml"
    source_config = """generations = 1
cpu_threads = 1
[model]
blocks = 1
channels = 8
[self_play]
size = 5
max_plies = 2
games = 3
full_visits = 2
[training]
batch_size = 4
replay_samples = 32
learning_rate = 0.001
"""
    config.write_text(source_config, encoding="ascii")
    source_run = tmp_path / "source"
    train(config, source_run)
    source_path = source_run / "ckpt-0001.pt"
    source = checkpoint(source_path)
    assert source["optimizer"]["state"]

    target_config = (
        source_config.replace("size = 5", "sizes = [7, 9]")
        .replace("max_plies = 2", "max_plies = [2, 2]")
        .replace("learning_rate = 0.001", "learning_rate = 0.003")
    )
    config.write_text(target_config, encoding="ascii")
    target = tmp_path / "target"
    train(config, target, "--init", str(source_path))
    initial = checkpoint(target / "ckpt-0000.pt")
    assert_checkpoint_equal(initial["model"], source["model"])
    assert initial["optimizer"]["state"] == {}
    assert initial["optimizer"]["param_groups"][0]["lr"] == 0.003
    assert initial["generation"] == initial["step"] == 0
    assert initial["replay_cursor"] == initial["training_credit"] == 0
    first_shard = min((target / "replay").glob("*.npz"))
    assert first_shard.name.startswith("000000000000-")
    with (target / "metrics.csv").open(newline="") as metrics:
        (row,) = csv.DictReader(metrics)
    assert (row["games_7x7"], row["games_9x9"]) == ("2", "1")

    exclusive = train_cli(
        config, target, "--resume", "--init", str(source_path)
    )
    assert exclusive.returncode == 2
    assert "not allowed with argument --resume" in exclusive.stderr

    config.write_text(
        target_config.replace("channels = 8", "channels = 16"),
        encoding="ascii",
    )
    invalid_run = tmp_path / "invalid"
    mismatch = train_cli(config, invalid_run, "--init", str(source_path))
    assert mismatch.returncode == 2
    assert "--init model does not match" in mismatch.stderr
    assert "size mismatch" in mismatch.stderr
    assert not list(invalid_run.iterdir())


def test_init_allows_only_complete_new_pooling_layers():
    train_module = importlib.import_module("quoridor.nn.train")
    source = train_module.Network(blocks=2, channels=8).eval()
    target = train_module.Network(
        blocks=2, channels=8, global_pooling=1
    ).eval()
    weights = source.state_dict()
    train_module._initialize_model(target, weights)
    with torch.inference_mode():
        for size in (5, 7, 9):
            features = torch.randn(2, 16, size, size)
            assert_checkpoint_equal(
                dict(enumerate(target(features))),
                dict(enumerate(source(features))),
            )
    for name in ("policy.bias", "trunk.1.num_batches_tracked"):
        incomplete = dict(weights)
        del incomplete[name]
        with pytest.raises(ValueError, match=f"Missing key.*{name}"):
            train_module._initialize_model(target, incomplete)

    partial_pool = dict(target.state_dict())
    del partial_pool["trunk.3.global_pool.bias"]
    with pytest.raises(
        ValueError, match=r"Missing key.*trunk\.3\.global_pool\.bias"
    ):
        train_module._initialize_model(target, partial_pool)
    with pytest.raises(ValueError, match="Unexpected key"):
        train_module._initialize_model(source, target.state_dict())


def test_fast_only_games_still_report_length_and_draw_rate(tmp_path):
    config = tmp_path / "fast.toml"
    config.write_text(
        """generations = 1
cpu_threads = 1
[model]
blocks = 1
channels = 8
[self_play]
sizes = [3, 5]
size_weights = [100, 1]
max_plies = [1, 1]
games = 3
pools = 2
full_visits = 2
full_probability = 0.0
""",
        encoding="ascii",
    )
    directory = tmp_path / "fast"
    train(config, directory)
    with (directory / "metrics.csv").open(newline="") as metrics:
        (row,) = csv.DictReader(metrics)
    assert row["samples"] == "0"
    assert row["step"] == "0"
    assert float(row["average_game_length"]) == 1.0
    assert float(row["draw_rate"]) == 1.0
    assert row["games_3x3"] == "3"
    assert row["average_game_length_3x3"] == "1.0"
    assert row["games_5x5"] == "0"
    assert row["average_game_length_5x5"] == "0.0"
    assert row["positions_per_second_5x5"] == "0.0"
