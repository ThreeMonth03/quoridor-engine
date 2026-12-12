"""Check replay augmentation, persistence, and exact CPU continuation."""

import csv
import importlib
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
core = pytest.importorskip("quoridor._core", reason="run make build first")
replay = importlib.import_module("quoridor.nn.replay")


def example(players=2, category=1):
    state = core.GameState(5, players, 1)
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
    batch = {name: array.copy() for name, array in original.items()}
    rows = np.array([True, True, False])
    replay.mirror_rows(batch, rows)
    np.testing.assert_array_equal(batch["value_category"], [1, 3, 1])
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


def train(config, directory, *options):
    result = subprocess.run(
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
    assert result.returncode == 0, result.stderr


def assert_checkpoint_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_checkpoint_equal(actual[key], value)
    else:
        assert actual == expected


def test_tiny_cli_checkpoint_round_trip_and_exact_resume(tmp_path):
    config = tmp_path / "tiny.toml"
    config.write_text(
        """seed = 38
generations = 3
cpu_threads = 1
[model]
blocks = 1
channels = 8
[self_play]
size = 3
walls = 0
max_plies = 4
games = 5
pools = 2
batch_size = 8
full_visits = 3
[training]
batch_size = 8
replay_samples = 15
shard_size = 5
train_to_sample = 3.5
""",
        encoding="ascii",
    )
    continuous, split = tmp_path / "continuous", tmp_path / "split"
    train(config, continuous)
    train(config, split, "--generations", "1")
    metrics = split / "metrics.csv"
    initial_row = list(csv.DictReader(metrics.read_text().splitlines()))[0]
    with metrics.open("a") as log:
        log.write("2,uncommitted\n")
    train(config, split, "--resume")

    def checkpoint(path):
        return torch.load(path, map_location="cpu", weights_only=True)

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
            for name in replay.FIELDS:
                np.testing.assert_array_equal(actual[name], expected[name])
    rows = list(csv.DictReader(metrics.read_text().splitlines()))
    assert rows[0] == initial_row
    assert [row["generation"] for row in rows] == ["1", "2", "3"]
    for row in rows:
        assert float(row["average_game_length"]) == int(row["samples"]) / 5
        assert float(row["draw_rate"]) in {count / 5 for count in range(6)}


def test_fast_only_games_still_report_length_and_draw_rate(tmp_path):
    config = tmp_path / "fast.toml"
    config.write_text(
        """generations = 1
cpu_threads = 1
[model]
blocks = 1
channels = 8
[self_play]
size = 3
max_plies = 1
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
