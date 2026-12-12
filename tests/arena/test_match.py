"""Verify real matches, replayable records, and engine failure handling."""

import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from quoridor.arena.config import ArenaConfig, EngineConfig, load_config
from quoridor.arena.elo import count_outcomes
from quoridor.arena.match import run_matches, schedule
from quoridor.arena.records import count_end_reasons, write_records
from quoridor.reference.rules import Config, apply_action, new_game

_STUB = Path(__file__).parents[1] / "qtp" / "engine_stub.py"
_BASELINES = (
    Path(__file__).parents[2] / "quoridor/arena/configs/baselines.toml"
)


def _engine(name, player):
    return EngineConfig(
        name,
        (sys.executable, "-m", "quoridor.reference.engine"),
        {"player": player},
        {"movetime": 5},
        2,
    )


def _tournament(players=2):
    engines = tuple(
        _engine(f"engine{seat}", "greedy" if seat % 2 == 0 else "random")
        for seat in range(players)
    )
    return ArenaConfig(
        Config(5, players, 2, 50), engines, players, 13, 4, engines[0].name
    )


def _replay(record):
    state = new_game(Config(**record["config"]))
    assert len(record["move_times_ms"]) == len(record["record"])
    assert all(elapsed >= 0 for elapsed in record["move_times_ms"])
    assert record["record"][: len(record["opening"])] == record["opening"]
    assert all(len(action) == 2 for action in record["opening"])
    for action in record["record"]:
        state = apply_action(state, action)
    if record["result"] in ("win", "draw"):
        assert state.is_terminal
        assert state.winner == record["winner"]
    else:
        assert not state.is_terminal


def _without_times(game):
    fields = asdict(game)
    del fields["move_times_ms"]
    return fields


def _run_cli(config, output, *, jobs=2):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "quoridor.arena",
            "--config",
            str(config),
            "--games",
            "4",
            "--seed",
            "3",
            "--jobs",
            str(jobs),
            "--out",
            str(output),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )


def _config_with_engine(tmp_path, name, command):
    config = tmp_path / "arena.toml"
    config.write_text(
        _BASELINES.read_text()
        + f"\n[[engines]]\nname = {json.dumps(name)}\n"
        + f"command = {json.dumps(command)}\n",
        encoding="ascii",
    )
    return config


def test_python_placeholder_expands_in_any_command_argument(tmp_path):
    path = _config_with_engine(
        tmp_path, "wrapper", ["wrapper", "{python}", "--python={python}"]
    )
    config = load_config(path)
    assert config.engines[0].command[0] == sys.executable
    assert config.engines[-1].command == (
        "wrapper",
        sys.executable,
        f"--python={sys.executable}",
    )


def test_seed_and_parallelism_preserve_games(tmp_path):
    config = _tournament()
    first = list(run_matches(config))
    second = list(run_matches(config, jobs=2))
    assert list(map(_without_times, first)) == list(
        map(_without_times, second)
    )
    assert len(first[0].opening) == config.opening_plies
    assert first[0].opening == first[1].opening
    assert first[0].engines == first[1].engines[::-1]
    assert len(set(first[0].engine_seeds + first[1].engine_seeds)) == 4
    path = tmp_path / "matches.jsonl"
    write_records(path, first)
    for line in path.read_text().splitlines():
        _replay(json.loads(line))


def test_four_player_rotations_and_pairwise_outcomes():
    config = _tournament(players=4)
    scheduled = list(schedule(config))
    assert all(game.opening == scheduled[0].opening for game in scheduled)
    assert all(
        len({game.engines[seat].name for game in scheduled}) == 4
        for seat in range(4)
    )
    games = list(run_matches(config))
    for game in games:
        _replay(json.loads(json.dumps(asdict(game))))
    pairs = count_outcomes([engine.name for engine in config.engines], games)
    assert sum(pair.total for pair in pairs) == sum(
        3 if game.result == "win" else 6 for game in games
    )


@pytest.mark.parametrize(
    ("mode", "message", "category"),
    [
        ("crash", "Engine exited", "crash"),
        ("hang", "Timed out", "timeout"),
        ("illegal", "illegal move: z9", "illegal_move"),
    ],
)
def test_engines_that_fail_during_play_forfeit(mode, message, category):
    config = replace(_tournament(), games=1, opening_plies=0)
    failed = EngineConfig(
        "failed", (sys.executable, str(_STUB), mode), {}, {}, 0.75
    )
    config = replace(config, engines=(config.engines[0], failed))
    (game,) = run_matches(config)
    assert (game.winner, game.loser, game.result) == (0, 1, "forfeit")
    assert message in game.reason
    assert len(game.record) == 1
    assert count_end_reasons([game])[category] == 1


def test_four_player_forfeit_only_counts_against_loser():
    config = replace(_tournament(players=4), games=1, opening_plies=0)
    failed = EngineConfig(
        "failed", (sys.executable, str(_STUB), "illegal"), {}, {}, 2
    )
    config = replace(config, engines=(failed, *config.engines[1:]))
    (game,) = run_matches(config)
    assert (game.winner, game.loser, game.result) == (None, 0, "forfeit")
    pairs = count_outcomes(list(game.engines), [game])
    assert sum(pair.total for pair in pairs) == 3
    assert all(
        "failed" in (pair.first, pair.second) for pair in pairs if pair.total
    )


@pytest.mark.parametrize("config", [_BASELINES, "baselines"])
def test_cli_produces_records_and_json_table(tmp_path, monkeypatch, config):
    monkeypatch.setenv("PATH", "")
    result = _run_cli(config, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "0 (anchor)" in result.stdout
    assert "Wins  Draws  Losses" in result.stdout
    report = json.loads((tmp_path / "ratings.json").read_text())
    assert report["games"] == 4 and report["seed"] == 3
    assert report["ratings"][0]["name"] == "greedy"
    records = [
        json.loads(line)
        for line in (tmp_path / "games.jsonl").read_text().splitlines()
    ]
    assert len(records) == 4
    reasons = report["end_reasons"]
    assert reasons.keys() == {
        "goal",
        "max_plies",
        "crash",
        "timeout",
        "illegal_move",
        "qtp_error",
    }
    assert Counter(reasons) == Counter(record["reason"] for record in records)
    assert result.stdout.index("Game end reasons") > result.stdout.index(
        "Wins  Draws  Losses"
    )
    for reason, count in reasons.items():
        assert f"{reason:<14} {count:>4}" in result.stdout
    for record in records:
        assert record["result"] in ("win", "draw")
        _replay(record)


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize(
    ("command", "message"),
    [
        (["./missing-arena-engine"], "Could not start engine"),
        (["{python}", "-c", "input(); print('ok')"], "Invalid QTP handshake"),
    ],
)
def test_cli_aborts_on_engine_setup_failure(tmp_path, jobs, command, message):
    config = _config_with_engine(tmp_path, "broken", command)
    output = tmp_path / "output"
    result = _run_cli(config, output, jobs=jobs)
    assert result.returncode != 0
    assert "Game 3 setup failed for 'broken'" in result.stderr
    assert message in result.stderr
    assert not result.stdout
    assert not output.exists()


def test_cli_reports_forfeits_in_both_summaries(tmp_path):
    config = _config_with_engine(
        tmp_path, "illegal", ["{python}", str(_STUB), "illegal"]
    )
    result = _run_cli(config, tmp_path)
    assert result.returncode == 0, result.stderr
    assert "illegal_move      2" in result.stdout
    report = json.loads((tmp_path / "ratings.json").read_text())
    assert report["end_reasons"]["illegal_move"] == 2
    assert sum(report["end_reasons"].values()) == 4
