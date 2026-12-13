import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from contrib.great_escape.referee import ROUND_LIMIT, play_match


@pytest.fixture(scope="module")
def compiled_bot(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is unavailable")
    source = (
        Path(__file__).resolve().parents[2] / "contrib/great_escape/bot.cpp"
    )
    binary = tmp_path_factory.mktemp("great_escape") / "bot"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=30,
    )
    return [str(binary)]


@pytest.mark.parametrize("players", [2, 3])
def test_compiled_bot_completes_a_legal_match(compiled_bot, players):
    baseline = [sys.executable, "-m", "contrib.great_escape.baseline"]
    result = play_match(
        [compiled_bot] + [baseline] * (players - 1),
        rng=random.Random(63),
        timeout_ms=250,
    )
    assert not result.forfeits
    assert sorted(result.places) == list(range(1, players + 1))
    assert result.rounds < 100


def test_three_player_self_play_finishes(compiled_bot):
    # This starting position previously led to a two-round cycle.
    result = play_match(
        [compiled_bot] * 3, rng=random.Random(342), timeout_ms=250
    )
    assert not result.forfeits
    assert result.rounds < ROUND_LIMIT
    assert sorted(result.places) == [1, 2, 3]
