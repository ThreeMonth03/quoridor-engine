"""Fit the UI's score-to-win mapping from randomized 9x9 self-play.

From the repository root, run with PYTHONPATH=. after building the engine.
Games are independent. The split and openings are seeded, while wall-clock
search limits can yield different depths and moves under different loads.
Use --save to keep the played games and --load to refit them without play.
"""

import argparse
import json
import random
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from quoridor.qtp import Engine, Info
from quoridor.ui.probability import (
    ANALYSIS_HASH_MB,
    DEFAULT_ANALYSIS_THREADS,
    DEFAULT_ANALYSIS_TIME_MS,
)

_MAX_PLIES = 160
_EPSILON = 1e-6


@dataclass
class Game:
    """Keep the search samples from one game together for the split."""

    winner: int | None
    # Seat to move, QTP score type and score for each searched position.
    samples: list[tuple[int, str, int]]
    missing: int


def play(
    seed: int, *, engine: str, players: int, movetime: int, threads: int
) -> Game:
    """Start from a seeded opening and search once per remaining position."""
    rng = random.Random(seed)
    record: list[str] = []
    samples: list[tuple[int, str, int]] = []
    missing = 0
    info: Info | None = None

    def receive(update: Info) -> None:
        nonlocal info
        if update.score is not None:
            info = update

    with ExitStack() as processes:
        engines = [
            processes.enter_context(Engine([engine])) for _ in range(players)
        ]
        for search in engines:
            search.set_option("player", "search")
            search.set_option("threads", threads)
            search.set_option("hash", ANALYSIS_HASH_MB)
            search.newgame(size=9, players=players, max_plies=_MAX_PLIES)
        opening = engines[0]
        for _ in range(rng.randint(2, 8)):
            action = rng.choice(opening.legal())
            opening.play(action)
            record.append(action)
        state = opening.state()
        while (seat := state["to_move"]) is not None:
            search = engines[seat]
            search.position(record)
            info = None
            action = search.go(
                movetime=movetime, timeout=5 + movetime / 1000, on_info=receive
            )
            if info is None:
                missing += 1
            else:
                samples.append((seat, info.score_type, info.score))
            search.play(action)
            record.append(action)
            state = search.state()
    return Game(state["winner"], samples, missing)


def samples(
    games: Sequence[Game],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return scores in steps, mate overrides, and decisive game outcomes."""
    scores, mates, outcomes = [], [], []
    for game in games:
        if game.winner is None:
            continue
        for seat, score_type, score in game.samples:
            scores.append(score / 100)
            mates.append({"win": 1.0, "loss": 0.0}.get(score_type, np.nan))
            outcomes.append(seat == game.winner)
    return np.array(scores), np.array(mates), np.array(outcomes, dtype=float)


def sigmoid(log_odds: np.ndarray) -> np.ndarray:
    """Compute probabilities without exponentiating large positive values."""
    return np.exp(-np.logaddexp(0, -log_odds))


def fit(steps: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Minimize binary logistic loss with damped Newton updates."""
    features = np.column_stack((np.ones_like(steps), steps))
    coefficients = np.zeros(2)

    def loss(candidate: np.ndarray) -> float:
        logits = features @ candidate
        return np.logaddexp(0, (1 - 2 * outcomes) * logits).sum()

    for _ in range(100):
        probability = sigmoid(features @ coefficients)
        weight = probability * (1 - probability)
        gradient = features.T @ (probability - outcomes)
        hessian = features.T @ (features * weight[:, None])
        update = np.linalg.solve(hessian, gradient)
        if np.linalg.norm(update) < 1e-8:
            return coefficients
        previous = loss(coefficients)
        while loss(coefficients - update) > previous:
            update *= 0.5
        coefficients -= update
    raise ValueError("Logistic fit did not converge")


def log_loss(probability: np.ndarray, outcome: np.ndarray) -> float:
    """Compute mean binary log loss, clipping exact mate probabilities."""
    chance = np.clip(probability, _EPSILON, 1 - _EPSILON)
    return -np.mean(
        outcome * np.log(chance) + (1 - outcome) * np.log1p(-chance)
    )


def report(players: int, games: list[Game]) -> None:
    """Fit on four fifths of games and print held-out calibration metrics."""
    train = [game for index, game in enumerate(games) if index % 5 != 0]
    test = games[::5]
    steps, mates, outcomes = samples(train)
    cp = np.isnan(mates)
    intercept, slope = fit(steps[cp], outcomes[cp])
    print(
        f"{players} players | {len(games)} games | "
        f"{sum(game.winner is None for game in games)} draws | "
        f"{sum(game.missing for game in games)} unscored positions"
    )
    print(
        f"Fit: {len(train)} games, {cp.sum()} cp positions | "
        f"intercept={intercept:.9f}, slope={slope:.9f}"
    )
    steps, mates, outcomes = samples(test)
    probability = np.where(
        np.isnan(mates), sigmoid(intercept + slope * steps), mates
    )
    baseline = np.full_like(probability, 1 / players)
    print(
        f"Test: {len(test)} games, {len(outcomes)} scored positions | "
        f"log loss {log_loss(probability, outcomes):.6f} | "
        f"constant {1 / players:.0%} loss {log_loss(baseline, outcomes):.6f}"
    )
    print("Model bucket | Positions | Predicted | Observed")
    error = 0.0
    buckets = np.minimum((10 * probability).astype(int), 9)
    for bucket in range(10):
        selected = buckets == bucket
        count = selected.sum()
        if count:
            predicted = probability[selected].mean()
            observed = outcomes[selected].mean()
            error += count * abs(predicted - observed)
            print(
                f"{bucket * 10:2d}-{(bucket + 1) * 10:3d}% | {count} | "
                f"{predicted:.2%} | {observed:.2%}"
            )
        else:
            print(f"{bucket * 10:2d}-{(bucket + 1) * 10:3d}% | 0 | - | -")
    print(
        f"Constant | {len(outcomes)} | {1 / players:.2%} | "
        f"{outcomes.mean():.2%}"
    )
    print(
        f"Expected calibration error {error / len(outcomes):.2%} | "
        f"constant {abs(1 / players - outcomes.mean()):.2%}",
        flush=True,
    )


def positive(value: str) -> int:
    """Read a positive integer argument."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main() -> None:
    """Run both cohorts and report calibration against a constant prior."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine", default="build/release/bin/quoridor_engine"
    )
    parser.add_argument("--games-two", type=positive, default=400)
    parser.add_argument("--games-four", type=positive, default=200)
    parser.add_argument("--jobs", type=positive, default=1)
    parser.add_argument(
        "--movetime", type=positive, default=DEFAULT_ANALYSIS_TIME_MS
    )
    parser.add_argument(
        "--threads", type=positive, default=DEFAULT_ANALYSIS_THREADS
    )
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("--save", type=Path, help="write the games as JSON")
    parser.add_argument(
        "--load", type=Path, help="refit games saved by --save without play"
    )
    args = parser.parse_args()

    if args.load is not None:
        saved = json.loads(args.load.read_text())
        for players in ("2", "4"):
            report(
                int(players),
                [
                    Game(
                        game["winner"],
                        list(map(tuple, game["samples"])),
                        game["missing"],
                    )
                    for game in saved["games"][players]
                ],
            )
        return

    played: dict[str, list[dict]] = {}

    rng = random.Random(args.seed)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for players, count in ((2, args.games_two), (4, args.games_four)):
            run = partial(
                play,
                engine=args.engine,
                players=players,
                movetime=args.movetime,
                threads=args.threads,
            )
            seeds = [rng.getrandbits(64) for _ in range(count)]
            results = []
            for game in pool.map(run, seeds):
                results.append(game)
                if len(results) % 50 == 0:
                    print(
                        f"{players} seats: {len(results)}/{count}",
                        file=sys.stderr,
                    )
            report(players, results)
            played[str(players)] = [asdict(game) for game in results]
    if args.save is not None:
        settings = {
            "movetime": args.movetime,
            "threads": args.threads,
            "seed": args.seed,
        }
        args.save.write_text(
            json.dumps({"settings": settings, "games": played})
        )


if __name__ == "__main__":
    main()
