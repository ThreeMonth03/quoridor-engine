"""Run a Quoridor arena tournament from a TOML file."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from quoridor.arena.config import load_config
from quoridor.arena.elo import PairCounts, Rating, count_outcomes, fit_elo
from quoridor.arena.match import ArenaSetupError, run_matches
from quoridor.arena.records import count_end_reasons, write_records


def _config_path(value: str) -> Path:
    path = Path(value)
    if value == path.name and not path.suffix and not path.exists():
        return Path(__file__).with_name("configs") / f"{value}.toml"
    return path


def _rating_text(rating: Rating) -> str:
    if rating.status == "anchor":
        return "0 (anchor)"
    if rating.elo is None:
        return rating.status
    return f"{rating.elo:+.0f} +/- {rating.confidence:.0f}"


def _print_table(
    ratings: list[Rating], counts: list[PairCounts], played: Counter[str]
) -> None:
    width = max(6, *(len(rating.name) for rating in ratings))
    print(f"{'Engine':<{width}}  {'Elo (95% CI)':>14}  Games")
    for rating in sorted(
        ratings, key=lambda row: (row.elo is None, -(row.elo or 0))
    ):
        count = played[rating.name]
        print(f"{rating.name:<{width}}  {_rating_text(rating):>14}  {count}")
    print("\nPair                     Wins  Draws  Losses (first engine)")
    for pair in counts:
        label = f"{pair.first} vs {pair.second}"
        print(f"{label:<24} {pair.wins:>4}  {pair.draws:>5}  {pair.losses:>6}")


def main() -> None:
    """Run games, print ratings, and write JSONL and optional JSON output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="TOML path or name")
    parser.add_argument("--games", type=int, help="Override the game count")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent games")
    parser.add_argument("--seed", type=int, help="Override the schedule seed")
    parser.add_argument("--out", type=Path, default=Path("runs/arena"))
    parser.add_argument(
        "--json", action="store_true", help="Write ratings.json"
    )
    args = parser.parse_args()
    try:
        config = load_config(
            _config_path(args.config), games=args.games, seed=args.seed
        )
        records = list(run_matches(config, jobs=args.jobs))
        args.out.mkdir(parents=True, exist_ok=True)
        write_records(args.out / "games.jsonl", records)
        names = [engine.name for engine in config.engines]
        counts = count_outcomes(names, records)
        ratings = fit_elo(names, counts, anchor=config.anchor)
        played = Counter(name for game in records for name in game.engines)
        reasons = count_end_reasons(records)
        if args.json:
            report = {
                "seed": config.seed,
                "games": len(records),
                "ratings": [
                    asdict(row) | {"games": played[row.name]}
                    for row in ratings
                ],
                "pairs": [asdict(pair) for pair in counts],
                "end_reasons": reasons,
            }
            path = args.out / "ratings.json"
            path.write_text(
                json.dumps(report, indent=4, allow_nan=False) + "\n",
                encoding="ascii",
                newline="\n",
            )
    except (ArenaSetupError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    _print_table(ratings, counts, played)
    print("\nGame end reasons")
    for reason, count in reasons.items():
        print(f"{reason:<14} {count:>4}")


if __name__ == "__main__":
    main()
