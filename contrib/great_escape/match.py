"""Run reproducible local matches and report scores and turn times."""

import argparse
import random
import shlex
from dataclasses import dataclass, field

from contrib.great_escape.referee import play_match


@dataclass
class Score:
    wins: int = 0
    draws: int = 0
    points: float = 0.0
    worst_ms: float = 0.0
    forfeits: dict[str, int] = field(default_factory=dict)


def main() -> None:
    """Run a series with rotating seats and fresh bot processes each game."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bots", nargs="+", help="two or three quoted commands")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=63)
    parser.add_argument("--timeout-ms", type=float, default=100)
    parser.add_argument("--three-walls", type=int, default=6)
    args = parser.parse_args()
    commands = [shlex.split(bot) for bot in args.bots]
    players = len(commands)
    if players not in (2, 3) or not all(commands) or args.games <= 0:
        parser.error("provide two or three commands and a positive game count")
    rng = random.Random(args.seed)
    scores = [Score() for _ in commands]
    for game in range(args.games):
        seats = [(seat + game) % players for seat in range(players)]
        result = play_match(
            [commands[entrant] for entrant in seats],
            rng=rng,
            timeout_ms=args.timeout_ms,
            three_walls=args.three_walls,
        )
        leaders = result.places.count(1)
        for seat, entrant in enumerate(seats):
            score = scores[entrant]
            if result.places[seat] == 1:
                score.points += 1 / leaders
                score.wins += leaders == 1
                score.draws += leaders > 1
            score.worst_ms = max(score.worst_ms, result.worst_ms[seat])
        for forfeit in result.forfeits:
            entrant = seats[forfeit.player]
            failures = scores[entrant].forfeits
            failures[forfeit.kind] = failures.get(forfeit.kind, 0) + 1
            print(
                f"Game {game + 1}, bot {entrant + 1}, seat {forfeit.player}: "
                f"{forfeit.kind} ({forfeit.reason})",
                flush=True,
            )
    print(
        f"{args.games} games, seed {args.seed}, {args.timeout_ms:g} ms limit"
    )
    for entrant, score in enumerate(scores, 1):
        print(
            f"Bot {entrant}: {score.wins} wins, "
            f"{score.draws} first-place ties, "
            f"{score.points / args.games:.1%} score, "
            f"worst turn {score.worst_ms:.3f} ms, "
            f"{score.forfeits.get('illegal', 0)} illegal, "
            f"{score.forfeits.get('timeout', 0)} timeouts"
        )


if __name__ == "__main__":
    main()
