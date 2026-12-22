"""Convert search scores to win probabilities for the browser."""

from math import exp

from quoridor.qtp import Info

DEFAULT_ANALYSIS_TIME_MS = 500
DEFAULT_ANALYSIS_THREADS = 2
ANALYSIS_HASH_MB = 64

# (Intercept, slope per step), fitted by contrib/calibration/win_probability.py
# on 2026-12-13. See docs/UI.md for the run settings and calibration metrics.
COEFFICIENTS = {
    2: (-0.099848083, 0.395390124),
    4: (-0.392042739, 0.221540741),
}


def win_probability(
    players: int, score_type: str | None, score: int | None
) -> float | None:
    """Estimate the chance that the seat to move wins."""
    if score_type == "win":
        return 1.0
    if score_type == "loss":
        return 0.0
    if score_type != "cp" or score is None:
        return None
    intercept, slope = COEFFICIENTS[players]
    log_odds = intercept + slope * score / 100
    tail = exp(-abs(log_odds))
    return 1 / (1 + tail) if log_odds >= 0 else tail / (1 + tail)


def seat_probabilities(
    players: int, seat: int, info: Info, *, network: bool = False
) -> list[float] | None:
    """Allocate the remaining probability equally among the other seats."""
    chance = win_probability(players, info.score_type, info.score)
    if network and info.score_type == "cp" and info.score is not None:
        chance = (
            (1 + info.score / 100) / 2
            if players == 2
            else 0.25 + info.score / 100
        )
        chance = max(0.0, min(1.0, chance))
    if chance is None:
        return None
    probabilities = [(1 - chance) / (players - 1)] * players
    probabilities[seat] = chance
    return probabilities
