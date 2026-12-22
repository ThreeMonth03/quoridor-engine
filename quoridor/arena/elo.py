"""Fit anchored Bradley-Terry ratings to arena results."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

from quoridor.arena.records import GameRecord

_ELO_SCALE = 400 / math.log(10)
_Z_95 = 1.959963984540054


@dataclass(slots=True)
class PairCounts:
    """Count outcomes from the first engine's perspective."""

    first: str
    second: str
    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def total(self) -> int:
        return self.wins + self.draws + self.losses

    def add(self, winner: str | None) -> None:
        if winner is None:
            self.draws += 1
        elif winner == self.first:
            self.wins += 1
        else:
            self.losses += 1


@dataclass(frozen=True, slots=True)
class Rating:
    """Report Elo and the half-width of its 95% confidence interval."""

    name: str
    elo: float | None
    confidence: float | None
    status: str


def _count_decisive_pairs(
    pairs: dict[tuple[str, str], PairCounts],
    engines: tuple[str, ...],
    seat: int,
    *,
    won: bool,
) -> None:
    engine = engines[seat]
    for opponent in engines:
        if opponent != engine:
            first, second = sorted((engine, opponent))
            pairs[first, second].add(engine if won else opponent)


def count_outcomes(
    names: Sequence[str], games: Iterable[GameRecord]
) -> list[PairCounts]:
    """Count pairwise draws and wins, including wins over a forfeiting seat."""
    pairs = {
        pair: PairCounts(*pair) for pair in combinations(sorted(names), 2)
    }
    for game in games:
        if game.loser is not None:
            _count_decisive_pairs(pairs, game.engines, game.loser, won=False)
        elif game.winner is not None:
            _count_decisive_pairs(pairs, game.engines, game.winner, won=True)
        else:
            for pair in combinations(sorted(game.engines), 2):
                pairs[pair].add(None)
    return list(pairs.values())


def _reachable(graph: dict[str, set[str]], root: str) -> set[str]:
    visited = {root}
    pending = [root]
    while pending:
        neighbors = graph[pending.pop()] - visited
        pending.extend(neighbors)
        visited.update(neighbors)
    return visited


def _rating_groups(
    names: Sequence[str], counts: Sequence[PairCounts], anchor: str
) -> tuple[set[str], set[str]]:
    forward = {name: set() for name in names}
    reverse = {name: set() for name in names}
    for pair in counts:
        if pair.wins or pair.draws:
            forward[pair.first].add(pair.second)
            reverse[pair.second].add(pair.first)
        if pair.losses or pair.draws:
            forward[pair.second].add(pair.first)
            reverse[pair.first].add(pair.second)
    above = _reachable(reverse, anchor)
    below = _reachable(forward, anchor)
    return above & below, above ^ below


def _cholesky(matrix: list[list[float]]) -> list[list[float]]:
    factor = [[0.0] * len(matrix) for _ in matrix]
    for row, values in enumerate(matrix):
        for col in range(row + 1):
            residual = values[col] - math.fsum(
                factor[row][inner] * factor[col][inner] for inner in range(col)
            )
            factor[row][col] = (
                math.sqrt(residual)
                if row == col
                else residual / factor[col][col]
            )
    return factor


def _solve(factor: list[list[float]], rhs: list[float]) -> list[float]:
    size = len(rhs)
    step = [0.0] * size
    for row in range(size):
        accumulated = math.fsum(
            factor[row][col] * step[col] for col in range(row)
        )
        step[row] = (rhs[row] - accumulated) / factor[row][row]
    for row in reversed(range(size)):
        accumulated = math.fsum(
            factor[col][row] * step[col] for col in range(row + 1, size)
        )
        step[row] = (step[row] - accumulated) / factor[row][row]
    return step


@dataclass(frozen=True, slots=True)
class _Observation:
    first: int
    second: int
    score: float
    total: int


def _loss(values: list[float], data: list[_Observation]) -> float:
    loss = 0.0
    for item in data:
        difference = values[item.first] - values[item.second]
        loss += item.total * math.log1p(math.exp(-abs(difference)))
        loss += (item.total - item.score) * max(difference, 0)
        loss += item.score * max(-difference, 0)
    return loss


def _derivatives(
    values: list[float], data: list[_Observation]
) -> tuple[list[float], list[list[float]]]:
    size = len(values)
    gradient = [0.0] * size
    information = [[0.0] * size for _ in range(size)]
    for item in data:
        first, second = item.first, item.second
        difference = values[first] - values[second]
        odds = math.exp(-abs(difference))
        tail = odds / (1 + odds)
        residual = (
            item.score - item.total + item.total * tail
            if difference >= 0
            else item.score - item.total * tail
        )
        weight = item.total * tail * (1 - tail)
        gradient[first] += residual
        gradient[second] -= residual
        information[first][first] += weight
        information[second][second] += weight
        information[first][second] -= weight
        information[second][first] -= weight
    # The first coefficient belongs to the fixed anchor.
    return gradient[1:], [row[1:] for row in information[1:]]


def _maximize(
    names: list[str], counts: Sequence[PairCounts]
) -> tuple[list[float], list[list[float]]]:
    indices = {name: index for index, name in enumerate(names)}
    data = [
        _Observation(
            indices[pair.first],
            indices[pair.second],
            pair.wins + pair.draws / 2,
            pair.total,
        )
        for pair in counts
        if pair.total and pair.first in indices and pair.second in indices
    ]
    values = [0.0] * len(names)
    for _ in range(100):
        gradient, information = _derivatives(values, data)
        factor = _cholesky(information)
        step = [0.0, *_solve(factor, gradient)]
        if max(map(abs, step)) < 1e-8:
            return values, factor
        before = _loss(values, data)
        for exponent in range(30):
            candidate = [
                value + delta * 2**-exponent
                for value, delta in zip(values, step, strict=True)
            ]
            if _loss(candidate, data) <= before:
                values = candidate
                break
        else:
            raise ValueError("Elo likelihood line search did not converge")
    raise ValueError("Elo fit did not converge")


def fit_elo(
    names: Sequence[str], counts: Sequence[PairCounts], *, anchor: str
) -> list[Rating]:
    """Fit Elo from wins and half-point draws relative to a fixed anchor.

    A finite estimate requires a path of positive scores in both directions
    between an engine and the anchor. One-way results give unbounded ratings.
    """
    if anchor not in names:
        raise ValueError("The rating anchor must name a competitor")
    finite, unbounded = _rating_groups(names, counts, anchor)
    fitted = [
        anchor,
        *(name for name in names if name in finite and name != anchor),
    ]
    values, factor = _maximize(fitted, counts)
    ratings = {anchor: Rating(anchor, 0.0, 0.0, "anchor")}
    for index, name in enumerate(fitted[1:]):
        unit = [0.0] * len(factor)
        unit[index] = 1.0
        variance = _solve(factor, unit)[index]
        ratings[name] = Rating(
            name,
            values[index + 1] * _ELO_SCALE,
            _Z_95 * math.sqrt(variance) * _ELO_SCALE,
            "estimated",
        )
    for name in names:
        if name not in ratings:
            status = "unbounded" if name in unbounded else "unrated"
            ratings[name] = Rating(name, None, None, status)
    return [ratings[name] for name in names]
