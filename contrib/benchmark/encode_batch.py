"""Measure CPU batch encoding with preallocated outputs and seeded games.

Run from the repository root after `make build`:
`PYTHONPATH=. python contrib/benchmark/encode_batch.py`.
"""

from random import Random
from statistics import median
from time import perf_counter

import numpy as np

from quoridor import _core


def game_positions(size: int, players: int, walls: int):
    rng = Random(25)
    state = _core.GameState(size, players, walls)
    positions = []
    while len(positions) < 64:
        positions.append(state.copy())
        actions = state.legal_actions()
        if not actions:
            state = _core.GameState(size, players, walls)
            continue
        pawns = [action for action in actions if len(action) == 2]
        state.apply(
            rng.choice(pawns if pawns and rng.random() < 0.5 else actions)
        )
    return positions


def throughput(size: int, players: int, walls: int, batch: int) -> float:
    positions = game_positions(size, players, walls)
    states = positions * (batch // len(positions))
    features = np.empty((batch, 16, size, size), dtype=np.float32)
    mask = np.empty((batch, 3 * size**2 + 1), dtype=np.bool_)
    iterations = 65_536 // batch
    for _ in range(3):
        _core.encode_batch(states, features, mask)
    samples = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(iterations):
            _core.encode_batch(states, features, mask)
        samples.append(perf_counter() - start)
    return iterations * batch / median(samples)


if __name__ == "__main__":
    for size, players, walls in ((9, 2, 10), (5, 4, 5)):
        for batch in (256, 4096):
            rate = throughput(size, players, walls, batch)
            print(f"{size}x{size} {players}p B={batch}: {rate:,.0f} states/s")
