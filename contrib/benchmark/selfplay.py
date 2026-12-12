"""Measure dummy-evaluator self-play throughput with one native pool.

Run from the repository root after `make build`:
`PYTHONPATH=. python contrib/benchmark/selfplay.py`.
"""

import argparse
from time import perf_counter

import numpy as np

from quoridor import _core


def measure(size: int, walls: int, width: int, games: int, plies: int) -> None:
    visits = 200
    policy_size = _core.GameState(size, 2, walls).policy_mask().size
    config = _core.SelfPlayConfig(
        size, 2, walls, plies, full_visits=visits, full_probability=1
    )
    features = np.empty((width, 16, size, size), dtype=np.float32)
    masks = np.empty((width, policy_size), dtype=np.uint8)
    logits = np.zeros((width, policy_size), dtype=np.float32)
    values = np.zeros((width, 5), dtype=np.float32)
    values[:, 4] = 1
    pool = _core.SelfPlayPool(config, games=games, seed=1)
    positions = leaves = batches = 0
    started = perf_counter()
    while not pool.done():
        count = pool.collect(features, masks)
        if count:
            pool.submit(logits[:count], values[:count])
            leaves += count
            batches += 1
        positions += len(pool.take_samples())
    elapsed = perf_counter() - started
    print(
        f"{size}x{size} B={width} positions={positions} "
        f"seconds={elapsed:.3f} positions/s={positions / elapsed:.1f} "
        f"simulations/s={positions * visits / elapsed:.1f} "
        f"evaluated leaves/s={leaves / elapsed:.1f} "
        f"mean batch={leaves / batches:.1f}"
    )


def main() -> None:
    """Run the requested comparison on two board and two batch sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--plies", type=int, default=24)
    args = parser.parse_args()
    for size, walls in ((5, 4), (9, 10)):
        for width in (256, 1024):
            measure(size, walls, width, args.games, args.plies)


if __name__ == "__main__":
    main()
