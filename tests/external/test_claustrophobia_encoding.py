"""Check the external network's input planes without model weights."""

from collections import deque
from itertools import product
from random import Random

import numpy as np
import pytest

from contrib.external.claustrophobia_encoding import encode
from quoridor import _core


@pytest.mark.parametrize("actions", [[], ["a1v"]], ids=["empty", "rotated"])
def test_opening_planes(actions):
    state = _core.GameState(9, 2, 10)
    for action in actions:
        state.apply(action)
    expected = np.zeros((20, 9, 9), dtype=np.float32)
    expected[0, 0, 4] = expected[1, 8, 4] = 1
    expected[4:7] = 1
    expected[7] = np.arange(8, -1, -1)[:, None] / 20
    expected[8] = np.arange(9)[:, None] / 20
    expected[9:11, :, 4] = 1
    expected[11:13, :8, :8] = 1
    # A horizontal wall sends a pawn one step sideways to get around it.
    expected[14:16] = expected[7:9]
    expected[14, :8, 3:6] = np.arange(9, 1, -1)[:, None] / 20
    expected[15, 1:, 3:6] = np.arange(2, 10)[:, None] / 20
    expected[(16, 18), :8, 3:5] = 1 / 8
    if actions:
        expected[3, 7, 7] = 1
        expected[5] = 0.9
        expected[11, 7, 7] = 0
        expected[12, 6:8, 7] = 0
    np.testing.assert_array_equal(encode(state.features()[None])[0], expected)


CELLS = [(row, col) for row in range(9) for col in range(9)]
GOALS = [[(row, col) for col in range(9)] for row in (8, 0)]
NEIGHBORS = {
    (row, col): [
        (near_row, near_col)
        for near_row, near_col in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        )
        if 0 <= near_row < 9 and 0 <= near_col < 9
    ]
    for row, col in CELLS
}


def _distances(sources, blocked):
    distance = dict.fromkeys(sources, 0)
    pending = deque(sources)
    while pending:
        cell = pending.popleft()
        for neighbor in NEIGHBORS[cell]:
            if neighbor not in distance and (cell, neighbor) not in blocked:
                distance[neighbor] = distance[cell] + 1
                pending.append(neighbor)
    return distance


def _blocked_edges(row, col, kind):
    if kind == 0:
        pairs = [((row, c), (row + 1, c)) for c in (col, col + 1)]
    else:
        pairs = [((r, col), (r, col + 1)) for r in (row, row + 1)]
    return set(pairs + [(end, start) for start, end in pairs])


def _canonical(square, mover, last):
    row, col = int(square[1]) - 1, ord(square[0]) - ord("a")
    return (row, col) if mover == 0 else (last - row, last - col)


def _slow_wall_planes(output, pawns, blocked, occupied, fields, base):
    worst = [field.copy() for field in fields]
    for kind, row, col in product(range(2), range(8), range(8)):
        wall = _blocked_edges(row, col, kind)
        if (row, col) in occupied or wall & blocked:
            continue
        new_fields = [_distances(goal, blocked | wall) for goal in GOALS]
        if any(
            pawn not in field
            for pawn, field in zip(pawns, new_fields, strict=True)
        ):
            continue
        output[11 + kind, row, col] = 1
        for side, field in enumerate(new_fields):
            delay = field[pawns[side]] - base[side]
            if delay <= 0:
                continue
            worst[side] = {
                cell: max(worst[side].get(cell, 100), field.get(cell, 100))
                for cell in CELLS
            }
            if output[5 - side, 0, 0] > 0:
                output[18 - 2 * side + kind, row, col] = min(delay, 8) / 8
    for side, field in enumerate(worst):
        output[14 + side].flat = [
            min(field.get(cell, 100), 20) / 20 for cell in CELLS
        ]


def _slow_planes(state, actions):
    """Build the graph from absolute move notation and try every wall."""
    output = np.zeros((20, 9, 9), dtype=np.float32)
    mover = state.current_player
    players = (mover, 1 - mover)
    pawns = [_canonical(state.pawns[seat], mover, 8) for seat in players]
    blocked = set()
    occupied = set()
    for action in actions:
        if action.endswith(("h", "v")):
            row, col = _canonical(action, mover, 7)
            kind = int(action.endswith("v"))
            output[2 + kind, row, col] = 1
            blocked.update(_blocked_edges(row, col, kind))
            occupied.add((row, col))
    for side, (row, col) in enumerate(pawns):
        output[side, row, col] = 1
        output[4 + side] = state.walls_left[players[side]] / 10
    output[6] = 1
    fields = [_distances(goal, blocked) for goal in GOALS]
    base = [field[pawn] for field, pawn in zip(fields, pawns, strict=True)]
    for side, pawn in enumerate(pawns):
        from_pawn = _distances([pawn], blocked)
        for row, col in CELLS:
            cell = (row, col)
            distance = fields[side].get(cell, 100)
            output[7 + side, row, col] = min(distance, 20) / 20
            output[9 + side, row, col] = (
                distance + from_pawn.get(cell, 100) == base[side]
            )
    output[13] = max(-1, min(1, (base[1] - base[0]) / 20))
    _slow_wall_planes(output, pawns, blocked, occupied, fields, base)
    return output


def test_planes_match_independent_graph_search():
    rng = Random(572)
    positions, expected = [], []
    excluded_slots = 0
    for index in range(36):
        state = _core.GameState(9, 2, (0, 2, 10)[index % 3])
        record = []
        for _ in range(index):
            actions = state.legal_actions()
            pawn_moves = [action for action in actions if len(action) == 2]
            action = rng.choice(pawn_moves if rng.random() < 0.4 else actions)
            child = state.copy()
            child.apply(action)
            if child.is_terminal:
                break
            record.append(action)
            state = child
        planes = _slow_planes(state, record)
        positions.append(state.features())
        expected.append(planes)
        # Count geometrically possible walls excluded by the path rule.
        blocked, occupied = set(), set()
        for kind, row, col in zip(*planes[2:4].nonzero(), strict=True):
            blocked.update(_blocked_edges(row, col, kind))
            occupied.add((row, col))
        excluded_slots += sum(
            not planes[11 + kind, row, col]
            and (row, col) not in occupied
            and not (_blocked_edges(row, col, kind) & blocked)
            for kind in range(2)
            for row in range(8)
            for col in range(8)
        )
    assert excluded_slots > 0
    np.testing.assert_array_equal(encode(np.stack(positions)), expected)


def test_mirrored_positions_give_mirrored_planes():
    rng = Random(94)
    states = []
    for plies in range(0, 40, 2):
        state = _core.GameState(9, 2, 10)
        for _ in range(plies):
            child = state.copy()
            child.apply(rng.choice(state.legal_actions()))
            if child.is_terminal:
                break
            state = child
        states.append(state)
    features = np.stack([state.features() for state in states])
    planes = encode(features)
    expected = planes[..., ::-1].copy()
    walls = [2, 3, 11, 12, 16, 17, 18, 19]
    # Wall slots use eight columns and leave the ninth empty.
    expected[:, walls, :, :8] = planes[:, walls, :, 7::-1]
    expected[:, walls, :, 8] = 0
    np.testing.assert_array_equal(
        encode(_core.mirror_features(features)), expected
    )
