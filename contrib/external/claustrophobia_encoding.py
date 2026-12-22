"""Encode positions in the Claustrophobia v1.3.1 plane format."""

import numpy as np
from numpy.typing import NDArray

type Bits = NDArray[np.uint64]
type Grid = NDArray[np.bool_]
type Distances = NDArray[np.int16]

DISTANCE_CAP = 20
UNREACHABLE = 127
WALL_DELTA_CAP = 8
GOALS = np.zeros((2, 9, 9), dtype=np.bool_)
# The native canonical frame has the mover advancing toward row 8.
GOALS[0, 8] = GOALS[1, 0] = True


def _open_edges(walls: Grid) -> tuple[Grid, Grid]:
    horizontal, vertical = walls[:, 0], walls[:, 1]
    # Store edges at their lower-indexed endpoint.
    along_rows = ~horizontal
    along_rows[:, :, 1:] &= ~horizontal[:, :, :-1]
    along_rows[:, -1] = False
    along_columns = ~vertical
    along_columns[:, 1:] &= ~vertical[:, :-1]
    along_columns[:, :, -1] = False
    return along_rows, along_columns


def _distance_fields(
    goals_and_pawns: Grid, edges: tuple[Grid, Grid]
) -> Distances:
    row_edges, column_edges = (edge[:, None] for edge in edges)
    reached = goals_and_pawns
    fields = np.full(reached.shape, UNREACHABLE, dtype=np.int16)
    fields[reached] = 0
    for distance in range(1, 81):
        grown = reached.copy()
        across_rows = reached[:, :, :-1] & row_edges[:, :, :-1]
        grown[:, :, 1:] |= across_rows
        grown[:, :, :-1] |= reached[:, :, 1:] & row_edges[:, :, :-1]
        across_columns = reached[:, :, :, :-1] & column_edges[:, :, :, :-1]
        grown[:, :, :, 1:] |= across_columns
        grown[:, :, :, :-1] |= (
            reached[:, :, :, 1:] & column_edges[:, :, :, :-1]
        )
        new = grown & ~reached
        if not new.any():
            break
        fields[new] = distance
        reached = grown
    return fields


def _geometric_slots(walls: Grid) -> Grid:
    horizontal, vertical = walls[:, 0, :8, :8], walls[:, 1, :8, :8]
    slots = np.repeat((~(horizontal | vertical))[:, None], 2, axis=1)
    slots[:, 0, :, 1:] &= ~horizontal[:, :, :-1]
    slots[:, 0, :, :-1] &= ~horizontal[:, :, 1:]
    slots[:, 1, 1:] &= ~vertical[:, :-1]
    slots[:, 1, :-1] &= ~vertical[:, 1:]
    return slots


def _cut_candidates(
    paths: Grid, goals: Distances, edges: tuple[Grid, Grid], slots: Grid
) -> Grid:
    row_edges, column_edges = edges
    # A wall can delay a pawn only if it blocks a shortest-path edge.
    along_rows = (
        paths[:, :, :-1]
        & paths[:, :, 1:]
        & (np.abs(np.diff(goals, axis=2)) == 1)
        & row_edges[:, None, :-1]
    )
    along_columns = (
        paths[:, :, :, :-1]
        & paths[:, :, :, 1:]
        & (np.abs(np.diff(goals, axis=3)) == 1)
        & column_edges[:, None, :, :-1]
    )
    return (
        np.stack(
            (
                along_rows[:, :, :, :-1] | along_rows[:, :, :, 1:],
                along_columns[:, :, :-1] | along_columns[:, :, 1:],
            ),
            axis=2,
        )
        & slots[:, None]
    )


def _pack_cells(cells: Grid) -> Bits:
    padded = np.zeros((len(cells), 128), dtype=np.bool_)
    padded[:, :81] = cells.reshape(len(cells), 81)
    return np.packbits(padded, axis=1, bitorder="little").view("<u8").T.copy()


def _grow_bits(reached: Bits, row_edges: Bits, column_edges: Bits) -> Bits:
    # Shift the two words as one board. Open edges exclude board boundaries.
    low, high = reached
    row_low, row_high = reached & row_edges
    col_low, col_high = reached & column_edges
    return np.stack(
        (
            low
            | (row_low << 9)
            | (col_low << 1)
            | (((low >> 9) | (high << 55)) & row_edges[0])
            | (((low >> 1) | (high << 63)) & column_edges[0]),
            high
            | (row_high << 9)
            | (row_low >> 55)
            | (col_high << 1)
            | (col_low >> 63)
            | ((high >> 9) & row_edges[1])
            | ((high >> 1) & column_edges[1]),
        )
    )


def _wall_flood(
    goal: Bits, pawn: Bits, row_edges: Bits, column_edges: Bits
) -> tuple[Distances, Bits]:
    reached = goal
    distances = np.full(goal.shape[1], UNREACHABLE, dtype=np.int16)
    levels = np.empty((DISTANCE_CAP, *goal.shape), dtype=np.uint64)
    for distance in range(81):
        if distance < DISTANCE_CAP:
            levels[distance] = reached
        hit = np.bitwise_or.reduce(reached & pawn) != 0
        distances[hit & (distances == UNREACHABLE)] = distance
        if distance >= DISTANCE_CAP - 1 and hit.all():
            break
        grown = _grow_bits(reached, row_edges, column_edges)
        if np.array_equal(reached, grown):
            levels[distance + 1 :] = reached
            break
        reached = grown
    return distances, levels


def _threat_fields(
    goals: Distances,
    levels: Bits,
    board: NDArray[np.intp],
    side: NDArray[np.intp],
) -> Distances:
    threats = np.minimum(goals, DISTANCE_CAP)
    if len(board):
        # Intersect the cumulative levels for each board and affected player.
        combined = np.full(
            (*goals.shape[:2], DISTANCE_CAP, 2),
            np.iinfo(np.uint64).max,
            dtype=np.uint64,
        )
        np.bitwise_and.at(combined, (board, side), levels.transpose(2, 0, 1))
        cells = np.unpackbits(
            combined.astype("<u8", copy=False).view(np.uint8),
            axis=-1,
            bitorder="little",
        )[..., :81].reshape(*goals.shape[:2], DISTANCE_CAP, 9, 9)
        threats = np.maximum(
            threats, DISTANCE_CAP - cells.sum(axis=2, dtype=np.int16)
        )
    return threats


def _wall_planes(
    out: NDArray[np.float32],
    pawns: Grid,
    paths: Grid,
    goals: Distances,
    base: Distances,
    edges: tuple[Grid, Grid],
) -> None:
    legal = _geometric_slots(out[:, 2:4] != 0)
    board, side, kind, row, col = _cut_candidates(
        paths, goals, edges, legal
    ).nonzero()
    threats = goals
    if len(board):
        row_edges, column_edges = (edge[board] for edge in edges)
        candidate = np.arange(len(board))
        horizontal = kind == 0
        row_edges[candidate, row, col] &= ~horizontal
        row_edges[candidate, row, col + 1] &= ~horizontal
        column_edges[candidate, row, col] &= horizontal
        column_edges[candidate, row + 1, col] &= horizontal
        distance, levels = _wall_flood(
            _pack_cells(GOALS[side]),
            _pack_cells(pawns[board, side]),
            _pack_cells(row_edges),
            _pack_cells(column_edges),
        )
        sealed = distance == UNREACHABLE
        legal[board[sealed], kind[sealed], row[sealed], col[sealed]] = False
        delta = distance - base[board, side]
        delays = (delta > 0) & legal[board, kind, row, col]
        threats = _threat_fields(
            goals, levels[:, :, delays], board[delays], side[delays]
        )
        available = delays & (out[board, 5 - side, 0, 0] > 0)
        plane = 18 - 2 * side[available] + kind[available]
        out[board[available], plane, row[available], col[available]] = (
            np.minimum(delta[available], WALL_DELTA_CAP) / WALL_DELTA_CAP
        )
    out[:, 11:13, :8, :8] = legal
    out[:, 14:16] = np.minimum(threats, DISTANCE_CAP) / DISTANCE_CAP


def encode(features: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert a batch of native 9x9 two-player features to 20 planes."""
    if features.shape[1:] != (16, 9, 9) or features[:, 15, 0, 0].any():
        raise ValueError("Claustrophobia requires 9x9 two-player features")
    out = np.zeros((len(features), 20, 9, 9), dtype=np.float32)
    out[:, :6] = features[:, (0, 1, 4, 5, 10, 11)]
    out[:, 6] = 1
    pawns = out[:, :2] != 0
    edges = _open_edges(out[:, 2:4] != 0)
    starts = np.concatenate(
        (np.broadcast_to(GOALS, pawns.shape), pawns), axis=1
    )
    fields = _distance_fields(starts, edges)
    goals, from_pawn = fields[:, :2], fields[:, 2:]
    base = np.where(pawns, goals, UNREACHABLE).min(axis=(2, 3))
    paths = (goals + from_pawn == base[:, :, None, None]) & (
        base[:, :, None, None] != UNREACHABLE
    )
    out[:, 7:9] = np.minimum(goals, DISTANCE_CAP) / DISTANCE_CAP
    out[:, 9:11] = paths
    difference = np.clip((base[:, 1] - base[:, 0]) / DISTANCE_CAP, -1, 1)
    out[:, 13] = np.where((base == UNREACHABLE).any(axis=1), 0, difference)[
        :, None, None
    ]
    _wall_planes(out, pawns, paths, goals, base, edges)
    return out
