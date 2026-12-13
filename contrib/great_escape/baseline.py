"""Play a shortest route and place a delaying wall when behind."""

import sys
from dataclasses import replace
from itertools import pairwise
from typing import TextIO

from contrib.great_escape.referee import (
    NEIGHBORS,
    SIZE,
    Action,
    Board,
    Cell,
    IllegalActionError,
    Pawn,
    Wall,
)


def read_board(stream: TextIO, players: int) -> Board | None:
    """Read a position from the same protocol used by standalone bots."""
    first = stream.readline()
    if not first:
        return None
    rows = [first, *(stream.readline() for _ in range(players - 1))]
    pawns = []
    for row in rows:
        x, y, walls_left = map(int, row.split())
        pawns.append(None if x == -1 else Pawn((x, y), walls_left))
    walls = []
    for _ in range(int(stream.readline())):
        x, y, orientation = stream.readline().split()
        walls.append(Wall(int(x), int(y), orientation))
    return Board(pawns, walls)


def route_walls(path: list[Cell]) -> list[Wall]:
    """Enumerate walls that could increase the length of this route."""
    walls = set()
    for (x1, y1), (x2, y2) in pairwise(path):
        if x1 == x2:
            walls.update(
                (Wall(x1 - 1, max(y1, y2), "H"), Wall(x1, max(y1, y2), "H"))
            )
        else:
            walls.update(
                (Wall(max(x1, x2), y1 - 1, "V"), Wall(max(x1, x2), y1, "V"))
            )
    return sorted(walls, key=lambda wall: (wall.x, wall.y, wall.orientation))


def delaying_wall(
    board: Board, seat: int, rival: int, own_path: list[Cell], path: list[Cell]
) -> Wall | None:
    """Find the greatest gain in race distance against the nearest rival."""
    best_wall = None
    best_score = (0, 0)
    for wall in route_walls(path):
        trial = Board(
            [
                replace(pawn) if pawn is not None else None
                for pawn in board.pawns
            ],
            board.walls.copy(),
        )
        try:
            trial.apply(seat, wall)
        except IllegalActionError:
            continue
        next_own = trial.shortest_path(own_path[0], seat)
        next_rival = trial.shortest_path(path[0], rival)
        assert next_own is not None and next_rival is not None
        delay = len(next_rival) - len(path)
        gain = delay - (len(next_own) - len(own_path))
        if gain > 0 and (gain, delay) > best_score:
            best_wall = wall
            best_score = gain, delay
    return best_wall


def choose_action(board: Board, seat: int) -> Action:
    """Advance on a shortest path unless a wall improves a losing race."""
    pawn = board.pawns[seat]
    assert pawn is not None
    own_path = board.shortest_path(pawn.cell, seat)
    assert own_path is not None and len(own_path) >= 2
    if pawn.walls_left and len(own_path) > 2:
        rivals = []
        for player, other in enumerate(board.pawns):
            if player != seat and other is not None:
                path = board.shortest_path(other.cell, player)
                assert path is not None
                rivals.append((len(path), player, path))
        closest = min(rivals, default=None)
        if closest is not None and closest[0] < len(own_path):
            wall = delaying_wall(board, seat, closest[1], own_path, closest[2])
            if wall is not None:
                return wall
    return next(
        step
        for step, cell in NEIGHBORS[pawn.cell].items()
        if cell == own_path[1]
    )


def main() -> None:
    """Respond to each position until the referee closes the pipe."""
    width, height, players, seat = (
        int(sys.stdin.readline()) for _ in range(4)
    )
    if (width, height) != (SIZE, SIZE):
        raise ValueError("expected a 9x9 board")
    while (board := read_board(sys.stdin, players)) is not None:
        print(choose_action(board, seat), flush=True)


if __name__ == "__main__":
    main()
