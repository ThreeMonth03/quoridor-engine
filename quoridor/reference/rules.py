"""Implement the Quoridor rules specified in docs/RULES.md."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

type Square = tuple[int, int]
type Wall = tuple[int, int, str]
type Edge = tuple[Square, Square]

_COLUMNS = "abcdefghi"
_ROWS = "123456789"
_DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))


@dataclass(frozen=True, slots=True)
class Config:
    """Define the board, seats, wall inventory, and optional ply limit."""

    size: int
    players: int
    walls: int
    max_plies: int

    def __post_init__(self) -> None:
        for value in (self.size, self.players, self.walls, self.max_plies):
            if type(value) is not int:
                raise ValueError("Configuration fields must be integers")
        if not 3 <= self.size <= 9:
            raise ValueError("Board size must be between 3 and 9")
        if self.players not in (2, 4):
            raise ValueError("Player count must be 2 or 4")
        if not 0 <= self.walls <= 20:
            raise ValueError("Wall count must be between 0 and 20")
        if self.max_plies < 0:
            raise ValueError("Ply limit must be nonnegative")


@dataclass(frozen=True, slots=True)
class State:
    """Store a position with pawn squares and wall counts in seat order."""

    config: Config
    pawns: tuple[Square, ...]
    walls_left: tuple[int, ...]
    walls: frozenset[Wall] = frozenset()
    current_player: int = 0
    ply: int = 0
    winner: int | None = None

    @property
    def is_terminal(self) -> bool:
        """Return whether a player won or the ply limit was reached."""
        limit = self.config.max_plies
        return self.winner is not None or (limit > 0 and self.ply >= limit)


class IllegalActionError(ValueError):
    """Indicate that an action is malformed or illegal in the position."""


def new_game(config: Config) -> State:
    """Return the initial position for the given configuration."""
    middle = config.size // 2
    last = config.size - 1
    south = (middle, 0)
    north = (last - middle, last)
    pawns = (south, north)
    if config.players == 4:
        pawns = (south, (0, last - middle), north, (last, middle))
    return State(config, pawns, (config.walls,) * config.players)


def legal_actions(state: State) -> list[str]:
    """Return all legal actions in notation order."""
    if state.is_terminal:
        return []
    blocked = _blocked_edges(state.walls)
    actions = [_notation(square) for square in _pawn_moves(state, blocked)]
    actions.extend(_notation(wall) for wall in _legal_walls(state, blocked))
    return sorted(actions) or ["pass"]


def apply_action(state: State, action: str) -> State:
    """Return the position after a legal action.

    :raises IllegalActionError: if the action is malformed or illegal.
    """
    if state.is_terminal:
        raise IllegalActionError("The game is finished")
    move = _parse_action(action)
    blocked = _blocked_edges(state.walls)
    if move is None:
        legal = (
            not _pawn_moves(state, blocked)
            and next(_legal_walls(state, blocked), None) is None
        )
    elif len(move) == 2:
        legal = move in _pawn_moves(state, blocked)
    else:
        legal = _can_place_wall(state, move, blocked)
    if not legal:
        raise IllegalActionError(f"Illegal action: {action!r}")
    return _advance(state, move)


def perft(state: State, depth: int) -> int:
    """Count legal action sequences of exactly the given depth."""
    if type(depth) is not int or depth < 0:
        raise ValueError("Perft depth must be a nonnegative integer")
    if depth == 0:
        return 1
    actions = legal_actions(state)
    if depth == 1:
        return len(actions)
    return sum(
        perft(apply_action(state, action), depth - 1) for action in actions
    )


def _notation(move: Square | Wall) -> str:
    square = _COLUMNS[move[0]] + _ROWS[move[1]]
    return square if len(move) == 2 else square + move[2]


def _parse_action(action: str) -> Square | Wall | None:
    if not isinstance(action, str):
        raise IllegalActionError(f"Malformed action: {action!r}")
    if action == "pass":
        return None
    if (
        len(action) not in (2, 3)
        or action[0] not in _COLUMNS
        or action[1] not in _ROWS
    ):
        raise IllegalActionError(f"Malformed action: {action!r}")
    x = _COLUMNS.index(action[0])
    y = _ROWS.index(action[1])
    if len(action) == 2:
        return x, y
    if action[2] in ("h", "v"):
        return x, y, action[2]
    raise IllegalActionError(f"Malformed action: {action!r}")


def _goal(config: Config, seat: int) -> tuple[int, int]:
    """Return the coordinate axis and target value for a seat's goal."""
    last = config.size - 1
    if config.players == 2:
        return 1, last if seat == 0 else 0
    return ((1, last), (0, last), (1, 0), (0, 0))[seat]


def _advance(state: State, move: Square | Wall | None) -> State:
    seat = state.current_player
    pawns = state.pawns
    walls_left = state.walls_left
    walls = state.walls
    winner = None
    if move is not None:
        if len(move) == 2:
            pawns = pawns[:seat] + (move,) + pawns[seat + 1 :]
            axis, target = _goal(state.config, seat)
            if move[axis] == target:
                winner = seat
        else:
            remaining = walls_left[seat] - 1
            walls_left = (
                walls_left[:seat] + (remaining,) + walls_left[seat + 1 :]
            )
            walls = walls | {move}
    return State(
        config=state.config,
        pawns=pawns,
        walls_left=walls_left,
        walls=walls,
        current_player=(seat + 1) % state.config.players,
        ply=state.ply + 1,
        winner=winner,
    )


def _offset(square: Square, direction: Square) -> Square:
    return square[0] + direction[0], square[1] + direction[1]


def _can_step(
    start: Square, end: Square, size: int, blocked: set[Edge]
) -> bool:
    edge = (start, end) if start < end else (end, start)
    return 0 <= end[0] < size and 0 <= end[1] < size and edge not in blocked


def _jump_targets(
    pawn: Square, direction: Square, size: int, blocked: set[Edge]
) -> tuple[Square, ...]:
    beyond = _offset(pawn, direction)
    if _can_step(pawn, beyond, size, blocked):
        return (beyond,)
    dx, dy = direction
    sideways = (_offset(pawn, (-dy, dx)), _offset(pawn, (dy, -dx)))
    return tuple(
        square for square in sideways if _can_step(pawn, square, size, blocked)
    )


def _pawn_moves(state: State, blocked: set[Edge]) -> set[Square]:
    start = state.pawns[state.current_player]
    occupied = set(state.pawns)
    size = state.config.size
    destinations = set()
    for direction in _DIRECTIONS:
        adjacent = _offset(start, direction)
        if not _can_step(start, adjacent, size, blocked):
            continue
        if adjacent not in occupied:
            destinations.add(adjacent)
            continue
        destinations.update(
            square
            for square in _jump_targets(adjacent, direction, size, blocked)
            if square not in occupied
        )
    return destinations


def _wall_edges(wall: Wall) -> tuple[Edge, Edge]:
    x, y, orientation = wall
    if orientation == "h":
        return ((x, y), (x, y + 1)), ((x + 1, y), (x + 1, y + 1))
    return ((x, y), (x + 1, y)), ((x, y + 1), (x + 1, y + 1))


def _blocked_edges(walls: frozenset[Wall]) -> set[Edge]:
    return {edge for wall in walls for edge in _wall_edges(wall)}


def _has_path(
    config: Config, seat: int, pawn: Square, blocked: set[Edge]
) -> bool:
    axis, target = _goal(config, seat)
    queue = deque([pawn])
    visited = {pawn}
    while queue:
        square = queue.popleft()
        if square[axis] == target:
            return True
        for direction in _DIRECTIONS:
            neighbor = _offset(square, direction)
            if neighbor not in visited and _can_step(
                square, neighbor, config.size, blocked
            ):
                visited.add(neighbor)
                queue.append(neighbor)
    return False


def _can_place_wall(state: State, wall: Wall, blocked: set[Edge]) -> bool:
    if state.walls_left[state.current_player] == 0:
        return False
    x, y, orientation = wall
    limit = state.config.size - 1
    if not (0 <= x < limit and 0 <= y < limit):
        return False
    crossing = (x, y, "v" if orientation == "h" else "h")
    if crossing in state.walls:
        return False
    edges = _wall_edges(wall)
    if any(edge in blocked for edge in edges):
        return False
    blocked_after = blocked.union(edges)
    return all(
        _has_path(state.config, seat, pawn, blocked_after)
        for seat, pawn in enumerate(state.pawns)
    )


def _legal_walls(state: State, blocked: set[Edge]) -> Iterator[Wall]:
    if state.walls_left[state.current_player] == 0:
        return
    anchors = range(state.config.size - 1)
    for x in anchors:
        for y in anchors:
            for orientation in ("h", "v"):
                wall = (x, y, orientation)
                if _can_place_wall(state, wall, blocked):
                    yield wall
