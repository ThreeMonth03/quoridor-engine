"""Run process-based matches for The Great Escape."""

import math
import os
import random
import re
import select
import subprocess
import time
from collections import deque
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Self

SIZE = 9
ROUND_LIMIT = 100
OFF_BOARD = "-1 -1 -1"
MAX_OUTPUT_BYTES = 256

DIRECTIONS = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, -1), "DOWN": (0, 1)}
ACTION_LINE = re.compile(
    r"(LEFT|RIGHT|UP|DOWN|[0-9]+[ \t]+[0-9]+[ \t]+[HV])"
    r"(?:[ \t]+(.*))?"
)

type Cell = tuple[int, int]
type Edge = tuple[Cell, Cell]
type Action = str | Wall


class IllegalActionError(ValueError):
    """Report a protocol or rules violation that forfeits the game."""


@dataclass(frozen=True)
class Wall:
    x: int
    y: int
    orientation: str

    def __str__(self) -> str:
        return f"{self.x} {self.y} {self.orientation}"

    def edges(self) -> tuple[Edge, Edge]:
        """Return the two blocked adjacencies in coordinate order."""
        x, y = self.x, self.y
        if self.orientation == "H" and 0 <= x < SIZE - 1 and 0 < y < SIZE:
            return ((x, y - 1), (x, y)), ((x + 1, y - 1), (x + 1, y))
        if self.orientation == "V" and 0 < x < SIZE and 0 <= y < SIZE - 1:
            return ((x - 1, y), (x, y)), ((x - 1, y + 1), (x, y + 1))
        raise IllegalActionError("wall leaves the board")

    def crossing(self) -> Self:
        """Return the perpendicular wall with the same midpoint."""
        if self.orientation == "H":
            return Wall(self.x + 1, self.y - 1, "V")
        return Wall(self.x - 1, self.y + 1, "H")


def edge_between(first: Cell, second: Cell) -> Edge:
    """Order an adjacency consistently in both travel directions."""
    return (first, second) if first < second else (second, first)


def inside(cell: Cell) -> bool:
    """Check whether the cell is on the board."""
    return 0 <= cell[0] < SIZE and 0 <= cell[1] < SIZE


def neighbors(cell: Cell) -> dict[str, Cell]:
    """Enumerate the adjacent cells within the board."""
    x, y = cell
    return {
        direction: (x + dx, y + dy)
        for direction, (dx, dy) in DIRECTIONS.items()
        if inside((x + dx, y + dy))
    }


NEIGHBORS = {
    (x, y): neighbors((x, y)) for x in range(SIZE) for y in range(SIZE)
}
NEIGHBOR_EDGES = {
    cell: tuple((other, edge_between(cell, other)) for other in steps.values())
    for cell, steps in NEIGHBORS.items()
}


def at_goal(cell: Cell, player: int) -> bool:
    """Check the goal edge for the given seat."""
    x, y = cell
    return (x == SIZE - 1, x == 0, y == SIZE - 1)[player]


@dataclass
class Pawn:
    cell: Cell
    walls_left: int


@dataclass
class Board:
    pawns: list[Pawn | None]
    walls: list[Wall] = field(default_factory=list)
    blocked: set[Edge] = field(init=False, default_factory=set)

    def __post_init__(self) -> None:
        for wall in self.walls:
            self.blocked.update(wall.edges())

    def shortest_path(self, start: Cell, player: int) -> list[Cell] | None:
        """Find a route to a goal edge, including the start and goal cells."""
        queue = deque([start])
        previous: dict[Cell, Cell | None] = {start: None}
        while queue:
            cell = queue.popleft()
            if at_goal(cell, player):
                path = []
                while cell is not None:
                    path.append(cell)
                    cell = previous[cell]
                return path[::-1]
            for other, edge in NEIGHBOR_EDGES[cell]:
                if other not in previous and edge not in self.blocked:
                    previous[other] = cell
                    queue.append(other)
        return None

    def apply(self, player: int, action: Action) -> bool:
        """Apply a legal action and indicate whether the pawn reached goal."""
        pawn = self.pawns[player]
        assert pawn is not None
        if isinstance(action, Wall):
            self._place_wall(pawn, action)
            return False
        destination = NEIGHBORS[pawn.cell].get(action)
        if destination is None:
            raise IllegalActionError("movement leaves the board")
        if edge_between(pawn.cell, destination) in self.blocked:
            raise IllegalActionError("movement crosses a wall")
        pawn.cell = destination
        return at_goal(destination, player)

    def _place_wall(self, pawn: Pawn, wall: Wall) -> None:
        if pawn.walls_left <= 0:
            raise IllegalActionError("no walls left")
        edges = wall.edges()
        if not self.blocked.isdisjoint(edges):
            raise IllegalActionError("wall overlaps another wall")
        if wall.crossing() in self.walls:
            raise IllegalActionError("wall crosses another wall")
        self.blocked.update(edges)
        for player, other in enumerate(self.pawns):
            if (
                other is not None
                and self.shortest_path(other.cell, player) is None
            ):
                self.blocked.difference_update(edges)
                raise IllegalActionError(
                    f"wall cuts player {player}'s last path"
                )
        pawn.walls_left -= 1
        self.walls.append(wall)

    def turn_input(self) -> bytes:
        """Encode the current board as a turn for any player."""
        lines = [
            OFF_BOARD
            if pawn is None
            else f"{pawn.cell[0]} {pawn.cell[1]} {pawn.walls_left}"
            for pawn in self.pawns
        ]
        lines.append(str(len(self.walls)))
        lines.extend(str(wall) for wall in self.walls)
        return ("\n".join(lines) + "\n").encode("ascii")


def parse_action(line: str) -> Action:
    """Parse a single action with an optional message of 20 characters."""
    match = ACTION_LINE.fullmatch(line)
    if match is None:
        raise IllegalActionError("invalid action syntax")
    action, message = match.groups()
    if message and (len(message) > 20 or not message.isprintable()):
        raise IllegalActionError("invalid action message")
    if action in DIRECTIONS:
        return action
    x, y, orientation = action.split()
    return Wall(int(x), int(y), orientation)


def random_board(players: int, rng: random.Random, three_walls: int) -> Board:
    """Place each pawn uniformly along its seat's starting edge."""
    if players not in (2, 3):
        raise ValueError("expected two or three players")
    if three_walls < 0:
        raise ValueError("wall count must be nonnegative")
    walls = 10 if players == 2 else three_walls
    starts = [(0, rng.randrange(SIZE)), (SIZE - 1, rng.randrange(SIZE))]
    if players == 3:
        starts.append((rng.randrange(SIZE), 0))
    return Board([Pawn(cell, walls) for cell in starts])


def remaining(deadline: float) -> float:
    wait = deadline - time.monotonic()
    if wait <= 0:
        raise TimeoutError("turn exceeded its time limit")
    return wait


class BotProcess:
    """Exchange turns over POSIX pipes with a single match process."""

    def __init__(self, command: Sequence[str], players: int, seat: int):
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.input_fd = self.process.stdin.fileno()
        self.output_fd = self.process.stdout.fileno()
        os.set_blocking(self.input_fd, False)
        os.set_blocking(self.output_fd, False)
        self.header = f"{SIZE}\n{SIZE}\n{players}\n{seat}\n".encode("ascii")
        self.worst_ms = 0.0

    def close(self) -> None:
        """Stop and reap the process and close its pipes."""
        self.process.kill()
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()

    def _write(self, payload: bytes, deadline: float) -> None:
        pending = memoryview(payload)
        while pending:
            if not select.select([], [self.input_fd], [], remaining(deadline))[
                1
            ]:
                raise TimeoutError("bot did not read its input")
            try:
                pending = pending[os.write(self.input_fd, pending) :]
            except BlockingIOError:
                continue
            except BrokenPipeError as error:
                raise IllegalActionError("bot closed its input") from error

    def _read_line(self, deadline: float) -> bytes:
        line = bytearray()
        while len(line) <= MAX_OUTPUT_BYTES:
            if not select.select(
                [self.output_fd], [], [], remaining(deadline)
            )[0]:
                raise TimeoutError("bot did not finish its output line")
            chunk = os.read(self.output_fd, MAX_OUTPUT_BYTES + 2 - len(line))
            if not chunk:
                raise IllegalActionError("bot exited without an output line")
            line.extend(chunk)
            complete, newline, extra = line.partition(b"\n")
            if newline:
                if extra:
                    raise IllegalActionError(
                        "bot wrote more than one output line"
                    )
                if len(complete) <= MAX_OUTPUT_BYTES:
                    return bytes(complete.removesuffix(b"\r"))
                break
        raise IllegalActionError("bot output line is too long")

    def turn(self, payload: bytes, timeout_ms: float) -> Action:
        """Send a turn and parse the response inside the wall-clock limit."""
        payload = self.header + payload
        self.header = b""
        start = time.monotonic()
        deadline = start + timeout_ms / 1000
        try:
            self._write(payload, deadline)
            line = self._read_line(deadline)
            remaining(deadline)
        finally:
            self.worst_ms = max(
                self.worst_ms, (time.monotonic() - start) * 1000
            )
        try:
            return parse_action(line.decode("utf-8"))
        except UnicodeDecodeError as error:
            raise IllegalActionError("bot output is not UTF-8") from error


@dataclass(frozen=True)
class Forfeit:
    player: int
    kind: str
    reason: str


@dataclass(frozen=True)
class MatchResult:
    places: tuple[int, ...]
    rounds: int
    forfeits: tuple[Forfeit, ...]
    worst_ms: tuple[float, ...]


def play_round(
    board: Board,
    bots: Sequence[BotProcess],
    timeout_ms: float,
    arrived: list[int],
    forfeits: list[Forfeit],
) -> bool:
    """Play one round and indicate whether to play another."""
    for player, bot in enumerate(bots):
        if board.pawns[player] is None:
            continue
        try:
            reached = board.apply(
                player, bot.turn(board.turn_input(), timeout_ms)
            )
        except TimeoutError as error:
            forfeits.append(Forfeit(player, "timeout", str(error)))
        except IllegalActionError as error:
            forfeits.append(Forfeit(player, "illegal", str(error)))
        else:
            if not reached:
                continue
            arrived.append(player)
        board.pawns[player] = None
        if len(bots) == 2:
            return False
    return any(pawn is not None for pawn in board.pawns)


def rankings(
    board: Board, arrived: list[int], forfeits: list[Forfeit]
) -> tuple[int, ...]:
    """Rank arrivals, then any remaining pawns, then forfeits."""
    places = [len(arrived) + 1] * len(board.pawns)
    for rank, player in enumerate(arrived, 1):
        places[player] = rank
    for rank, forfeit in enumerate(forfeits):
        places[forfeit.player] = len(places) - rank
    return tuple(places)


def play_match(
    commands: Sequence[Sequence[str]],
    *,
    rng: random.Random,
    timeout_ms: float = 100,
    three_walls: int = 6,
) -> MatchResult:
    """Run one match with fresh processes and random starting cells."""
    if not math.isfinite(timeout_ms) or timeout_ms <= 0:
        raise ValueError("timeout must be finite and positive")
    board = random_board(len(commands), rng, three_walls)
    arrived: list[int] = []
    forfeits: list[Forfeit] = []
    with ExitStack() as stack:
        bots = []
        for seat, command in enumerate(commands):
            bot = BotProcess(command, len(commands), seat)
            stack.callback(bot.close)
            bots.append(bot)
        for _round_number in range(1, ROUND_LIMIT + 1):
            if not play_round(board, bots, timeout_ms, arrived, forfeits):
                break
        worst_ms = tuple(bot.worst_ms for bot in bots)
    return MatchResult(
        rankings(board, arrived, forfeits),
        _round_number,
        tuple(forfeits),
        worst_ms,
    )
