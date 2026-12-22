"""Serve the reference rules over the Quoridor Text Protocol."""

import os
import random
import re
import sys
import threading
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from queue import Queue

from quoridor.reference import rules

_MAX_SEED = 2**31 - 1
_PLAYERS = ("search", "greedy", "random")


class CommandError(ValueError):
    """Describe a failed QTP command."""


def _integer(value: str) -> int:
    if not re.fullmatch(r"[+-]?[0-9]+", value):
        raise CommandError(f"invalid integer {value}")
    return int(value)


def _arguments(words: list[str], keys: tuple[str, ...]) -> dict[str, int]:
    values = {}
    for word in words:
        key, separator, value = word.partition("=")
        if not separator or key not in keys or key in values:
            raise CommandError(f"invalid argument {word}")
        values[key] = _integer(value)
    return values


def _distances(
    config: rules.Config, seat: int, blocked: set[rules.Edge]
) -> dict[rules.Square, int]:
    axis, target = rules._goal(config, seat)
    goals = [
        (target, index) if axis == 0 else (index, target)
        for index in range(config.size)
    ]
    distances = dict.fromkeys(goals, 0)
    pending = deque(goals)
    while pending:
        square = pending.popleft()
        for direction in rules._DIRECTIONS:
            neighbor = rules._offset(square, direction)
            if neighbor not in distances and rules._can_step(
                square, neighbor, config.size, blocked
            ):
                distances[neighbor] = distances[square] + 1
                pending.append(neighbor)
    return distances


def _choose(
    state: rules.State, player: str, rng: random.Random, stop: threading.Event
) -> tuple[str, int]:
    blocked = rules._blocked_edges(state.walls)
    pawns = sorted(rules._pawn_moves(state, blocked))
    if player == "random":
        actions = [rules._notation(pawn) for pawn in pawns]
        for wall in rules._legal_walls(state, blocked):
            actions.append(rules._notation(wall))
            if stop.is_set():
                break
        actions = sorted(actions) or ["pass"]
        return rng.choice(actions), len(actions)
    if not pawns:
        actions = rules.legal_actions(state)
        return actions[0], len(actions)
    distances = _distances(state.config, state.current_player, blocked)
    best = min(distances[pawn] for pawn in pawns)
    choices = [pawn for pawn in pawns if distances[pawn] == best]
    return rules._notation(rng.choice(choices)), len(pawns)


def _emit(line: str) -> None:
    print(line, flush=True)


def _result(state: rules.State) -> str:
    if state.winner is not None:
        return "win"
    return "draw" if state.is_terminal else "ongoing"


def _comma(values: Iterable[str | int]) -> str:
    return ",".join(map(str, values)) or "-"


def _state_line(state: rules.State, record: list[str]) -> str:
    blocked = rules._blocked_edges(state.walls)
    distances = [
        _distances(state.config, seat, blocked)[pawn]
        for seat, pawn in enumerate(state.pawns)
    ]
    fields = dict(
        **asdict(state.config),
        ply=state.ply,
        to_move="-" if state.is_terminal else state.current_player,
        result=_result(state),
        winner="-" if state.winner is None else state.winner,
        pawns=_comma(map(rules._notation, state.pawns)),
        walls_left=_comma(state.walls_left),
        distances=_comma(distances),
        placed=_comma(
            action for action in record if action.endswith(("h", "v"))
        ),
        record=_comma(record),
    )
    return "ok " + " ".join(f"{key}={value}" for key, value in fields.items())


def _board_lines(state: rules.State) -> Iterator[str]:
    size = state.config.size
    blocked = rules._blocked_edges(state.walls)
    pawns = {pawn: str(seat) for seat, pawn in enumerate(state.pawns)}
    for y in reversed(range(size)):
        row = []
        for x in range(size):
            row.append(pawns.get((x, y), "."))
            if x + 1 < size:
                row.append("|" if ((x, y), (x + 1, y)) in blocked else " ")
        yield f"# {y + 1} " + "".join(row)
        if y:
            edges = [
                "-" if ((x, y - 1), (x, y)) in blocked else " "
                for x in range(size)
            ]
            yield ("#   " + " ".join(edges)).rstrip()
    yield "#   " + " ".join("abcdefghi"[:size])


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Carry the search result back to the protocol loop."""

    action: str
    nodes: int


class ReferenceEngine:
    """Manage QTP commands and game history for the reference engine."""

    def __init__(self):
        self.states = [rules.new_game(rules.Config(9, 2, 10, 0))]
        self.record: list[str] = []
        self.player = "search"
        self.rng = random.Random(0)
        self.stop_search: threading.Event | None = None
        self.commands = {
            "qtp": self.qtp,
            "newgame": self.newgame,
            "setoption": self.setoption,
            "position": self.position,
            "play": self.play,
            "undo": self.undo,
            "legal": self.legal,
            "state": self.state,
            "go": self.go,
            "stop": self.stop,
            "show": self.show,
            "quit": self.quit,
        }
        self.events: Queue[str | SearchResult | None] = Queue()

    def run(self) -> None:
        """Read commands while a search runs and serialize their responses."""
        threading.Thread(target=self._read_commands, daemon=True).start()
        pending: deque[str | None] = deque()
        while True:
            event = (
                pending.popleft()
                if pending and self.stop_search is None
                else self.events.get()
            )
            if not self._handle_event(event, pending):
                return

    def _handle_event(
        self, event: str | SearchResult | None, pending: deque[str | None]
    ) -> bool:
        if isinstance(event, SearchResult):
            self._finish_search(event)
            return True
        if self.stop_search is None:
            return event is not None and self._dispatch(event)
        if event == "quit":
            return False
        if event == "stop":
            self.stop_search.set()
        else:
            pending.append(event)
        return True

    def _read_commands(self) -> None:
        # A blocking buffered stdin read can hold its lock at interpreter exit.
        pending = b""
        while chunk := os.read(sys.stdin.fileno(), 4096):
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                if line:
                    self.events.put(line.decode("ascii", errors="replace"))
        self.events.put(None)

    def _dispatch(self, line: str) -> bool:
        if any(not " " <= char <= "~" for char in line):
            _emit("error invalid command characters")
            return True
        command, *args = line.split(" ")
        handler = self.commands.get(command)
        if handler is None:
            _emit(f"error unknown command {command}")
            return True
        try:
            if command in ("play", "setoption") and len(args) != 1:
                raise CommandError(f"{command} requires one argument")
            if command in ("newgame", "position", "go", "play", "setoption"):
                handler(args)
            elif args:
                raise CommandError(f"{command} takes no arguments")
            else:
                handler()
        except ValueError as error:
            _emit(f"error {error}")
            return True
        return command != "quit"

    def qtp(self) -> None:
        _emit("id name quoridor-reference")
        _emit("id version 0.1.0")
        choices = " ".join(f"var {player}" for player in _PLAYERS)
        _emit(f"option name player type combo default search {choices}")
        _emit(f"option name seed type spin default 0 min 0 max {_MAX_SEED}")
        _emit("ok")

    def newgame(self, args: list[str]) -> None:
        values = _arguments(args, ("size", "players", "walls", "max_plies"))
        players = values.get("players", 2)
        config = rules.Config(
            values.get("size", 9),
            players,
            values.get("walls", 5 if players == 4 else 10),
            values.get("max_plies", 0),
        )
        self.states = [rules.new_game(config)]
        self.record = []
        _emit("ok")

    def setoption(self, args: list[str]) -> None:
        name, separator, value = args[0].partition("=")
        if not separator:
            raise CommandError("expected name=value")
        if name == "player" and value in _PLAYERS:
            self.player = value
        elif name == "seed" and 0 <= (seed := _integer(value)) <= _MAX_SEED:
            self.rng.seed(seed)
        else:
            raise CommandError(f"invalid option {name}={value}")
        _emit("ok")

    def position(self, actions: list[str]) -> None:
        states = [self.states[0]]
        for ply, action in enumerate(actions):
            try:
                states.append(rules.apply_action(states[-1], action))
            except rules.IllegalActionError as error:
                raise CommandError(
                    f"illegal action {action} at ply {ply}"
                ) from error
        self.states = states
        self.record = actions
        _emit("ok")

    def play(self, args: list[str]) -> None:
        action = args[0]
        try:
            self.states.append(rules.apply_action(self.states[-1], action))
        except rules.IllegalActionError as error:
            raise CommandError(f"illegal action {action}") from error
        self.record.append(action)
        _emit("ok")

    def undo(self) -> None:
        if not self.record:
            raise CommandError("nothing to undo")
        self.record.pop()
        self.states.pop()
        _emit("ok")

    def legal(self) -> None:
        _emit(" ".join(["ok", *rules.legal_actions(self.states[-1])]))

    def state(self) -> None:
        _emit(_state_line(self.states[-1], self.record))

    def go(self, args: list[str]) -> None:
        limits = _arguments(args, ("movetime", "depth", "nodes"))
        if any(limit < 0 for limit in limits.values()):
            raise CommandError("search limits must be nonnegative")
        state = self.states[-1]
        if state.is_terminal:
            raise CommandError("game over")
        self.stop_search = threading.Event()
        threading.Thread(
            target=self._search, args=(state, self.stop_search), daemon=True
        ).start()

    def _search(self, state: rules.State, stop: threading.Event) -> None:
        action, nodes = _choose(state, self.player, self.rng, stop)
        self.events.put(SearchResult(action, nodes))

    def _finish_search(self, result: SearchResult) -> None:
        _emit(f"info depth 1 nodes {result.nodes} pv {result.action}")
        _emit(f"bestmove {result.action}")
        self.stop_search = None

    def stop(self) -> None:
        _emit("ok")

    def show(self) -> None:
        for line in _board_lines(self.states[-1]):
            _emit(line)
        _emit("ok")

    def quit(self) -> None:
        pass


if __name__ == "__main__":
    ReferenceEngine().run()
