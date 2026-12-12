"""Coordinate the referee and the engine seats for one game."""

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from threading import Condition, Thread
from uuid import uuid4

from quoridor.qtp import Engine, Info, QtpError, State


class GameError(ValueError):
    """Describe a rejected game request."""


def _integer(value: object, name: str, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise GameError(f"{name} must be an integer from {lower} to {upper}")
    return value


@dataclass(frozen=True)
class Seat:
    """Configure one human or engine seat."""

    kind: str
    player: str = "search"
    movetime_ms: int = 500

    @classmethod
    def from_json(cls, data: object) -> "Seat":
        """Read a seat from a game request."""
        if not isinstance(data, dict):
            raise GameError("Each seat must be an object")
        kind = data.get("kind")
        if kind not in ("human", "engine"):
            raise GameError("Seat kind must be human or engine")
        player = data.get("player", "search")
        if player not in ("search", "greedy", "random"):
            raise GameError("Engine player must be search, greedy or random")
        movetime = _integer(
            data.get("movetime_ms", 500), "movetime_ms", 1, 60_000
        )
        return cls(kind, player, movetime)


@dataclass(frozen=True)
class Config:
    """Describe the game requested by the browser."""

    size: int
    players: int
    walls: int
    seats: tuple[Seat, ...]

    @classmethod
    def from_json(cls, data: dict) -> "Config":
        """Validate the fields used to initialize the engines."""
        size = _integer(data.get("size", 9), "size", 3, 9)
        players = data.get("players", 2)
        if type(players) is not int or players not in (2, 4):
            raise GameError("players must be 2 or 4")
        walls = _integer(
            data.get("walls", 10 if players == 2 else 5), "walls", 0, 20
        )
        seats = data.get("seats")
        if not isinstance(seats, list) or len(seats) != players:
            raise GameError("Provide one seat for each player")
        return cls(size, players, walls, tuple(map(Seat.from_json, seats)))


class Game:
    """Own a QTP referee and a background worker for engine turns."""

    def __init__(self, command: Sequence[str], config: Config):
        self.id = uuid4().hex
        self._changed = Condition()
        self._closed = False
        self._revision = 0
        self._state: State
        self._legal: list[str]
        self._human_plies: list[int] = []
        self._info: Info | None = None
        self._info_seat: int | None = None
        self._error: str | None = None
        self._seats = config.seats
        self._engines: dict[int, Engine] = {}
        self._worker = Thread(target=self._run, name="quoridor-game")
        with ExitStack() as processes:
            self._referee = self._open(processes, command, config, "random")
            self._refresh()
            for index, seat in enumerate(config.seats):
                if seat.kind == "engine":
                    self._engines[index] = self._open(
                        processes, command, config, seat.player
                    )
            self._processes = processes.pop_all()

    @staticmethod
    def _open(
        processes: ExitStack,
        command: Sequence[str],
        config: Config,
        player: str,
    ) -> Engine:
        engine = processes.enter_context(Engine(command))
        engine.set_option("player", player)
        engine.newgame(
            size=config.size, players=config.players, walls=config.walls
        )
        return engine

    def start(self) -> None:
        """Start the worker after registering the game with the server."""
        self._worker.start()

    def close(self) -> None:
        """Release all subprocesses and wait for the worker to exit."""
        with self._changed:
            self._closed = True
            self._changed.notify()
        self._processes.close()
        self._worker.join()

    def _refresh(self) -> None:
        # Publish only after both QTP readings succeed.
        state = self._referee.state()
        legal = self._referee.legal()
        self._state = state
        self._legal = legal
        self._revision += 1

    def _engine_turn(self) -> int | None:
        seat = self._state["to_move"]
        return seat if self._error is None and seat in self._engines else None

    def _snapshot(self) -> dict:
        return {
            "id": self.id,
            "state": self._state,
            "legal": self._legal,
            "record": self._state["record"] or [],
            "seats": [asdict(seat) for seat in self._seats],
            "thinking": self._engine_turn() is not None,
            "info": asdict(self._info) if self._info is not None else None,
            "info_seat": self._info_seat,
            "can_undo": bool(self._human_plies) and self._error is None,
            "error": self._error,
        }

    def snapshot(self) -> dict:
        """Read a consistent game snapshot without contacting a subprocess."""
        with self._changed:
            return self._snapshot()

    def _check_active(self) -> None:
        if self._closed:
            raise GameError("This game has been replaced")
        if self._error is not None:
            raise GameError(self._error)

    def _play(self, action: str) -> None:
        self._referee.play(action)
        self._refresh()

    def play(self, action: object) -> dict:
        """Play an action from the referee's legal list on a human turn."""
        with self._changed:
            self._check_active()
            seat = self._state["to_move"]
            if seat is None:
                raise GameError("The game is over")
            if seat in self._engines:
                raise GameError("An engine is thinking")
            if not isinstance(action, str) or action not in self._legal:
                raise GameError("That action is not legal")
            ply = self._state["ply"]
            try:
                self._play(action)
            except QtpError as error:
                self._error = str(error)
                raise
            self._human_plies.append(ply)
            self._changed.notify()
            return self._snapshot()

    def undo(self) -> dict:
        """Rewind to just before the most recent human action."""
        with self._changed:
            self._check_active()
            if not self._human_plies:
                raise GameError("There is no human move to undo")
            record = self._state["record"] or []
            try:
                self._referee.position(record[: self._human_plies[-1]])
                self._refresh()
            except QtpError as error:
                self._error = str(error)
                raise
            self._human_plies.pop()
            self._info = None
            self._info_seat = None
            self._changed.notify()
            return self._snapshot()

    def _run(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(
                    lambda: self._closed or self._engine_turn() is not None
                )
                if self._closed:
                    return
                seat = self._engine_turn()
                revision = self._revision
                record = self._state["record"] or []
                self._info = None
                self._info_seat = None
            self._search(seat, revision, record)

    def _search(self, seat: int, revision: int, record: list[str]) -> None:
        engine = self._engines[seat]

        def publish(info: Info) -> None:
            with self._changed:
                if self._closed:
                    return
                if revision == self._revision:
                    self._info = info
                    self._info_seat = seat
                    return
            # Undo invalidated this search while go was still active.
            engine.stop()

        try:
            movetime = self._seats[seat].movetime_ms
            engine.position(record)
            action = engine.go(
                movetime=movetime,
                timeout=5 + movetime / 1000,
                on_info=publish,
            )
            with self._changed:
                if self._closed or revision != self._revision:
                    return
                if action not in self._legal:
                    raise QtpError("The engine returned an illegal action")
                self._play(action)
        except QtpError as error:
            with self._changed:
                if not self._closed and revision == self._revision:
                    self._error = str(error)
