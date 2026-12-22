"""Coordinate the referee and the engine seats for one game."""

from collections.abc import Sequence
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass, field
from threading import Condition, Thread
from uuid import uuid4

from quoridor.qtp import Engine, Info, QtpError, State
from quoridor.ui.probability import (
    ANALYSIS_HASH_MB,
    DEFAULT_ANALYSIS_THREADS,
    DEFAULT_ANALYSIS_TIME_MS,
    seat_probabilities,
)

BASE_ENGINE_PLAYERS = ("search", "greedy", "random")
ANALYSIS_LINES = 3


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
        if player not in (*BASE_ENGINE_PLAYERS, "network"):
            raise GameError("Unknown engine player")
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


@dataclass(frozen=True)
class Candidate:
    """Describe one move and its principal variation."""

    action: str
    pv: tuple[str, ...]
    win_probability: list[float] | None

    @classmethod
    def from_info(
        cls,
        action: str,
        info: Info | None,
        players: int,
        seat: int,
        *,
        network: bool,
    ) -> "Candidate":
        """Use the returned move when a search has no matching PV."""
        pv = (
            info.pv
            if info is not None and info.pv[:1] == (action,)
            else (action,)
        )
        probabilities = (
            seat_probabilities(players, seat, info, network=network)
            if info is not None
            else None
        )
        return cls(action, pv, probabilities)


@dataclass(frozen=True)
class Analysis:
    """Record a search or a known result at one position in the game."""

    ply: int
    seat: int | None = None
    depth: int | None = None
    score_type: str | None = None
    score: int | None = None
    action: str | None = None
    pv: tuple[str, ...] = ()
    win_probability: list[float] | None = None
    candidates: list[Candidate] = field(default_factory=list)

    @classmethod
    def from_search(
        cls,
        ply: int,
        players: int,
        action: str,
        lines: list[Info],
        *,
        network: bool,
    ) -> "Analysis":
        """Record the chosen action and the latest search information."""
        seat = ply % players
        info = lines[0] if lines else None
        if info is not None and info.pv and info.pv[0] != action:
            info = None
        best = Candidate.from_info(
            action, info, players, seat, network=network
        )
        candidates = [best]
        seen = {action}
        if info is not None and info.multipv == 1 and info.pv:
            for line in lines[1:ANALYSIS_LINES]:
                if line.pv and line.pv[0] not in seen:
                    seen.add(line.pv[0])
                    candidates.append(
                        Candidate.from_info(
                            line.pv[0], line, players, seat, network=network
                        )
                    )
        return cls(
            ply,
            seat=seat,
            depth=info.depth if info else None,
            score_type=info.score_type if info else None,
            score=info.score if info else None,
            action=action,
            pv=best.pv,
            win_probability=best.win_probability,
            candidates=candidates,
        )


class Game:
    """Own the QTP processes and serialize searches in one worker."""

    def __init__(
        self,
        command: Sequence[str],
        config: Config,
        *,
        network_command: Sequence[str] | None = None,
        analysis_time_ms: int = DEFAULT_ANALYSIS_TIME_MS,
        analysis_threads: int = DEFAULT_ANALYSIS_THREADS,
    ):
        if network_command is None and any(
            seat.player == "network" for seat in config.seats
        ):
            raise GameError("Network seats require --network")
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
        self._analysis: list[Analysis] = []
        self._analysis_engine: Engine | None = None
        self._analysis_error: str | None = None
        self._analysis_epoch = 0
        self._analysis_searching = False
        self._analysis_time_ms = analysis_time_ms
        self._seats = config.seats
        self._engines: dict[int, Engine] = {}
        self._worker = Thread(target=self._run, name="quoridor-game")
        with ExitStack() as processes:
            self._referee = self._open(processes, command, config, "random")
            self._refresh()
            for index, seat in enumerate(config.seats):
                if seat.kind == "engine":
                    self._engines[index] = self._open(
                        processes,
                        command,
                        config,
                        seat.player,
                        network_command=network_command,
                    )
            if analysis_time_ms:
                analyzer = self._open(processes, command, config, "search")
                options = analyzer.qtp().options
                for name, value in (
                    ("threads", analysis_threads),
                    ("hash", ANALYSIS_HASH_MB),
                    ("multipv", ANALYSIS_LINES),
                ):
                    if name in options:
                        option = options[name]
                        analyzer.set_option(
                            name,
                            max(
                                option.minimum or 1,
                                min(value, option.maximum or value),
                            ),
                        )
                self._analysis_engine = analyzer
            self._processes = processes.pop_all()

    @staticmethod
    def _open(
        processes: ExitStack,
        command: Sequence[str],
        config: Config,
        player: str,
        *,
        network_command: Sequence[str] | None = None,
    ) -> Engine:
        network = player == "network"
        try:
            if network:
                assert network_command is not None
                engine = processes.enter_context(
                    Engine(network_command, timeout=30)
                )
            else:
                engine = processes.enter_context(Engine(command))
                engine.set_option("player", player)
            engine.newgame(
                size=config.size, players=config.players, walls=config.walls
            )
        except QtpError as error:
            if network:
                raise QtpError(
                    f"Network engine could not set up the game: {error}"
                ) from error
            raise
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

    def _analysis_pending(self) -> bool:
        return (
            self._analysis_engine is not None
            and self._analysis_error is None
            and self._error is None
            and len(self._analysis) <= self._state["ply"]
        )

    def _interrupt_analysis(self) -> None:
        # Only stop after an info callback confirms that go has started.
        if self._analysis_searching:
            assert self._analysis_engine is not None
            with suppress(QtpError):
                self._analysis_engine.stop()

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
            "analysis": [asdict(entry) for entry in self._analysis],
            "analysis_pending": self._analysis_pending(),
            "analysis_error": self._analysis_error,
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
            if self._engine_turn() is not None:
                self._interrupt_analysis()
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
            del self._analysis[self._state["ply"] + 1 :]
            self._analysis_epoch += 1
            self._interrupt_analysis()
            self._info = None
            self._info_seat = None
            self._changed.notify()
            return self._snapshot()

    def _run(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(
                    lambda: (
                        self._closed
                        or self._engine_turn() is not None
                        or self._analysis_pending()
                    )
                )
                if self._closed:
                    return
                seat = self._engine_turn()
                revision = self._revision
                record = self._state["record"] or []
                ply = len(self._analysis)
                epoch = self._analysis_epoch
                if seat is None:
                    if (
                        ply == self._state["ply"]
                        and self._state["to_move"] is None
                    ):
                        self._analysis.append(
                            Analysis(
                                ply,
                                win_probability=[
                                    float(index == self._state["winner"])
                                    for index in range(len(self._seats))
                                ],
                            )
                        )
                        continue
                else:
                    self._info = None
                    self._info_seat = None
            if seat is None:
                self._analyse(ply, epoch, record[:ply])
            else:
                self._search(seat, revision, record)

    def _analyse(self, ply: int, epoch: int, record: list[str]) -> None:
        engine = self._analysis_engine
        assert engine is not None
        players = len(self._seats)
        lines: list[Info] = []

        def publish(info: Info) -> None:
            with self._changed:
                lines[:] = [info]
                self._analysis_searching = True
                if not self._closed and self._analysis_obsolete(epoch):
                    self._interrupt_analysis()

        def alternate(info: Info) -> None:
            if (
                lines
                and lines[0].multipv == 1
                and lines[0].depth == info.depth
                and info.multipv == len(lines) + 1 <= ANALYSIS_LINES
            ):
                lines.append(info)

        try:
            engine.position(record)
            with self._changed:
                if self._closed or self._analysis_obsolete(epoch):
                    return
            movetime = self._analysis_time_ms
            action = engine.go(
                movetime=movetime,
                timeout=5 + movetime / 1000,
                on_info=publish,
                on_variation=alternate,
            )
            with self._changed:
                if not self._closed and not self._analysis_obsolete(epoch):
                    self._analysis.append(
                        Analysis.from_search(
                            ply,
                            players,
                            action,
                            lines,
                            network=engine.identity.name == "quoridor-nn",
                        )
                    )
        except QtpError as error:
            with self._changed:
                self._analysis_error = str(error)
        finally:
            with self._changed:
                self._analysis_searching = False

    def _analysis_obsolete(self, epoch: int) -> bool:
        return (
            epoch != self._analysis_epoch
            or self._engine_turn() is not None
            or self._error is not None
        )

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
