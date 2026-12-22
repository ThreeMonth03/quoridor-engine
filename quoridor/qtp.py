"""Drive Quoridor engines over the Quoridor Text Protocol."""

import math
import subprocess
import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from io import TextIOWrapper
from queue import Empty, Queue
from time import monotonic
from types import TracebackType
from typing import TypedDict


class QtpError(RuntimeError):
    """Report an engine error, transport failure, or invalid response."""


@dataclass(frozen=True, slots=True)
class Option:
    """Describe an option advertised by the engine."""

    kind: str
    default: int | str
    minimum: int | None = None
    maximum: int | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Identity:
    """Describe the engine and the options available to clients."""

    name: str
    version: str
    options: dict[str, Option]


@dataclass(frozen=True, slots=True)
class Info:
    """Represent one search progress line."""

    depth: int
    score_type: str | None = None
    score: int | None = None
    nodes: int | None = None
    nps: int | None = None
    time: int | None = None
    pv: tuple[str, ...] = ()
    multipv: int | None = None


class State(TypedDict):
    """Describe the position and history returned by the engine."""

    size: int
    players: int
    walls: int
    max_plies: int
    ply: int
    to_move: int | None
    result: str
    winner: int | None
    pawns: list[str]
    walls_left: list[int]
    distances: list[int]
    placed: list[str] | None
    record: list[str] | None


class _InfoFields(TypedDict, total=False):
    multipv: int
    score_type: str
    score: int
    nodes: int
    nps: int
    time: int
    pv: tuple[str, ...]


def _parse_option(line: str) -> tuple[str, Option]:
    match line.split(" "):
        case ["option", "name", name, "type", "string", "default", default]:
            return name, Option("string", default)
        case [
            "option",
            "name",
            name,
            "type",
            "spin",
            "default",
            default,
            "min",
            minimum,
            "max",
            maximum,
        ]:
            return name, Option(
                "spin", int(default), int(minimum), int(maximum)
            )
        case [
            "option",
            "name",
            name,
            "type",
            "combo",
            "default",
            default,
            *tail,
        ]:
            choices = tuple(tail[1::2])
            if tail[::2] == ["var"] * len(choices):
                return name, Option("combo", default, choices=choices)
    raise ValueError(line)


def _parse_identity(lines: list[str]) -> Identity:
    fields = {}
    options = {}
    for line in lines:
        if line.startswith("id "):
            _, key, value = line.split(" ", 2)
            fields[key] = value
        else:
            name, option = _parse_option(line)
            options[name] = option
    return Identity(fields["name"], fields["version"], options)


def _parse_info(line: str) -> Info:
    words = line.split(" ")
    if words[1:2] != ["depth"]:
        raise ValueError(line)
    depth = int(words[2])
    values: _InfoFields = {}
    index = 3
    for key in ("multipv", "score", "nodes", "nps", "time", "pv"):
        if words[index : index + 1] != [key]:
            continue
        if key == "pv":
            values[key] = tuple(words[index + 1 :])
            index = len(words)
        elif key == "score":
            kind = words[index + 1]
            if kind not in ("cp", "win", "loss"):
                raise ValueError(line)
            values["score_type"] = kind
            values[key] = int(words[index + 2])
            index += 3
        else:
            values[key] = int(words[index + 1])
            index += 2
    if index != len(words) or values.get("multipv", 1) < 1:
        raise ValueError(line)
    return Info(depth, **values)


def _parse_state(payload: str) -> State:
    fields = dict(word.split("=", 1) for word in payload.split(" "))
    if tuple(fields) != tuple(State.__annotations__):
        raise ValueError(payload)
    return State(
        size=int(fields["size"]),
        players=int(fields["players"]),
        walls=int(fields["walls"]),
        max_plies=int(fields["max_plies"]),
        ply=int(fields["ply"]),
        to_move=None if fields["to_move"] == "-" else int(fields["to_move"]),
        result=fields["result"],
        winner=None if fields["winner"] == "-" else int(fields["winner"]),
        pawns=fields["pawns"].split(","),
        walls_left=list(map(int, fields["walls_left"].split(","))),
        distances=list(map(int, fields["distances"].split(","))),
        placed=None
        if fields["placed"] == "-"
        else fields["placed"].split(","),
        record=None
        if fields["record"] == "-"
        else fields["record"].split(","),
    )


def _word(value: str | int) -> str:
    word = str(value)
    if not word or any(not "!" <= char <= "~" for char in word):
        raise QtpError("QTP arguments must be single printable ASCII words")
    return word


def _parameters(command: str, **values: int | None) -> str:
    return " ".join(
        [
            command,
            *(
                f"{key}={_word(value)}"
                for key, value in values.items()
                if value is not None
            ),
        ]
    )


class Engine:
    """Start and handshake with an engine, then exchange QTP commands.

    Commands are serialized. Another thread or the search callback can call
    stop() while go() is reading search progress. Use a context manager or
    call close() to release the subprocess.
    """

    def __init__(self, command: Sequence[str], *, timeout: float = 5.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be positive and finite")
        if isinstance(command, (str, bytes)) or not command:
            raise QtpError("Engine command must be a nonempty argument list")
        self._timeout = timeout
        self._responses: Queue[str | QtpError | None] = Queue()
        self._writes: Queue[tuple[str, Queue[Exception | None]] | None] = (
            Queue()
        )
        self._command_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._searching = False
        self._stop_sent = False
        self._broken = False
        self._closed = False
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                encoding="ascii",
                bufsize=1,
            )
        except (OSError, ValueError) as error:
            raise QtpError(f"Could not start engine: {error}") from error
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._writer = threading.Thread(target=self._write_stdin, daemon=True)
        self._reader.start()
        self._writer.start()
        try:
            self.identity = self.qtp()
        except BaseException:
            # Release the subprocess even if the handshake is interrupted.
            self.close()
            raise

    def __enter__(self) -> "Engine":
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
        /,
    ) -> None:
        self.close()

    def _read_stdout(self) -> None:
        stdout = self._process.stdout
        assert isinstance(stdout, TextIOWrapper)
        try:
            with stdout:
                stdout.reconfigure(newline="\n")
                for line in stdout:
                    self._responses.put(line)
        except UnicodeError:
            self._responses.put(QtpError("Engine sent invalid ASCII"))
        except OSError as error:
            self._responses.put(
                QtpError(f"Could not read engine output: {error}")
            )
        finally:
            self._responses.put(None)

    def _write_stdin(self) -> None:
        stdin = self._process.stdin
        assert stdin is not None
        with suppress(BrokenPipeError), stdin:
            while request := self._writes.get():
                line, done = request
                try:
                    stdin.write(line + "\n")
                    stdin.flush()
                except (OSError, ValueError) as error:
                    done.put(error)
                else:
                    done.put(None)

    def _send(self, command: str, deadline: float | None = None) -> None:
        # The engine may stop reading partway through a long position line.
        # Keep a blocked pipe write off the command thread.
        deadline = (
            monotonic() + self._timeout if deadline is None else deadline
        )
        done: Queue[Exception | None] = Queue()
        name = command.partition(" ")[0]
        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise Empty
            self._writes.put((command, done))
            failure = done.get(timeout=remaining)
        except Empty as error:
            self._broken = True
            raise QtpError(f"Timed out sending {name!r} to engine") from error
        if failure is not None:
            self._broken = True
            raise QtpError(f"Could not write {name!r} to engine") from failure

    def _check_open(self) -> None:
        if self._closed or self._broken:
            raise QtpError("Engine connection is closed or unusable")

    def _read(self, command: str, deadline: float) -> str:
        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise Empty
            line = self._responses.get(timeout=remaining)
        except Empty as error:
            self._broken = True
            raise QtpError(f"Timed out waiting for {command!r}") from error
        if line is None:
            self._broken = True
            raise QtpError(
                f"Engine exited or closed stdout during {command!r}"
            )
        if isinstance(line, QtpError):
            self._broken = True
            raise line
        if not line.endswith("\n") or any(
            not " " <= char <= "~" for char in line[:-1]
        ):
            self._broken = True
            raise QtpError(f"Invalid engine response: {line!r}")
        line = line[:-1]
        if line.startswith("error "):
            raise QtpError(line[6:])
        return line

    def _request(
        self, command: str, prefixes: tuple[str, ...] = ()
    ) -> tuple[str, list[str]]:
        with self._command_lock:
            deadline = monotonic() + self._timeout
            self._start(command, deadline)
            data = []
            while True:
                line = self._read(command, deadline)
                if line == "ok" or line.startswith("ok "):
                    return line[3:], data
                if not line.startswith(prefixes):
                    self._broken = True
                    raise QtpError(
                        f"Unexpected response to {command!r}: {line!r}"
                    )
                data.append(line)

    def _start(
        self, command: str, deadline: float, *, search: bool = False
    ) -> None:
        with self._write_lock:
            self._check_open()
            self._send(command, deadline)
            self._searching = search
            self._stop_sent = False

    def qtp(self) -> Identity:
        """Request the engine identity and option declarations."""
        _, data = self._request("qtp", ("id ", "option "))
        try:
            return _parse_identity(data)
        except (KeyError, ValueError) as error:
            raise QtpError("Invalid QTP handshake") from error

    def newgame(
        self,
        *,
        size: int | None = None,
        players: int | None = None,
        walls: int | None = None,
        max_plies: int | None = None,
    ) -> None:
        """Start a game, using protocol defaults for omitted fields."""
        self._request(
            _parameters(
                "newgame",
                size=size,
                players=players,
                walls=walls,
                max_plies=max_plies,
            )
        )

    def set_option(self, name: str, value: str | int) -> None:
        """Set an engine option advertised by the handshake."""
        self._request(f"setoption {_word(name)}={_word(value)}")

    def position(self, actions: Sequence[str] = ()) -> None:
        """Replace the current history with actions from the start."""
        self._request(" ".join(["position", *map(_word, actions)]))

    def play(self, action: str) -> None:
        """Apply one action to the current position."""
        self._request(f"play {_word(action)}")

    def undo(self) -> None:
        """Take back the last action."""
        self._request("undo")

    def legal(self) -> list[str]:
        """Return legal actions in notation order."""
        payload, _ = self._request("legal")
        return payload.split(" ") if payload else []

    def state(self) -> State:
        """Read the current position and history as typed fields."""
        payload, _ = self._request("state")
        try:
            return _parse_state(payload)
        except ValueError as error:
            raise QtpError(f"Invalid state payload: {payload!r}") from error

    def go(
        self,
        *,
        movetime: int | None = None,
        depth: int | None = None,
        nodes: int | None = None,
        on_info: Callable[[Info], None] | None = None,
        on_variation: Callable[[Info], None] | None = None,
        timeout: float | None = None,
    ) -> str:
        """Search and return a move, without applying it to the position.

        Report the first line of each update to on_info and any alternative
        lines to on_variation.
        """
        command = _parameters(
            "go", movetime=movetime, depth=depth, nodes=nodes
        )
        limit = self._timeout if timeout is None else timeout
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Timeout must be positive and finite")
        with self._command_lock:
            deadline = monotonic() + limit
            self._start(command, deadline, search=True)
            try:
                return self._search_result(
                    command, deadline, on_info, on_variation
                )
            finally:
                self._finish_search()

    def _search_result(
        self,
        command: str,
        deadline: float,
        on_info: Callable[[Info], None] | None,
        on_variation: Callable[[Info], None] | None = None,
    ) -> str:
        while True:
            line = self._read(command, deadline)
            match line.split(" "):
                case ["bestmove", action] if action:
                    return action
                case ["info", *_]:
                    self._dispatch_info(line, on_info, on_variation)
                case _:
                    self._broken = True
                    raise QtpError(f"Unexpected search response: {line!r}")

    def _dispatch_info(
        self,
        line: str,
        on_info: Callable[[Info], None] | None,
        on_variation: Callable[[Info], None] | None,
    ) -> None:
        try:
            info = _parse_info(line)
        except (IndexError, ValueError) as error:
            self._broken = True
            raise QtpError(f"Invalid search info: {line!r}") from error
        callback = on_variation if (info.multipv or 1) > 1 else on_info
        if callback is not None:
            try:
                callback(info)
            except BaseException:
                # A stopped reader can leave responses queued.
                self._broken = True
                raise

    def _finish_search(self) -> None:
        deadline = monotonic() + self._timeout
        with self._write_lock:
            self._searching = False
            if self._closed or self._broken or not self._stop_sent:
                return
            # An engine may finish before it receives stop. A state response
            # identifies the end of the exchange even if idle stop wrote ok.
            self._send("state", deadline)
        line = self._read("state after stop", deadline)
        if line == "ok":
            line = self._read("state after stop", deadline)
        if not line.startswith("ok size="):
            self._broken = True
            raise QtpError(f"Unexpected response after stop: {line!r}")

    def stop(self) -> None:
        """Interrupt an active search, or acknowledge an idle stop."""
        with self._write_lock:
            self._check_open()
            if self._searching:
                if not self._stop_sent:
                    self._send("stop")
                    self._stop_sent = True
                return
        self._request("stop")

    def show(self) -> list[str]:
        """Return the engine's board display without protocol prefixes."""
        _, data = self._request("show", ("#",))
        return [line[1:].removeprefix(" ") for line in data]

    def quit(self) -> None:
        """Ask the engine to quit and release the subprocess."""
        self.close()

    def close(self) -> None:
        """Shut down the engine, killing it if it misses the deadline."""
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            deadline = monotonic() + self._timeout
            with suppress(QtpError):
                self._send("quit", deadline)
            self._writes.put(None)
        try:
            self._process.wait(timeout=max(0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._reader.join(timeout=self._timeout)
        self._writer.join(timeout=self._timeout)
