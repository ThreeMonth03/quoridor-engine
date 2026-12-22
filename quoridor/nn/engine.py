"""Serve a trained Quoridor network over QTP."""

from __future__ import annotations

import argparse
import random
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from pickle import UnpicklingError
from threading import Condition, Thread

import torch

from quoridor import _core
from quoridor.nn.config import InferenceConfig
from quoridor.nn.inference import Evaluate, Evaluator, resolve_device

DEFAULT_SIMULATIONS = 800
MAX_BATCH_SIZE = 64
BATCH_BUCKETS = (1, 2, 4, 8, 16, 32, MAX_BATCH_SIZE)
MAX_INT = 2**31 - 1
MAX_MULTIPV = 5
PLAYERS = ("search", "greedy", "random")
GAME_BOUNDS = {
    "size": (3, 9),
    "players": (2, 4),
    "walls": (0, 20),
    "max_plies": (0, MAX_INT),
}
SEARCH_BOUNDS = {
    "nodes": (1, MAX_INT - 1),
    "movetime": (1, MAX_INT),
    "depth": (1, MAX_INT),
}


def _option(argument: str) -> tuple[str, str]:
    name, _, value = argument.partition("=")
    if not name or not value:
        raise ValueError("expected key=value")
    return name, value


def _number(name: str, value: str, minimum: int, maximum: int) -> int:
    if not value.isdecimal():
        raise ValueError(f"invalid {name}")
    number = int(value)
    if not minimum <= number <= maximum:
        raise ValueError(f"invalid {name}")
    return number


def _parameters(
    args: list[str], bounds: dict[str, tuple[int, int]]
) -> dict[str, int]:
    values = {}
    for argument in args:
        name, value = _option(argument)
        if name not in bounds:
            raise ValueError(f"unknown parameter {name}")
        if name in values:
            raise ValueError(f"duplicate {name}")
        values[name] = _number(name, value, *bounds[name])
    return values


def _require_count(args: list[str], count: int, name: str) -> None:
    if len(args) != count:
        raise ValueError(f"bad arguments for {name}")


def _successor(
    state: _core.GameState, action: str, ply: int | None = None
) -> _core.GameState:
    child = state.copy()
    try:
        child.apply(action)
    except ValueError:
        at_ply = "" if ply is None else f" at ply {ply}"
        raise ValueError(f"illegal action {action}{at_ply}") from None
    return child


def _greedy(state: _core.GameState, legal: list[str]) -> list[str]:
    seat = state.current_player
    distances = {
        action: _successor(state, action).distance_to_goal(seat)
        for action in legal
        if len(action) == 2
    }
    if not distances:
        return legal
    shortest = min(distances.values())
    return [
        action
        for action, distance in distances.items()
        if distance == shortest
    ]


def _emit(line: str) -> None:
    print(line, flush=True)


def _report(info: _core._SearchProgress, seat: int, players: int) -> None:
    lines = info.get("lines")
    if lines is None:
        _report_line(info, info["pv"], float(info["value"][seat]), players)
        return
    for rank, line in enumerate(lines, 1):
        values = line["value"]
        value = None if values is None else float(values[seat])
        _report_line(info, line["pv"], value, players, rank)


def _report_line(
    info: _core._SearchProgress,
    pv: list[str],
    value: float | None,
    players: int,
    rank: int | None = None,
) -> None:
    line = f"info depth {info['depth']}"
    if rank is not None:
        line += f" multipv {rank}"
    # Four-player values are outcome shares, so even chances are worth 1/4.
    if value is not None:
        neutral = 0.25 if players == 4 else 0.0
        line += f" score cp {round(100 * (value - neutral))}"
    line += f" nodes {info['visits']} time {info['time_ms']}"
    if pv:
        line += " pv " + " ".join(pv)
    _emit(line)


@dataclass
class _SearchRequest:
    stop: _core.SearchStop = field(default_factory=_core.SearchStop)
    produced_move: bool = False


class _Session:
    def __init__(
        self,
        evaluate: Evaluate,
        name: str,
        validate_game: Callable[[int, int], None] | None,
    ) -> None:
        self.evaluate = evaluate
        self.name = name
        self.validate_game = validate_game
        self.game = {"size": 9, "players": 2, "walls": 10, "max_plies": 0}
        self.state = _core.GameState(**self.game)
        self.history: list[tuple[str, _core.GameState]] = []
        self.player = "search"
        self.rng = random.Random(0)
        self.simulations = DEFAULT_SIMULATIONS
        self.multipv = 1
        self.ready = Condition()
        self.commands: deque[tuple[str, _SearchRequest | None]] = deque()
        self.searches: deque[_SearchRequest] = deque()
        self.input_finished = False

    def _read_commands(self) -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.removesuffix("\n")
                if not line:
                    continue
                with self.ready:
                    request = self._queue_search(line)
                    self.commands.append((line, request))
                    self.ready.notify()
                if line == "quit":
                    break
        finally:
            with self.ready:
                self.input_finished = True
                self.ready.notify()

    def _queue_search(self, line: str) -> _SearchRequest | None:
        if line == "stop" and self.searches:
            request = self.searches[0]
            request.stop.set()
            return request
        if line == "quit":
            for request in self.searches:
                request.stop.set()
        if line.partition(" ")[0] == "go":
            request = _SearchRequest()
            self.searches.append(request)
            return request
        return None

    def run(self) -> None:
        """Read commands during search and write responses in command order."""
        Thread(target=self._read_commands, daemon=True).start()
        while True:
            with self.ready:
                self.ready.wait_for(
                    lambda: self.commands or self.input_finished
                )
                if not self.commands:
                    return
                line, request = self.commands.popleft()
            try:
                response = self._execute(line, request)
            except ValueError as error:
                response = f"error {error}"

            if request is not None and line != "stop":
                # Keep the request cancellable until its final line is sent.
                assert response is not None
                with self.ready:
                    request.produced_move = response.startswith("bestmove ")
                    _emit(response)
                    self.searches.popleft()
            elif response is not None:
                _emit(response)
            if line == "quit":
                return

    def _execute(
        self, line: str, request: _SearchRequest | None
    ) -> str | None:
        if not line.isascii() or not line.isprintable():
            raise ValueError("expected printable ASCII")
        name, *args = line.split(" ")
        if not name or "" in args:
            raise ValueError("expected single spaces between words")
        if name == "go":
            assert request is not None
            return self._go(args, request.stop)
        if name == "stop":
            _require_count(args, 0, name)
            return None if request and request.produced_move else "ok"

        with_args = {
            "newgame": self._newgame,
            "setoption": self._setoption,
            "position": self._position,
            "play": self._play,
        }
        if name in with_args:
            with_args[name](args)
            return "ok"
        without_args = {
            "qtp": self._handshake,
            "undo": self._undo,
            "legal": self._legal,
            "state": self._state_line,
            "show": self._show,
            "quit": lambda: None,
        }
        if name not in without_args:
            raise ValueError(f"unknown command {name}")
        _require_count(args, 0, name)
        return without_args[name]() or "ok"

    def _handshake(self) -> None:
        _emit(f"id name {self.name}")
        _emit("id version 0.1.0")
        _emit(
            "option name player type combo default search var "
            + " var ".join(PLAYERS)
        )
        _emit(f"option name seed type spin default 0 min 0 max {MAX_INT}")
        _emit(
            f"option name simulations type spin default {DEFAULT_SIMULATIONS}"
            f" min 1 max {MAX_INT - 1}"
        )
        _emit(
            f"option name multipv type spin default 1 min 1 max {MAX_MULTIPV}"
        )

    def _newgame(self, args: list[str]) -> None:
        config = _parameters(args, GAME_BOUNDS)
        config.setdefault("size", 9)
        config.setdefault("players", 2)
        config.setdefault("walls", 5 if config["players"] == 4 else 10)
        config.setdefault("max_plies", 0)
        if self.validate_game is not None:
            self.validate_game(config["size"], config["players"])
        self.state = _core.GameState(**config)
        self.game = config
        self.history.clear()

    def _setoption(self, args: list[str]) -> None:
        _require_count(args, 1, "setoption")
        name, value = _option(args[0])
        if name == "player":
            if value not in PLAYERS:
                raise ValueError("invalid player")
            self.player = value
        elif name == "seed":
            self.rng.seed(_number(name, value, 0, MAX_INT))
        elif name == "simulations":
            self.simulations = _number(name, value, *SEARCH_BOUNDS["nodes"])
        elif name == "multipv":
            self.multipv = _number(name, value, 1, MAX_MULTIPV)
        else:
            raise ValueError(f"unknown option {name}")

    def _position(self, actions: list[str]) -> None:
        state = _core.GameState(**self.game)
        history = []
        for ply, action in enumerate(actions):
            history.append((action, state))
            state = _successor(state, action, ply)
        self.state, self.history = state, history

    def _play(self, args: list[str]) -> None:
        _require_count(args, 1, "play")
        action = args[0]
        child = _successor(self.state, action)
        self.history.append((action, self.state))
        self.state = child

    def _undo(self) -> None:
        if not self.history:
            raise ValueError("nothing to undo")
        _, self.state = self.history.pop()

    def _legal(self) -> str:
        return " ".join(["ok", *self.state.legal_actions()])

    def _placed(self) -> list[str]:
        return [action for action, _ in self.history if action[-1] in "hv"]

    def _state_line(self) -> str:
        state = self.state
        winner = state.winner
        distances = [
            state.distance_to_goal(seat)
            for seat in range(self.game["players"])
        ]
        fields = {
            **{name: self.game[name] for name in GAME_BOUNDS},
            "ply": state.ply,
            "to_move": "-" if state.is_terminal else state.current_player,
            "result": ("draw" if winner is None else "win")
            if state.is_terminal
            else "ongoing",
            "winner": "-" if winner is None else winner,
            "pawns": ",".join(state.pawns),
            "walls_left": ",".join(map(str, state.walls_left)),
            "distances": ",".join(map(str, distances)),
            "placed": ",".join(self._placed()) or "-",
            "record": ",".join(action for action, _ in self.history) or "-",
        }
        return "ok " + " ".join(
            f"{name}={value}" for name, value in fields.items()
        )

    def _show(self) -> None:
        pawns = {
            square: str(seat) for seat, square in enumerate(self.state.pawns)
        }
        size = self.game["size"]
        columns = [chr(ord("a") + column) for column in range(size)]
        for row in range(size, 0, -1):
            squares = " ".join(
                pawns.get(f"{column}{row}", ".") for column in columns
            )
            _emit(f"# {row} {squares}")
        _emit("#   " + " ".join(columns))
        _emit("# walls " + (" ".join(self._placed()) or "-"))

    def _go(self, args: list[str], stop: _core.SearchStop) -> str:
        limits = _parameters(args, SEARCH_BOUNDS)
        state = self.state
        if state.is_terminal:
            raise ValueError("game over")
        if self.player != "search":
            legal = state.legal_actions()
            if self.player == "greedy":
                legal = _greedy(state, legal)
            return f"bestmove {self.rng.choice(legal)}"

        seat = state.current_player
        players = self.game["players"]

        def progress(info: _core._SearchProgress) -> None:
            _report(info, seat, players)

        try:
            move, _, _, _ = _core.search(
                state,
                self.evaluate,
                simulations=limits.get("nodes")
                if limits
                else self.simulations,
                time_ms=limits.get("movetime"),
                depth=limits.get("depth"),
                batch_size=MAX_BATCH_SIZE,
                stop=stop,
                on_progress=progress,
                virtual_loss=0.3,
                collision_limit=8,
                batch_visit_divisor=32,
                lines=self.multipv if self.multipv > 1 else 0,
            )
        except RuntimeError as error:
            print(error, file=sys.stderr, flush=True)
            raise ValueError("search failed") from None
        return f"bestmove {move}"


def serve(
    evaluate: Evaluate,
    *,
    name: str = "quoridor-nn",
    validate_game: Callable[[int, int], None] | None = None,
) -> None:
    """Serve an evaluator with native search over QTP."""
    _Session(evaluate, name, validate_game).run()


def main() -> None:
    """Load a checkpoint and serve QTP on standard input and output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--compile", action="store_true", help="Compile CUDA inference"
    )
    args = parser.parse_args()
    try:
        device = resolve_device(args.device)
        checkpoint = torch.load(
            args.checkpoint, map_location="cpu", weights_only=True
        )
        evaluate = Evaluator.from_checkpoint(
            checkpoint,
            device,
            InferenceConfig(compile=args.compile, batch_buckets=BATCH_BUCKETS),
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        EOFError,
        UnpicklingError,
    ) as error:
        parser.error(str(error))
    serve(evaluate)


if __name__ == "__main__":
    main()
