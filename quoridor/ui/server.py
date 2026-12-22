"""Serve the local board and its JSON API.

GET /api/options lists the available engine_players, including network
when a checkpoint was configured at startup.

POST /api/games accepts size, players, walls, and one seats entry per
player. Each entry has a kind (human or engine), and an engine can specify
player (search, greedy, random or network) and movetime_ms (1 through 60000).
Creation replaces the server's current game after successful setup.

GET /api/games/<id> reads the game. POST /api/games/<id>/actions accepts
an action in QTP notation. POST /api/games/<id>/undo accepts an empty JSON
object and returns to the turn before the latest human action.

Each successful API response contains id, QTP state, legal actions,
record, seats, thinking, latest search info and its seat (or null),
can_undo, and error (or null). Failed requests return an error message.

The analysis list holds completed positions in ply order (ply 0 is the
initial position). Entries contain ply, seat, depth, score_type, score,
action (bestmove), pv, and win_probability (an array in seat order, or
null if unscored). The candidates list holds up to three entries with
action, pv, and win_probability. The terminal position has null search
fields, empty pv and candidates lists, and known win probabilities.
analysis_pending signals unfinished
positions, and analysis_error is null unless the analyzer failed.
"""

import json
import re
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from quoridor.qtp import QtpError
from quoridor.ui.game import BASE_ENGINE_PLAYERS, Config, Game, GameError
from quoridor.ui.probability import (
    DEFAULT_ANALYSIS_THREADS,
    DEFAULT_ANALYSIS_TIME_MS,
)

_STATIC_DIR = Path(__file__).with_name("static")
_STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/analysis.mjs": ("analysis.mjs", "text/javascript"),
    "/board.mjs": ("board.mjs", "text/javascript"),
    "/dom.mjs": ("dom.mjs", "text/javascript"),
    "/game.mjs": ("game.mjs", "text/javascript"),
    "/replay.mjs": ("replay.mjs", "text/javascript"),
    "/setup.mjs": ("setup.mjs", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
_GAME_PATH = re.compile(r"/api/games/([a-f0-9]{32})(/actions|/undo)?")


class GameServer(ThreadingHTTPServer):
    """Serve the UI and own the active game."""

    daemon_threads = False

    def __init__(
        self,
        address: tuple[str, int],
        command: Sequence[str],
        *,
        bind_and_activate: bool = True,
        network_command: Sequence[str] | None = None,
        analysis_time_ms: int = DEFAULT_ANALYSIS_TIME_MS,
        analysis_threads: int = DEFAULT_ANALYSIS_THREADS,
    ):
        self._command = tuple(command)
        self._network_command = (
            tuple(network_command) if network_command is not None else None
        )
        self._analysis_time_ms = analysis_time_ms
        self._analysis_threads = analysis_threads
        self._game: Game | None = None
        self._lock = Lock()
        super().__init__(address, Handler, bind_and_activate)

    @property
    def engine_players(self) -> tuple[str, ...]:
        """List the engine players available for game setup."""
        if self._network_command is not None:
            return (*BASE_ENGINE_PLAYERS, "network")
        return BASE_ENGINE_PLAYERS

    def new_game(self, config: Config) -> dict:
        """Replace the active game after its subprocesses are ready."""
        game = Game(
            self._command,
            config,
            network_command=self._network_command,
            analysis_time_ms=self._analysis_time_ms,
            analysis_threads=self._analysis_threads,
        )
        with self._lock:
            if self._game is not None:
                self._game.close()
            self._game = game
            game.start()
        return game.snapshot()

    def game(self, game_id: str) -> Game | None:
        """Find the active game by ID."""
        with self._lock:
            if self._game is not None and self._game.id == game_id:
                return self._game
        return None

    def server_close(self) -> None:
        """Drain request handlers and release the active game."""
        super().server_close()
        if self._game is not None:
            self._game.close()
            self._game = None


class Handler(BaseHTTPRequestHandler):
    """Dispatch HTTP requests to static files or the game API."""

    timeout = 5

    @property
    def _game_server(self) -> GameServer:
        assert isinstance(self.server, GameServer)
        return self.server

    def log_request(self, code="-", size="-") -> None:
        """Keep frequent polling requests out of the server log."""

    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        if path == "/api/options":
            self._json(
                HTTPStatus.OK,
                {"engine_players": self._game_server.engine_players},
            )
            return
        if path in _STATIC_FILES:
            filename, content_type = _STATIC_FILES[path]
            self._send(
                HTTPStatus.OK,
                (_STATIC_DIR / filename).read_bytes(),
                f"{content_type}; charset=utf-8",
            )
            return
        match = _GAME_PATH.fullmatch(path)
        if match and match[2] is None:
            game = self._game_server.game(match[1])
            if game is not None:
                self._json(HTTPStatus.OK, game.snapshot())
                return
        self._error(HTTPStatus.NOT_FOUND, "Game or resource not found")

    def do_POST(self) -> None:
        path = self.path.partition("?")[0]
        try:
            if path == "/api/games":
                config = Config.from_json(self._read_json())
                self._json(
                    HTTPStatus.CREATED, self._game_server.new_game(config)
                )
                return
            match = _GAME_PATH.fullmatch(path)
            action = match[2] if match else None
            game = (
                self._game_server.game(match[1]) if match and action else None
            )
            if game is None:
                self._error(HTTPStatus.NOT_FOUND, "Game or resource not found")
                return
            data = self._read_json()
            snapshot = (
                game.play(data.get("action"))
                if action == "/actions"
                else game.undo()
            )
            self._json(HTTPStatus.OK, snapshot)
        except GameError as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except QtpError as error:
            self._error(HTTPStatus.BAD_GATEWAY, str(error))

    def _read_json(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise GameError("Expected application/json")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
        except (TimeoutError, ValueError) as error:
            raise GameError("Expected a valid JSON request body") from error
        if not isinstance(payload, dict):
            raise GameError("Expected a JSON object")
        return payload

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json(status, {"error": message})

    def _json(self, status: HTTPStatus, payload: dict) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("ascii")
        self._send(status, data, "application/json")

    def _send(
        self, status: HTTPStatus, data: bytes, content_type: str
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
