"""Play complete games through HTTP using the reference QTP engine."""

import errno
import json
import os
import socket
import sys
from collections.abc import Callable
from contextlib import closing
from http.client import HTTPConnection
from threading import Event, Thread
from time import monotonic, sleep

import pytest

from quoridor.qtp import Engine
from quoridor.ui.server import GameServer

_COMMAND = (sys.executable, "-m", "quoridor.reference.engine")
_HUMAN = {"kind": "human"}
_GREEDY = {"kind": "engine", "player": "greedy", "movetime_ms": 20}


class _PipeServer(GameServer):
    address_family = socket.AF_UNIX


class _PipeEndpoint:
    def __init__(self, read_fd: int, write_fd: int):
        self.reader = os.fdopen(read_fd, "rb", buffering=0)
        self.writer = os.fdopen(write_fd, "wb", buffering=0)

    def settimeout(self, timeout: float) -> None:
        pass

    def makefile(self, mode: str, buffering: int = -1):
        endpoint = self.reader if "r" in mode else self.writer
        return os.fdopen(os.dup(endpoint.fileno()), mode, buffering)

    def sendall(self, data: bytes) -> None:
        pending = memoryview(data)
        while pending:
            pending = pending[self.writer.write(pending) :]

    def shutdown(self, how: int) -> None:
        self.close()

    def close(self) -> None:
        self.reader.close()
        self.writer.close()


class _PipeConnection(HTTPConnection):
    def __init__(self, server: GameServer):
        super().__init__("localhost", timeout=3)
        self.server = server

    def connect(self) -> None:
        # Keep the real HTTP parser and request threads in restricted runs.
        request_read, request_write = os.pipe()
        response_read, response_write = os.pipe()
        self.sock = _PipeEndpoint(response_read, request_write)
        peer = _PipeEndpoint(request_read, response_write)
        self.server.process_request(peer, ("localhost", 0))


class Client:
    def __init__(self, connect: Callable[[], HTTPConnection]):
        self.connect = connect

    def request(self, path: str, data: dict | None = None) -> tuple:
        with closing(self.connect()) as connection:
            if data is None:
                connection.request("GET", path)
            else:
                connection.request(
                    "POST",
                    path,
                    body=json.dumps(data),
                    headers={"Content-Type": "application/json"},
                )
            response = connection.getresponse()
            body = response.read()
            content_type = response.getheader("Content-Type")
            if content_type == "application/json":
                body = json.loads(body)
            return response.status, body, content_type

    def game(self, game_id: str) -> dict:
        status, body, _ = self.request(f"/api/games/{game_id}")
        assert status == 200, body
        return body

    def new(self, size: int, walls: int, seats: list[dict]) -> dict:
        status, body, _ = self.request(
            "/api/games",
            dict(size=size, players=len(seats), walls=walls, seats=seats),
        )
        assert status == 201, body
        return body

    def move(self, game_id: str, action: str, status: int = 200) -> dict:
        actual, body, _ = self.request(
            f"/api/games/{game_id}/actions", {"action": action}
        )
        assert actual == status, body
        return body

    def undo(self, game_id: str) -> dict:
        status, body, _ = self.request(f"/api/games/{game_id}/undo", {})
        assert status == 200, body
        return body

    def wait_for_human_or_end(self, game_id: str) -> dict:
        deadline = monotonic() + 10
        while monotonic() < deadline:
            snapshot = self.game(game_id)
            assert snapshot["error"] is None
            if not snapshot["thinking"]:
                return snapshot
            sleep(0.01)
        pytest.fail("The engine did not yield a human turn or end the game.")


@pytest.fixture
def client():
    try:
        server = GameServer(("127.0.0.1", 0), _COMMAND)
    except PermissionError as error:
        if error.errno not in (errno.EACCES, errno.EPERM):
            raise
        with _PipeServer(
            ("localhost", 0), _COMMAND, bind_and_activate=False
        ) as server:
            yield Client(lambda: _PipeConnection(server))
        return

    with server:
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}
        )
        thread.start()
        try:
            yield Client(
                lambda: HTTPConnection(
                    "127.0.0.1", server.server_port, timeout=3
                )
            )
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    ("path", "mime", "marker"),
    [
        ("/", "text/html", b'id="board"'),
        ("/app.js", "text/javascript", b"drawBoard"),
        ("/style.css", "text/css", b".board-back"),
    ],
)
def test_serves_static_files(client, path, mime, marker):
    status, body, content_type = client.request(path)
    assert (status, content_type) == (200, f"{mime}; charset=utf-8")
    assert marker in body


def test_human_wins_against_engine_and_can_undo(client):
    initial = client.new(3, 1, [_HUMAN, _GREEDY])
    game_id = initial["id"]
    assert initial["state"]["pawns"] == ["b1", "b3"]
    assert client.move(game_id, "b3", 400)["error"]
    assert client.move(game_id, "a1\nquit", 400)["error"]
    assert client.game(game_id) == initial

    client.move(game_id, "a1")
    snapshot = client.wait_for_human_or_end(game_id)
    assert snapshot["record"] == ["a1", "b2"]
    assert snapshot["info"]["pv"] == ["b2"]
    assert snapshot["info_seat"] == 1

    assert client.undo(game_id) == initial
    client.move(game_id, "a1")
    client.wait_for_human_or_end(game_id)
    client.move(game_id, "b1h")
    snapshot = client.wait_for_human_or_end(game_id)
    assert snapshot["state"]["walls_left"] == [0, 1]
    assert snapshot["state"]["placed"] == ["b1h"]
    assert snapshot["record"] == ["a1", "b2", "b1h", "a2"]
    final = client.move(game_id, "a3")
    assert final["state"]["result"] == "win"
    assert final["state"]["winner"] == 0
    assert final["state"]["to_move"] is None
    assert final["legal"] == []
    assert client.move(game_id, "a2", 400)["error"]
    assert client.undo(game_id)["record"] == snapshot["record"]


def test_human_loses_to_engine(client):
    game_id = client.new(3, 0, [_HUMAN, _GREEDY])["id"]
    client.move(game_id, "b2")
    final = client.wait_for_human_or_end(game_id)
    assert final["state"]["result"] == "win"
    assert final["state"]["winner"] == 1
    assert final["record"] == ["b2", "b1"]
    assert not final["legal"]
    assert client.undo(game_id)["state"]["to_move"] == 0


@pytest.mark.parametrize("players", [2, 4])
def test_engine_seats_finish_a_game_on_five_by_five(client, players):
    game_id = client.new(5, 3, [_GREEDY] * players)["id"]
    final = client.wait_for_human_or_end(game_id)
    assert len(final["state"]["pawns"]) == players
    assert final["state"]["result"] == "win"
    assert 0 <= final["state"]["winner"] < players
    assert len(final["record"]) >= players
    assert not final["can_undo"]
    assert client.request(f"/api/games/{game_id}/undo", {})[0] == 400


def test_four_player_forced_pass_and_wall_undo(client):
    initial = client.new(3, 1, [_HUMAN] * 4)
    game_id = initial["id"]
    for action in ("b1v", "b2", "a1v", "c3"):
        prior = client.move(game_id, action)
    assert prior["state"]["to_move"] == 0
    assert prior["legal"] == ["pass"]
    assert client.move(game_id, "a1", 400)["error"]
    assert client.move(game_id, "pass")["state"]["to_move"] == 1
    assert client.undo(game_id) == prior
    assert client.undo(game_id)["state"]["to_move"] == 3
    for action in ("c3", "pass", "a3", "b2", "c2", "b3"):
        final = client.move(game_id, action)
    assert final["state"]["result"] == "win"
    assert final["state"]["winner"] == 0


def test_requests_and_undo_during_search(client, monkeypatch):
    saw_info = Event()
    finish_search = Event()
    original_go = Engine.go

    def gated_go(engine, *, on_info, **limits):
        def publish(info):
            on_info(info)
            saw_info.set()
            assert finish_search.wait(5)

        return original_go(engine, on_info=publish, **limits)

    monkeypatch.setattr(Engine, "go", gated_go)
    initial = client.new(3, 0, [_HUMAN, _GREEDY])
    game_id = initial["id"]
    try:
        assert client.move(game_id, "b2")["thinking"]
        assert saw_info.wait(3)
        snapshot = client.game(game_id)
        assert snapshot["thinking"]
        assert snapshot["record"] == ["b2"]
        assert snapshot["info"]["pv"] == ["b1"]
        assert client.request("/")[0] == 200
        assert client.move(game_id, "b1", 400)["error"]
        assert client.undo(game_id) == initial
    finally:
        finish_search.set()
    client.move(game_id, "a1")
    resumed = client.wait_for_human_or_end(game_id)
    assert resumed["record"] == ["a1", "b2"]
    assert resumed["state"]["to_move"] == 0


def test_invalid_configuration_preserves_game_and_replacement_changes_id(
    client,
):
    first = client.new(9, 10, [_HUMAN, _HUMAN])
    status, body, _ = client.request(
        "/api/games",
        {"size": 10, "players": 2, "walls": 3, "seats": [_HUMAN, _HUMAN]},
    )
    assert status == 400 and body["error"]
    assert client.game(first["id"]) == first
    second = client.new(4, 0, [_HUMAN] * 4)
    assert second["state"]["pawns"] == ["c1", "a2", "b4", "d3"]
    assert second["id"] != first["id"]
    assert client.request(f"/api/games/{first['id']}")[0] == 404
