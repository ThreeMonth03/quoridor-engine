"""Play complete games through HTTP using the reference QTP engine."""

import errno
import json
import os
import shlex
import socket
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import pytest

from quoridor.qtp import Engine
from quoridor.ui.__main__ import _network_command
from quoridor.ui.probability import DEFAULT_ANALYSIS_TIME_MS
from quoridor.ui.server import GameServer

_COMMAND = (sys.executable, "-m", "quoridor.reference.engine")
_NATIVE = Path(__file__).resolve().parents[2] / (
    "build/release/bin/quoridor_engine"
)
_HUMAN = {"kind": "human"}
_GREEDY = {"kind": "engine", "player": "greedy", "movetime_ms": 20}
_NETWORK = {"kind": "engine", "player": "network", "movetime_ms": 20}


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

    def shutdown(self, _how: int) -> None:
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
            {
                "size": size,
                "players": len(seats),
                "walls": walls,
                "seats": seats,
            },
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

    def wait_for_analysis(self, game_id: str) -> dict:
        deadline = monotonic() + 10
        while monotonic() < deadline:
            snapshot = self.game(game_id)
            assert snapshot["analysis_error"] is None
            if not snapshot["analysis_pending"]:
                return snapshot
            sleep(0.01)
        pytest.fail("Background analysis did not catch up.")


@contextmanager
def running_client(command=_COMMAND, *, request_timeout=3, **options):
    try:
        server = GameServer(("127.0.0.1", 0), command, **options)
    except PermissionError as error:
        if error.errno not in (errno.EACCES, errno.EPERM):
            raise
        with _PipeServer(
            ("localhost", 0), command, bind_and_activate=False, **options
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
                    "127.0.0.1", server.server_port, timeout=request_timeout
                )
            )
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def client():
    with running_client(analysis_time_ms=0) as connection:
        yield connection


@pytest.fixture
def analysis_client():
    with running_client() as connection:
        yield connection


@pytest.mark.parametrize(
    ("path", "mime", "marker"),
    [
        ("/", "text/html", b'id="board"'),
        ("/app.js", "text/javascript", b"start(window)"),
        ("/analysis.mjs", "text/javascript", b"createAnalysis"),
        ("/board.mjs", "text/javascript", b"createBoard"),
        ("/dom.mjs", "text/javascript", b"createView"),
        ("/game.mjs", "text/javascript", b"rebuildPosition"),
        ("/replay.mjs", "text/javascript", b"rebuildPosition"),
        ("/setup.mjs", "text/javascript", b"createSetup"),
        ("/style.css", "text/css", b".board-back"),
    ],
)
def test_serves_static_files(client, path, mime, marker):
    status, body, content_type = client.request(path)
    assert (status, content_type) == (200, f"{mime}; charset=utf-8")
    assert marker in body


def test_network_option_requires_a_checkpoint(client):
    status, options, _ = client.request("/api/options")
    assert status == 200
    assert options["engine_players"] == ["search", "greedy", "random"]
    status, body, _ = client.request(
        "/api/games", {"seats": [_HUMAN, _NETWORK]}
    )
    assert status == 400
    assert body["error"] == "Network seats require --network"


@pytest.mark.parametrize("problem", ["missing", "invalid", "shape"])
def test_cli_rejects_bad_checkpoint_before_serving(tmp_path, problem):
    path = tmp_path / "checkpoint.pt"
    if problem == "invalid":
        path.write_bytes(b"not a checkpoint")
    elif problem == "shape":
        torch = pytest.importorskip("torch")
        pytest.importorskip("quoridor._core", reason="run make build first")
        model = pytest.importorskip("quoridor.nn.model")
        network = model.Network(blocks=1, channels=8)
        torch.save(
            {
                "config": {
                    "model": {"blocks": 1, "channels": 16},
                    "cpu_threads": 1,
                },
                "model": network.state_dict(),
            },
            path,
        )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "quoridor.ui",
            "--network",
            str(path),
            "--network-device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        timeout=35,
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    (message,) = result.stderr.splitlines()
    assert message.startswith("Could not load network checkpoint ")
    assert str(path) in message
    if problem == "shape":
        assert "size mismatch" in message
    if problem == "invalid":
        assert message.endswith(": not a training checkpoint")
        assert "weights_only" not in message


def test_network_newgame_error_preserves_active_game():
    rejecting_engine = (
        sys.executable,
        "-u",
        "-c",
        "import sys\n"
        "for line in sys.stdin:\n"
        "    if line == 'qtp\\n':\n"
        "        print('id name restricted\\nid version 1\\nok')\n"
        "    elif line.startswith('newgame '):\n"
        "        print('error unsupported board size')\n"
        "    elif line == 'quit\\n':\n"
        "        break\n"
        "    else:\n"
        "        print('ok')\n",
    )
    with running_client(
        network_command=rejecting_engine, analysis_time_ms=0
    ) as client:
        first = client.new(9, 10, [_HUMAN, _HUMAN])
        status, body, _ = client.request(
            "/api/games", {"size": 7, "seats": [_HUMAN, _NETWORK]}
        )
        assert status == 502
        assert body["error"] == (
            "Network engine could not set up the game: unsupported board size"
        )
        assert client.game(first["id"]) == first


def test_human_plays_a_network_on_nine_by_nine(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("quoridor._core", reason="run make build first")
    model = pytest.importorskip("quoridor.nn.model")
    settings = {"blocks": 1, "channels": 8}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(27)
        network = model.Network(**settings)
    path = tmp_path / "tiny network.pt"
    torch.save(
        {
            "config": {"model": settings, "cpu_threads": 1},
            "model": network.state_dict(),
        },
        path,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    command = _network_command(path, "auto")
    assert command[-2:] == ["--device", "cpu"]
    original_go = Engine.go
    network_movetimes = []

    def go(engine, **limits):
        if engine.identity.name == "quoridor-nn":
            network_movetimes.append(limits["movetime"])
        return original_go(engine, **limits)

    monkeypatch.setattr(Engine, "go", go)
    with running_client(
        network_command=command, analysis_time_ms=0, request_timeout=35
    ) as client:
        status, options, _ = client.request("/api/options")
        assert status == 200
        assert options["engine_players"] == [
            "search",
            "greedy",
            "random",
            "network",
        ]
        snapshot = client.new(9, 0, [_HUMAN, _NETWORK])
        game_id = snapshot["id"]
        assert snapshot["seats"][1] == _NETWORK
        assert snapshot["state"]["size"] == 9
        for _ in range(8):
            action = max(snapshot["legal"], key=lambda move: int(move[1:]))
            played = client.move(game_id, action)
            snapshot = client.wait_for_human_or_end(game_id)
            if played["state"]["result"] == "ongoing":
                assert snapshot["record"][-1] in played["legal"]
                assert snapshot["info_seat"] == 1
            if snapshot["state"]["result"] == "win":
                break
        assert snapshot["state"]["result"] == "win"
        assert network_movetimes == [20] * (len(snapshot["record"]) // 2)
        assert client.undo(game_id)["state"]["to_move"] == 0


def test_human_wins_against_engine_and_can_undo(client):
    initial = client.new(3, 1, [_HUMAN, _GREEDY])
    game_id = initial["id"]
    assert initial["state"]["pawns"] == ["b1", "b3"]
    assert initial["analysis"] == []
    assert initial["analysis_pending"] is False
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


@pytest.fixture(params=["reference", "native"])
def replay_client(request):
    command = _COMMAND
    if request.param == "native":
        override = os.environ.get("QUORIDOR_ENGINE")
        if not override and not _NATIVE.is_file():
            pytest.skip("Native QTP engine unavailable. Run make build.")
        command = shlex.split(override) if override else (str(_NATIVE),)
    with running_client(command, analysis_time_ms=0) as connection:
        yield connection


@pytest.mark.parametrize(
    ("size", "players", "record"),
    [
        (3, 2, ["a1", "b2", "b1h", "a2", "a3"]),
        (3, 4, ["b1v", "b2", "a1v", "c3", "pass", "a3", "b2", "c2", "b3"]),
        (
            4,
            4,
            [
                "c2",
                "b2",
                "b3",
                "d2",
                "c3",
                "b1h",
                "a2",
                "c2",
                "b3",
                "a1",
                "a3",
                "b2",
                "a2",
                "b1",
                "a1",
            ],
        ),
    ],
)
def test_browser_replays_each_server_position(
    replay_client, size, players, record
):
    initial = replay_client.new(size, 1, [_HUMAN] * players)
    states = [initial["state"]]
    states.extend(
        replay_client.move(initial["id"], action)["state"] for action in record
    )
    source = """
        import { readFileSync } from "node:fs";
        import { rebuildPosition } from "./quoridor/ui/static/replay.mjs";
        const state = JSON.parse(readFileSync(0, "utf8"));
        const positions = Array.from({ length: state.ply + 1 }, (_, ply) =>
            rebuildPosition(state, state.record, ply),
        );
        console.log(JSON.stringify(positions));
    """
    browser = subprocess.run(
        ["node", "--input-type=module", "-e", source],
        input=json.dumps(states[-1]),
        capture_output=True,
        check=True,
        text=True,
    )
    # The board uses the position fields, not the engine's path distances.
    expected = [
        {name: value for name, value in state.items() if name != "distances"}
        for state in states
    ]
    assert json.loads(browser.stdout) == expected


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


def test_analysis_yields_to_engine_and_catches_up(
    analysis_client, monkeypatch
):
    analysing = Event()
    release_analysis = Event()
    playing = Event()
    release_play = Event()
    stopped = Event()
    calls = []
    original_go = Engine.go
    original_stop = Engine.stop

    def go(engine, *, on_info, **limits):
        ply = engine.state()["ply"]
        is_analysis = limits["movetime"] == DEFAULT_ANALYSIS_TIME_MS
        calls.append((is_analysis, ply))

        def publish(info):
            if is_analysis:
                on_info(replace(info, score_type="cp", score=75))
                if not analysing.is_set():
                    analysing.set()
                    assert release_analysis.wait(5)
            else:
                on_info(info)
                playing.set()
                assert release_play.wait(5)

        return original_go(engine, on_info=publish, **limits)

    def stop(engine):
        stopped.set()
        original_stop(engine)

    monkeypatch.setattr(Engine, "go", go)
    monkeypatch.setattr(Engine, "stop", stop)
    game_id = analysis_client.new(3, 0, [_HUMAN, _GREEDY])["id"]
    try:
        assert analysing.wait(3)
        assert analysis_client.move(game_id, "b2")["thinking"]
        assert stopped.is_set()
        assert not playing.is_set()
        release_analysis.set()
        assert playing.wait(3)
        thinking = analysis_client.game(game_id)
        assert thinking["analysis_pending"] and thinking["analysis"] == []
    finally:
        release_analysis.set()
        release_play.set()

    final = analysis_client.wait_for_analysis(game_id)
    assert calls == [(True, 0), (False, 1), (True, 0), (True, 1)]
    assert final["record"] == ["b2", "b1"]
    initial, engine_turn, terminal = final["analysis"]
    probabilities = pytest.approx(
        [1 - initial["win_probability"][0], initial["win_probability"][0]]
    )
    assert engine_turn == {
        "ply": 1,
        "seat": 1,
        "depth": 1,
        "score_type": "cp",
        "score": 75,
        "action": "b1",
        "pv": ["b1"],
        "win_probability": probabilities,
        "candidates": [
            {"action": "b1", "pv": ["b1"], "win_probability": probabilities}
        ],
    }
    assert terminal == {
        "ply": 2,
        "seat": None,
        "depth": None,
        "score_type": None,
        "score": None,
        "action": None,
        "pv": [],
        "win_probability": [0, 1],
        "candidates": [],
    }
    assert analysis_client.undo(game_id)["analysis"] == [initial]


def test_undo_discards_inflight_analysis_even_when_replaying_same_move(
    analysis_client, monkeypatch
):
    analysing = Event()
    release = Event()
    original_go = Engine.go

    def go(engine, *, on_info, **limits):
        stale = engine.state()["ply"] == 1 and not analysing.is_set()
        if stale:
            analysing.set()
            assert release.wait(5)
        return original_go(
            engine,
            on_info=lambda info: on_info(
                replace(info, score_type="cp", score=-100 if stale else 100)
            ),
            **limits,
        )

    monkeypatch.setattr(Engine, "go", go)
    first_id = analysis_client.new(3, 0, [_HUMAN, _HUMAN])["id"]
    first = analysis_client.wait_for_analysis(first_id)["analysis"][0]
    try:
        analysis_client.move(first_id, "a1")
        assert analysing.wait(3)
        assert analysis_client.undo(first_id)["analysis"] == [first]
        analysis_client.move(first_id, "a1")
    finally:
        release.set()
    replayed = analysis_client.wait_for_analysis(first_id)
    assert [point["score"] for point in replayed["analysis"]] == [100, 100]

    second_id = analysis_client.new(4, 0, [_HUMAN] * 4)["id"]
    assert analysis_client.request(f"/api/games/{first_id}")[0] == 404
    second = analysis_client.wait_for_analysis(second_id)
    assert len(second["analysis"]) == 1
    assert len(second["analysis"][0]["win_probability"]) == 4


@pytest.mark.parametrize("size", range(3, 10))
@pytest.mark.parametrize("players", [2, 4])
def test_native_analysis_returns_legal_hint_and_probability(size, players):
    override = os.environ.get("QUORIDOR_ENGINE")
    if not override and not _NATIVE.is_file():
        pytest.skip("Native QTP engine unavailable. Run make build.")
    command = shlex.split(override) if override else (str(_NATIVE),)
    with running_client(
        command, analysis_time_ms=100, analysis_threads=2
    ) as connection:
        seats = [_HUMAN, _GREEDY, *([_HUMAN] * (players - 2))]
        first = connection.new(size, 5, seats)
        snapshot = connection.wait_for_analysis(first["id"])
        (entry,) = snapshot["analysis"]
        assert (entry["ply"], entry["seat"]) == (0, 0)
        assert entry["action"] in snapshot["legal"]
        assert entry["pv"][0] == entry["action"]
        assert entry["depth"] >= 1
        assert len(entry["win_probability"]) == players
        assert sum(entry["win_probability"]) == pytest.approx(1)
        assert len(entry["candidates"]) == 3
        assert entry["candidates"][0] == {
            name: entry[name] for name in ("action", "pv", "win_probability")
        }
        assert len({move["action"] for move in entry["candidates"]}) == 3
        for candidate in entry["candidates"]:
            assert candidate["action"] in snapshot["legal"]
            assert candidate["action"] == candidate["pv"][0]
            assert sum(candidate["win_probability"]) == pytest.approx(1)
        connection.move(first["id"], entry["action"])
        final = connection.wait_for_analysis(first["id"])
    assert len(final["record"]) == 2
    assert [point["ply"] for point in final["analysis"]] == [0, 1, 2]
    assert final["analysis"][1]["seat"] == 1
