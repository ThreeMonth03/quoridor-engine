"""Schedule games and referee engine moves with the reference rules."""

import random
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations, islice
from time import monotonic

from quoridor.arena.config import ArenaConfig, EngineConfig
from quoridor.arena.records import GameRecord
from quoridor.qtp import Engine, QtpError
from quoridor.reference import rules


class ArenaSetupError(RuntimeError):
    """Report a failure to prepare an engine for a scheduled game."""


@dataclass(frozen=True, slots=True)
class ScheduledGame:
    """Specify an opening, seat assignments, and engine seeds for one game."""

    number: int
    config: rules.Config
    engines: tuple[EngineConfig, ...]
    seeds: tuple[int, ...]
    opening: tuple[str, ...]


def _opening(
    config: rules.Config, plies: int, rng: random.Random
) -> tuple[str, ...]:
    state = rules.new_game(config)
    record = []
    for _ in range(plies):
        blocked = rules._blocked_edges(state.walls)
        actions = sorted(
            map(rules._notation, rules._pawn_moves(state, blocked))
        )
        successors = [
            (action, rules.apply_action(state, action)) for action in actions
        ]
        candidates = [
            (action, child)
            for action, child in successors
            if not child.is_terminal
        ]
        if not candidates:
            break
        action, state = rng.choice(candidates)
        record.append(action)
    return tuple(record)


def _rotations(config: ArenaConfig) -> Iterator[ScheduledGame]:
    rng = random.Random(config.seed)
    number = 0
    players = config.game.players
    while True:
        for group in combinations(config.engines, players):
            opening = _opening(config.game, config.opening_plies, rng)
            for offset in range(players):
                number += 1
                yield ScheduledGame(
                    number,
                    config.game,
                    group[offset:] + group[:offset],
                    tuple(rng.sample(range(2**31), players)),
                    opening,
                )


def schedule(config: ArenaConfig) -> Iterator[ScheduledGame]:
    """Schedule the games and keep openings fixed across seat rotations."""
    if len(config.engines) < config.game.players:
        raise ValueError("The schedule needs at least one engine per seat")
    return islice(_rotations(config), config.games)


def _start_engine(stack: ExitStack, game: ScheduledGame, seat: int) -> Engine:
    config = game.engines[seat]
    engine = stack.enter_context(
        Engine(config.command, timeout=config.timeout)
    )
    for key, value in config.options.items():
        engine.set_option(key, value)
    engine.set_option("seed", game.seeds[seat])
    board = game.config
    engine.newgame(
        size=board.size,
        players=board.players,
        walls=board.walls,
        max_plies=board.max_plies,
    )
    engine.position(game.opening)
    return engine


@dataclass(slots=True)
class _Seat:
    engine: Engine
    config: EngineConfig
    ply: int

    def move(self, record: list[str]) -> tuple[str, float]:
        for action in record[self.ply :]:
            self.engine.play(action)
        self.ply = len(record)
        started = monotonic()
        action = self.engine.go(**self.config.go)
        return action, (monotonic() - started) * 1000


def _finish(
    game: ScheduledGame,
    state: rules.State,
    record: list[str],
    times: list[float],
    failure: tuple[int, str] | None,
) -> GameRecord:
    winner = state.winner
    loser = None
    if failure is None:
        result, reason = (
            ("draw", "max_plies") if winner is None else ("win", "goal")
        )
    else:
        loser, reason = failure
        result = "forfeit"
        if game.config.players == 2:
            winner = 1 - loser
    return GameRecord(
        game.number,
        game.config,
        tuple(engine.name for engine in game.engines),
        game.seeds,
        game.opening,
        record,
        result,
        winner,
        reason,
        times,
        loser,
    )


def _play_game(game: ScheduledGame) -> GameRecord:
    record = list(game.opening)
    times = [0.0] * len(record)
    state = rules.new_game(game.config)
    for action in record:
        state = rules.apply_action(state, action)
    with ExitStack() as stack:
        seats = []
        for seat, config in enumerate(game.engines):
            try:
                engine = _start_engine(stack, game, seat)
            except QtpError as error:
                raise ArenaSetupError(
                    f"Game {game.number} setup failed for {config.name!r}: "
                    f"{error}"
                ) from error
            seats.append(_Seat(engine, config, len(record)))
        while not state.is_terminal:
            seat = state.current_player
            try:
                action, elapsed = seats[seat].move(record)
            except QtpError as error:
                return _finish(
                    game, state, record, times, (seat, f"move: {error}")
                )
            try:
                state = rules.apply_action(state, action)
            except rules.IllegalActionError:
                return _finish(
                    game,
                    state,
                    record,
                    times,
                    (seat, f"illegal move: {action}"),
                )
            record.append(action)
            times.append(elapsed)
    return _finish(game, state, record, times, None)


def run_matches(config: ArenaConfig, *, jobs: int = 1) -> Iterator[GameRecord]:
    """Yield records in game order and raise on engine setup failure."""
    if jobs < 1:
        raise ValueError("jobs must be positive")
    games = schedule(config)
    if jobs == 1:
        yield from map(_play_game, games)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            yield from pool.map(_play_game, games)
