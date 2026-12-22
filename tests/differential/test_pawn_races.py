"""Compare native race searches with the Python reference game graph."""

from collections import deque
from random import Random

import pytest

from quoridor.reference.rules import (
    Config,
    apply_action,
    legal_actions,
    new_game,
)

core = pytest.importorskip("quoridor._core", reason="run make build first")

WIN_SCORE = 20_000
GOAL = -1


def layout(size, walls, seed):
    rng = Random(seed)
    state = new_game(Config(size, 2, walls, 0))
    opening = []
    for _ in range(2 * walls):
        action = rng.choice(
            [
                move
                for move in legal_actions(state)
                if move.endswith(("h", "v"))
            ]
        )
        opening.append(action)
        state = apply_action(state, action)
    return state, opening


def native_start(state, opening, limit):
    native = core.GameState(state.config.size, 2, state.config.walls, limit)
    for action in opening:
        native.apply(action)
    return native


def race_graph(start, native):
    states = [start]
    positions = [native]
    indices = {(start.pawns, start.current_player): 0}
    graph = []
    for number, state in enumerate(states):
        edges = {}
        for action in legal_actions(state):
            child = apply_action(state, action)
            if child.is_terminal:
                assert child.winner == state.current_player
                edges[action] = GOAL
                continue
            key = (child.pawns, child.current_player)
            if key not in indices:
                indices[key] = len(states)
                states.append(child)
                position = positions[number].copy()
                position.apply(action)
                positions.append(position)
            edges[action] = indices[key]
        graph.append(edges)
    return graph, positions


def move_score(child_score):
    if child_score > 0:
        return 1 - child_score
    if child_score < 0:
        return -1 - child_score
    return 0


def predecessors_of(graph):
    predecessors = [[] for _ in graph]
    for node, edges in enumerate(graph):
        for child in edges.values():
            if child != GOAL:
                predecessors[child].append(node)
    return predecessors


def retrograde(graph):
    """Visit predecessors in order of increasing distance to a goal."""
    predecessors = predecessors_of(graph)
    pending = [len(edges) for edges in graph]
    ready = deque(
        node for node, edges in enumerate(graph) if GOAL in edges.values()
    )
    scores = [0] * len(graph)
    for node in ready:
        scores[node] = WIN_SCORE - 1

    while ready:
        child = ready.popleft()
        for node in predecessors[child]:
            if scores[node] != 0:
                continue
            pending[node] -= 1
            if scores[child] < 0 or pending[node] == 0:
                scores[node] = move_score(scores[child])
                ready.append(node)
    return scores


def capped_scores(graph, plies):
    # At the limit, the reference game draws unless the last move won.
    layers = [[0] * len(graph)]
    for _ in range(plies):
        previous = layers[-1]
        layers.append(
            [
                max(action_score(child, previous) for child in edges.values())
                for edges in graph
            ]
        )
    return layers


def action_score(child, scores):
    return WIN_SCORE - 1 if child == GOAL else move_score(scores[child])


def unexpected_evaluation(*_args):
    pytest.fail("a pawn race reached the network evaluator")


def check_search(position, edges, score, child_scores):
    action, counts, values, pv = core.search(
        position, unexpected_evaluation, simulations=8
    )
    assert values[position.current_player] == (score > 0) - (score < 0)
    assert (
        values[1 - position.current_player] == -values[position.current_player]
    )
    assert action_score(edges[action], child_scores) == score
    assert pv == [action]
    assert not counts.any()


def check_capped_races(start, opening, graph, plies):
    scores = capped_scores(graph, plies)
    layer = {0: native_start(start, opening, start.ply + plies)}
    for remaining in range(plies, 0, -1):
        successors = {}
        for node, position in layer.items():
            edges = graph[node]
            check_search(
                position, edges, scores[remaining][node], scores[remaining - 1]
            )
            for action, child in edges.items():
                if child != GOAL and child not in successors:
                    next_position = position.copy()
                    next_position.apply(action)
                    successors[child] = next_position
        layer = successors
    for position in layer.values():
        assert position.is_terminal and position.winner is None


@pytest.mark.parametrize("seed", [86, 1237])
@pytest.mark.parametrize(("size", "walls"), [(5, 3), (7, 5), (9, 8)])
def test_all_reachable_races_on_random_layout(size, walls, seed):
    start, opening = layout(size, walls, seed)
    graph, positions = race_graph(start, native_start(start, opening, 0))
    scores = retrograde(graph)
    for edges, position, score in zip(graph, positions, scores, strict=True):
        check_search(position, edges, score, scores)
    check_capped_races(start, opening, graph, plies=18)
