"""Compare native encoding with the independent reference rules."""

from collections import deque
from dataclasses import replace
from random import Random

import pytest

from quoridor.reference import rules

np = pytest.importorskip("numpy", reason="NN arrays require NumPy")
_core = pytest.importorskip(
    "quoridor._core", reason="quoridor._core is unavailable (run make build)"
)


def positions(config: rules.Config, record: str = ""):
    state = _core.GameState(
        config.size, config.players, config.walls, config.max_plies
    )
    reference = rules.new_game(config)
    for action in record.split():
        reference = rules.apply_action(reference, action)
        state.apply(action)
    return state, reference


def canonical_position(state: rules.State) -> rules.State:
    turns = state.current_player * (4 // state.config.players)

    def rotate(square: rules.Square, last: int) -> rules.Square:
        x, y = square
        for _ in range(turns):
            x, y = last - y, x
        return x, y

    def rotate_wall(wall: rules.Wall) -> rules.Wall:
        x, y, kind = wall
        if turns % 2:
            kind = {"h": "v", "v": "h"}[kind]
        return (*rotate((x, y), state.config.size - 2), kind)

    current = state.current_player
    pawns = state.pawns[current:] + state.pawns[:current]
    return replace(
        state,
        current_player=0,
        pawns=tuple(rotate(pawn, state.config.size - 1) for pawn in pawns),
        walls=frozenset(map(rotate_wall, state.walls)),
        walls_left=state.walls_left[current:] + state.walls_left[:current],
        winner=None
        if state.winner is None
        else (state.winner - current) % state.config.players,
    )


def reflected_position(state: rules.State) -> rules.State:
    size = state.config.size
    seats = (0, 1) if state.config.players == 2 else (0, 3, 2, 1)
    return replace(
        state,
        pawns=tuple(
            (size - 1 - state.pawns[s][0], state.pawns[s][1]) for s in seats
        ),
        walls=frozenset((size - 2 - x, y, kind) for x, y, kind in state.walls),
        walls_left=tuple(state.walls_left[s] for s in seats),
        winner=None if state.winner is None else seats[state.winner],
    )


def reference_mask(canonical: rules.State):
    size = canonical.config.size
    mask = np.zeros(3 * size**2 + 1, dtype=bool)
    for notation in rules.legal_actions(canonical):
        if notation == "pass":
            mask[-1] = True
        else:
            x = ord(notation[0]) - ord("a")
            y = int(notation[1]) - 1
            plane = {"": 0, "h": 1, "v": 2}[notation[2:]]
            mask[(plane * size + y) * size + x] = True
    return mask


def goal_distances(size: int, goals: list[rules.Square], walls: frozenset):
    blocked = set()
    for x, y, kind in walls:
        if kind == "h":
            blocked.update(
                (((x, y), (x, y + 1)), ((x + 1, y), (x + 1, y + 1)))
            )
        else:
            blocked.update(
                (((x, y), (x + 1, y)), ((x, y + 1), (x + 1, y + 1)))
            )

    distance = dict.fromkeys(goals, 0)
    queue = deque(goals)
    while queue:
        x, y = square = queue.popleft()
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            nx, ny = neighbor
            if (
                0 <= nx < size
                and 0 <= ny < size
                and neighbor not in distance
                and tuple(sorted((square, neighbor))) not in blocked
            ):
                distance[neighbor] = distance[square] + 1
                queue.append(neighbor)
    return distance


def reference_features(canonical: rules.State):
    size = canonical.config.size
    last = size - 1
    players = canonical.config.players
    result = np.zeros((16, size, size), dtype=np.float32)
    result[14] = 1
    result[15] = players == 4
    for x, y, kind in canonical.walls:
        result[4 if kind == "h" else 5, y, x] = 1
    goals = (
        [(offset, last) for offset in range(size)],
        [(last, offset) for offset in range(size)],
        [(offset, 0) for offset in range(size)],
        [(0, offset) for offset in range(size)],
    )
    for seat, (pawn_x, pawn_y) in enumerate(canonical.pawns):
        result[seat, pawn_y, pawn_x] = 1
        result[10 + seat] = canonical.walls_left[seat] / 10
        plane = result[6 + seat]
        plane.fill(-1)
        edge = goals[seat * (4 // players)]
        for (x, y), distance in goal_distances(
            size, edge, canonical.walls
        ).items():
            plane[y, x] = distance / last
    return result


def assert_policy(state, reference: rules.State) -> None:
    size = reference.config.size
    actions = rules.legal_actions(reference)
    indices = set()
    for notation in actions:
        action = _core.parse_action(notation, size)
        index = state.action_index(notation)
        assert index == _core.action_to_index(state, action)
        assert state.action_from_index(index) == notation
        decoded = _core.index_to_action(state, index)
        assert _core.format_action(decoded, size) == notation
        indices.add(index)
    assert len(indices) == len(actions)
    mask = state.policy_mask()
    assert mask.dtype == np.bool_
    assert set(np.flatnonzero(mask)) == indices
    canonical = canonical_position(reference)
    np.testing.assert_array_equal(mask, reference_mask(canonical))
    np.testing.assert_array_equal(
        _core.mirror_policy(mask, size),
        reference_mask(reflected_position(canonical)),
    )


@pytest.mark.parametrize("size", range(3, 10))
@pytest.mark.parametrize("players", [2, 4])
def test_policy_against_reference_in_every_seat(size: int, players: int):
    native, reference = positions(rules.Config(size, players, 3, 0))
    random = Random(size * players)
    seats = []
    for ply in range(players * 3):
        seats.append(reference.current_player)
        assert_policy(native, reference)
        if reference.is_terminal:
            break
        legal = rules.legal_actions(reference)
        # Place walls in the first circuit to guarantee every seat is visited.
        walls = [action for action in legal if len(action) == 3]
        action = random.choice(walls if ply < players and walls else legal)
        reference = rules.apply_action(reference, action)
        native.apply(action)
    assert set(seats) == set(range(players))


@pytest.mark.parametrize(
    ("players", "records"),
    [
        (2, ("a1h b3 c2 b2 a2 b3", "a1h a4 c2 a3 b2 b3 a2")),
        (
            4,
            (
                "a1h b2v a4 c3 c2 a3 a2 c1 d2 a4 b2 d1",
                "a1h b2v a4 c3 b1 a3 a2 c2 c1 a4 b2 d1 d2",
                "a1h b2v b3 d2 c2 a3 b2 d1 d2 a4",
                "a1h b2v a4 d2 c2 a3 a2 d1 d2 a4 b2",
            ),
        ),
    ],
)
def test_same_board_canonicalized_from_each_seat(players, records):
    config = rules.Config(4, players, 2, 0)
    _, original = positions(config, records[0])
    for seat, record in enumerate(records):
        state, reference = positions(config, record)
        assert reference.current_player == seat
        assert reference.pawns == original.pawns
        assert reference.walls == original.walls
        assert reference.walls_left == original.walls_left
        planes = state.features()
        assert planes.dtype == np.float32
        canonical = canonical_position(reference)
        np.testing.assert_array_equal(planes, reference_features(canonical))
        mirrored = _core.mirror_features(planes)
        np.testing.assert_array_equal(
            mirrored, reference_features(reflected_position(canonical))
        )
        np.testing.assert_array_equal(_core.mirror_features(mirrored), planes)
        assert_policy(state, reference)


def test_forced_pass_and_terminal_masks():
    config = rules.Config(3, 4, 1, 5)
    state, reference = positions(config, "b1v b2 a1v c3")
    assert rules.legal_actions(reference) == ["pass"]
    assert_policy(state, reference)
    state.apply("pass")
    reference = rules.apply_action(reference, "pass")
    assert state.is_terminal
    assert_policy(state, reference)
    assert _core.value_index(state, None) == 4


def test_mirror_matches_a_four_player_position_reached_by_play():
    config = rules.Config(4, 4, 2, 0)
    state, reference = positions(
        config, "a1h b2v a4 c3 c2 a3 a2 c1 d2 a4 b2 d1"
    )
    mirrored, reflected = positions(
        config, "b1 a1 c4 b2v a2 a3 c3 c4 c1h a1 c2 d4"
    )
    expected = reflected_position(reference)
    assert replace(expected, ply=reflected.ply) == reflected
    np.testing.assert_array_equal(
        _core.mirror_policy(state.policy_mask(), config.size),
        mirrored.policy_mask(),
    )
    np.testing.assert_array_equal(
        _core.mirror_features(state.features()), mirrored.features()
    )


def test_distance_maps_include_detours_and_unreachable_squares():
    state, reference = positions(rules.Config(3, 2, 2, 0), "c1 a1h b1v")
    planes = state.features()
    np.testing.assert_array_equal(
        planes, reference_features(canonical_position(reference))
    )
    assert np.any(planes[6:8] == -1)
    assert np.any(planes[6:8] > 1)


@pytest.mark.parametrize("players", [2, 4])
def test_policy_and_value_mirrors_are_involutions(players: int):
    size = 5
    policy = np.arange(2 * (3 * size**2 + 1)).reshape(2, -1)
    mirrored = _core.mirror_policy(policy, size)
    assert mirrored.dtype == policy.dtype
    np.testing.assert_array_equal(mirrored[:, -1], policy[:, -1])
    np.testing.assert_array_equal(mirrored[:, :5], policy[:, :5][:, ::-1])
    np.testing.assert_array_equal(
        mirrored[:, 25:29], policy[:, 25:29][:, ::-1]
    )
    np.testing.assert_array_equal(mirrored[:, 29], policy[:, 29])
    np.testing.assert_array_equal(_core.mirror_policy(mirrored, size), policy)

    state, _ = positions(rules.Config(size, players, 2, 0), "a1h")
    winners = [1, 0] if players == 2 else [1, 2, 3, 0]
    assert [_core.value_index(state, winner) for winner in winners] == list(
        range(players)
    )
    with pytest.raises(ValueError):
        _core.value_index(state, players)
    values = np.arange(5)
    transformed = _core.mirror_value(values, players)
    np.testing.assert_array_equal(
        transformed, [0, 1, 2, 3, 4] if players == 2 else [0, 3, 2, 1, 4]
    )
    np.testing.assert_array_equal(
        _core.mirror_value(transformed, players), values
    )


def test_invalid_policy_indices_are_rejected():
    state = _core.GameState(5, 2, 2)
    for index in (-1, 76, 25 + 4, 50 + 20):
        with pytest.raises(ValueError):
            state.action_from_index(index)
        with pytest.raises(ValueError):
            _core.index_to_action(state, index)
    assert state.action_from_index(75) == "pass"
    assert not state.policy_mask()[75]
