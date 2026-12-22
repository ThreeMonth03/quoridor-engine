"""Exercise the Python batch protocol and native self-play targets."""

from threading import Event, Thread
from time import sleep

import pytest

np = pytest.importorskip("numpy", reason="NN arrays require NumPy")
_core = pytest.importorskip(
    "quoridor._core", reason="quoridor._core is unavailable (run make build)"
)


def batch_buffers(size, width, mask_type=np.bool_):
    return (
        np.full((width, 16, size, size), -1, dtype=np.float32),
        np.zeros((width, 3 * size**2 + 1), dtype=mask_type),
    )


def uniform(features, mask):
    logits = np.zeros_like(mask, dtype=np.float32)
    values = np.zeros((len(features), 5), dtype=np.float32)
    values[:, 4] = 1
    return logits, values


def play_pool(pool, size, evaluator, width=8, *, results=False):
    features, mask = batch_buffers(size, width)
    drain = pool.take_results if results else pool.take_samples
    sizes, finished = [], []
    while not pool.done():
        count = pool.collect(features, mask)
        if count:
            sizes.append(count)
            pool.submit(*evaluator(features[:count], mask[:count]))
        else:
            assert pool.done()
        finished.extend(drain())
    assert pool.collect(features, mask) == 0
    assert drain() == []
    return sizes, finished


@pytest.mark.parametrize("root", ["puct", "gumbel"])
def test_pool_rejects_bad_buffers_and_can_retry_invalid_submission(root):
    config = _core.SelfPlayConfig(
        size=5, max_plies=2, full_visits=8, root=root
    )
    pool = _core.SelfPlayPool(config, games=2, seed=23)
    features, mask = batch_buffers(5, 8, np.uint8)
    with pytest.raises(RuntimeError, match="collect"):
        pool.submit(*uniform(features[:2], mask[:2]))
    overlapping = features.view(np.uint8).ravel()[: mask.size]
    with pytest.raises(ValueError, match="disjoint"):
        pool.collect(features, overlapping.reshape(mask.shape))
    with pytest.raises(ValueError, match="float32"):
        pool.collect(features.astype(np.float64), mask)
    with pytest.raises(ValueError, match="shape"):
        pool.collect(features, mask[:7])
    assert (features == -1).all()
    assert pool.collect(features, mask) == 2
    assert (features[2:] == -1).all()
    assert not mask[2:].any()
    with pytest.raises(RuntimeError, match="submit"):
        pool.collect(features, mask)
    logits, probs = uniform(features[:2], mask[:2])
    with pytest.raises(ValueError, match="row counts"):
        pool.submit(logits[:1], probs[:1])
    probs[1, 4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        pool.submit(logits, probs)
    probs[1, 4] = 1
    logits[1, np.flatnonzero(mask[1])[0]] = np.inf
    with pytest.raises(ValueError, match="legal policy"):
        pool.submit(logits, probs)
    pool.submit(*uniform(features[:2], mask[:2]))
    play_pool(pool, 5, uniform)


@pytest.mark.parametrize("root", ["puct", "gumbel"])
def test_pool_batches_distinct_leaves_from_one_tree(root):
    config = _core.SelfPlayConfig(
        size=5, walls=4, full_visits=12, full_probability=1, root=root
    )
    pool = _core.SelfPlayPool(config, games=1, seed=23)
    features, mask = batch_buffers(5, 8)
    assert pool.collect(features, mask) == 1
    pool.submit(*uniform(features[:1], mask[:1]))
    assert pool.collect(features, mask) == 8
    assert len({feature.tobytes() for feature in features}) == 8
    assert mask.any(axis=1).all()
    pool.submit(*uniform(features, mask))


@pytest.mark.parametrize("max_plies", [0, 5])
def test_self_play_samples_replay_in_the_canonical_frame(max_plies):
    config = _core.SelfPlayConfig(
        size=3, walls=0, max_plies=max_plies, full_visits=1, full_probability=1
    )
    pool = _core.SelfPlayPool(config, games=3, seed=2)
    game = _core.GameState(3, 2, 0, max_plies)
    expected = []
    for action in ("b2", "b1"):
        expected.append(
            (game.copy(), game.features(), game.policy_mask(), action)
        )
        game.apply(action)
    assert game.winner == 1

    def scripted(features, mask):
        logits, values = uniform(features, mask)
        for row, actual in enumerate(features):
            for state, planes, _, action in expected:
                if np.array_equal(actual, planes):
                    logits[row, state.action_index(action)] = 100
                    break
        return logits, values

    sizes, results = play_pool(pool, 3, scripted, results=True)
    assert sizes[0] == 3
    assert sorted(result["game_id"] for result in results) == [0, 1, 2]
    for result in results:
        assert result["plies"] == game.ply
        assert result["winner"] == game.winner
        for sample, position in zip(result["samples"], expected, strict=True):
            state, planes, mask, action = position
            assert sample["game_id"] == result["game_id"]
            assert sample["ply"] == state.ply
            assert sample["full_search"] and sample["players"] == 2
            np.testing.assert_array_equal(sample["features"], planes)
            np.testing.assert_array_equal(sample["legal_mask"], mask)
            policy = np.zeros_like(mask, dtype=np.float32)
            policy[state.action_index(action)] = 1
            np.testing.assert_array_equal(sample["policy"], policy)
            assert sample["value_category"] == _core.value_index(
                state, game.winner
            )
            assert sample["moves_left"] == pytest.approx(
                (game.ply - state.ply) / (max_plies or 16 * 3)
            )
        first, last = result["samples"]
        assert_reply(first, last, expected[0][0], expected[1][0])
        assert last["opponent_policy"] is last["opponent_legal_mask"] is None
    assert pool.take_samples() == []


def assert_reply(sample, reply, frame, reply_frame):
    target = np.zeros_like(reply["policy"])
    mask = np.zeros_like(reply["legal_mask"])
    for index in np.flatnonzero(reply["legal_mask"]):
        action = reply_frame.action_from_index(int(index))
        mapped = frame.action_index(action)
        target[mapped] = reply["policy"][index]
        mask[mapped] = 1
    np.testing.assert_array_equal(sample["opponent_policy"], target)
    np.testing.assert_array_equal(sample["opponent_legal_mask"], mask)


@pytest.mark.parametrize("root", ["puct", "gumbel"])
def test_four_player_reply_targets_skip_fast_plies(root):
    config = _core.SelfPlayConfig(
        size=5,
        players=4,
        walls=2,
        max_plies=8,
        full_visits=10,
        fast_visits=2,
        full_probability=0.5,
        root=root,
    )
    # Index conversion depends only on board size and the seat to move.
    state = _core.GameState(5, 4, 2)
    frames = []
    for _ in range(4):
        frames.append(state.copy())
        state.apply(state.legal_actions()[0])

    pool = _core.SelfPlayPool(config, games=24, seed=66)
    _, results = play_pool(pool, 5, uniform, results=True)
    adjacent = set()
    gaps = 0
    for result in results:
        samples = {sample["ply"]: sample for sample in result["samples"]}
        last = max(samples, default=-1)
        for ply, sample in samples.items():
            assert sample["moves_left"] == (result["plies"] - ply) / 8
            if ply + 1 in samples:
                assert_reply(
                    sample,
                    samples[ply + 1],
                    frames[ply % 4],
                    frames[(ply + 1) % 4],
                )
                adjacent.add(ply % 4)
            else:
                assert sample["opponent_policy"] is None
                assert sample["opponent_legal_mask"] is None
                gaps += ply < last
    assert adjacent == {0, 1, 2, 3}
    assert gaps > 0


def test_fast_only_results_are_drained_in_completion_order():
    config = _core.SelfPlayConfig(
        size=3, walls=0, max_plies=3, full_visits=1, full_probability=0
    )
    pool = _core.SelfPlayPool(config, games=2, seed=3)
    initial = _core.GameState(3, 2, 0, 3)
    game_zero = initial.copy()
    game_zero.apply("a1")
    game_one = initial.copy()
    game_one.apply("b2")
    initial_features = initial.features()
    replies = [(game_zero, "c3"), (game_one, "b1")]
    reply_priors = [
        (state.features(), state.action_index(move)) for state, move in replies
    ]

    def scripted(features, mask):
        logits, values = uniform(features, mask)
        for row, planes in enumerate(features):
            if np.array_equal(planes, initial_features):
                move = ("a1", "b2")[row]
                logits[row, initial.action_index(move)] = 100
            for reply_features, index in reply_priors:
                if np.array_equal(planes, reply_features):
                    logits[row, index] = 100
        return logits, values

    _, results = play_pool(pool, 3, scripted, width=2, results=True)
    assert results == [
        {"game_id": 1, "plies": 2, "winner": 1, "samples": []},
        {"game_id": 0, "plies": 3, "winner": None, "samples": []},
    ]


@pytest.mark.parametrize("root", ["puct", "gumbel"])
@pytest.mark.parametrize(("limit", "winner"), [(9, None), (10, 1), (0, 1)])
def test_self_play_counts_the_solved_race_tail(root, limit, winner):
    config = _core.SelfPlayConfig(
        size=5,
        walls=1,
        max_plies=limit,
        full_visits=1,
        full_probability=1,
        root=root,
        solve_races=True,
    )
    initial = _core.GameState(5, 2, 1, limit)
    first = initial.copy()
    first.apply("a1h")
    priors = [(initial, "a1h"), (first, "d4h")]

    def scripted(features, mask):
        logits, values = uniform(features, mask)
        for row, planes in enumerate(features):
            assert planes[10:12].any(), "the race needs no evaluation"
            for state, action in priors:
                if np.array_equal(planes, state.features()):
                    logits[row].fill(-np.inf)
                    logits[row, state.action_index(action)] = 0
                    break
        return logits, values

    batches, (game,) = play_pool(
        _core.SelfPlayPool(config, 1, 43), 5, scripted, results=True
    )
    assert sum(batches) == 3
    assert game["plies"] == (9 if winner is None else 10)
    assert game["winner"] == winner
    assert [sample["ply"] for sample in game["samples"]] == [0, 1]
    for sample, (state, _) in zip(game["samples"], priors, strict=True):
        assert sample["value_category"] == _core.value_index(state, winner)
        assert sample["moves_left"] == pytest.approx(
            (game["plies"] - state.ply) / (limit or 16 * 5)
        )
    expected = [0.5, 0.5, 0, 0, 0] if winner is None else [1, 0, 0, 0, 0]
    np.testing.assert_array_equal(game["samples"][-1]["root_value"], expected)


def test_self_play_finishes_an_initial_race_without_search_or_opening():
    config = _core.SelfPlayConfig(
        size=3, walls=0, solve_races=True, opening_plies=10
    )
    pool = _core.SelfPlayPool(config, 1, 89)
    assert pool.collect(*batch_buffers(3, 1)) == 0
    assert pool.done()
    assert pool.take_results() == [
        {"game_id": 0, "plies": 4, "winner": 1, "samples": []}
    ]


def test_random_openings_record_only_unsolved_positions():
    config = _core.SelfPlayConfig(
        size=3,
        walls=1,
        opening_plies=5,
        solve_races=True,
        max_plies=6,
        full_visits=1,
        full_probability=1,
    )
    pool = _core.SelfPlayPool(config, 60, 53)
    batches, games = play_pool(pool, 3, uniform, results=True)
    lengths = set()
    for game in games:
        samples = game["samples"]
        lengths.add(samples[0]["ply"])
        for sample in samples:
            assert sample["ply"] < game["plies"] <= 6
            assert sample["features"][10:12].any()
            assert sample["legal_mask"].any()
    assert lengths == set(range(6))
    assert sum(batches) <= 2 * sum(len(game["samples"]) for game in games)


@pytest.mark.parametrize(
    ("players", "prediction", "expected"),
    [
        (2, [0.625, 0.125, 0, 0, 0.25], [0.25, 0.75, 0, 0, 0]),
        (
            4,
            [0.125, 0.25, 0.375, 0, 0.25],
            [0.0625, 0.1875, 0.3125, 0.4375, 0],
        ),
    ],
)
def test_sample_root_value_uses_the_search_value_in_relative_seat_order(
    players, prediction, expected
):
    config = _core.SelfPlayConfig(
        size=5,
        players=players,
        walls=1,
        max_plies=2,
        full_visits=1,
        full_probability=1,
    )

    def evaluate(features, mask):
        logits, values = uniform(features, mask)
        values[:] = prediction
        return logits, values

    _, (first, last) = play_pool(
        _core.SelfPlayPool(config, 1, 50), 5, evaluate
    )
    np.testing.assert_array_equal(first["root_value"], expected)
    assert last["value_category"] == 4
    assert last["root_value"].shape == (5,)


@pytest.mark.parametrize("root", ["puct", "gumbel"])
def test_seeded_playout_caps_record_only_full_searches(root):
    def run(probability):
        config = _core.SelfPlayConfig(
            size=5,
            players=4,
            walls=2,
            max_plies=1,
            full_visits=17,
            fast_visits=3,
            full_probability=probability,
            temperature_plies=0,
            root=root,
        )
        return play_pool(_core.SelfPlayPool(config, 24, 66), 5, uniform)[1]

    assert run(0) == []
    assert len(run(1)) == 24
    first, second = run(0.5), run(0.5)
    assert 0 < len(first) == len(second) < 24
    for left, right in zip(first, second, strict=True):
        assert left["value_category"] == right["value_category"] == 4
        assert left["players"] == right["players"] == 4
        assert left["full_search"] and right["full_search"]
        assert left["game_id"] == right["game_id"]
        assert left["ply"] == right["ply"] == 0
        for field in ("features", "legal_mask", "policy"):
            np.testing.assert_array_equal(left[field], right[field])
        assert not left["policy"][left["legal_mask"] == 0].any()
        np.testing.assert_allclose(left["policy"].sum(), 1)
        if root == "puct":
            counts = left["policy"] * 17
            np.testing.assert_allclose(counts, np.rint(counts), atol=1e-6)
        else:
            # Every action ends in a draw here, so the target is uniform.
            legal = left["legal_mask"] != 0
            np.testing.assert_allclose(left["policy"][legal], 1 / legal.sum())


def test_search_supports_visits_and_time_and_snapshots_the_state():
    state = _core.GameState(5, 2, 2)
    board = state.copy()

    def evaluator(features, mask):
        if state.ply == 0:
            state.apply("c2")
        return uniform(features, mask)

    action, counts, values, pv = _core.search(
        state, evaluator, simulations=21, batch_size=4
    )
    assert action == pv[0]
    assert counts.sum() == 21
    assert not counts[~board.policy_mask()].any()
    assert values.shape == (2,)
    for move in pv:
        board.apply(move)

    def slow(features, mask):
        logits, values = uniform(features, mask)
        logits[0, state.action_index("c4")] = 100
        sleep(0.02)
        return logits, values

    for limits in ({}, {"simulations": 21, "depth": 3}):
        action, counts, _, pv = _core.search(state, slow, time_ms=1, **limits)
        assert action == "c4"
        assert pv == ["c4"]
        assert not counts.any()


@pytest.mark.parametrize(
    "limits",
    [{}, {"simulations": 0, "depth": 1}, {"time_ms": -1}, {"depth": 0}],
)
def test_search_requires_a_limit_or_stop_and_rejects_nonpositive_limits(
    limits,
):
    with pytest.raises(ValueError, match="positive"):
        _core.search(_core.GameState(5, 2, 0), uniform, **limits)


def test_search_depth_does_not_count_plies_already_played():
    state = _core.GameState(5, 2, 1)
    state.apply("c2")
    reports = []
    action, counts, _, pv = _core.search(
        state, uniform, depth=3, on_progress=reports.append
    )
    assert action in state.legal_actions()
    assert reports[-1]["depth"] == 3
    assert reports[-1]["visits"] == counts.sum() >= len(pv)


def test_depth_only_batch_search_continues_past_a_solved_pawn_race():
    state = _core.GameState(3, 2, 1)
    state.apply("a1h")
    race = state.action_index("a2h")
    root_features = state.features()
    reports = []

    def evaluate(features, mask):
        assert features[:, 10:12].any(axis=(1, 2, 3)).all()
        logits, values = uniform(features, mask)
        if np.array_equal(features[0], root_features):
            logits.fill(-np.inf)
            logits[0, race] = 0
        return logits, values

    stop = _core.SearchStop()

    def progress(info):
        reports.append(info)
        # Bound the test if the search repeatedly selects the solved child.
        if info["visits"] > 10:
            stop.set()

    _, counts, _, pv = _core.search(
        state,
        evaluate,
        depth=2,
        batch_size=64,
        stop=stop,
        on_progress=progress,
        progress_ms=1,
        virtual_loss=0.3,
        collision_limit=8,
        batch_visit_divisor=32,
    )
    assert reports[-1]["depth"] == 2
    assert reports[-1]["visits"] == counts.sum()
    assert counts[race] == 1
    for action in pv:
        state.apply(action)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("virtual_loss", -0.1),
        ("virtual_loss", 1.1),
        ("virtual_loss", float("nan")),
        ("collision_limit", -2),
        ("batch_visit_divisor", -1),
    ],
)
def test_search_rejects_invalid_batch_settings(setting, value):
    with pytest.raises(ValueError, match=setting):
        _core.search(
            _core.GameState(5, 2, 1),
            uniform,
            simulations=1,
            **{setting: value},
        )


def test_search_grows_batches_with_completed_visits():
    state = _core.GameState(9, 4, 10)
    widths = []

    def evaluate(features, mask):
        widths.append(len(features))
        return uniform(features, mask)

    _, counts, _, _ = _core.search(
        state,
        evaluate,
        simulations=2400,
        batch_size=64,
        c_puct=100,
        virtual_loss=0.3,
        collision_limit=8,
        batch_visit_divisor=32,
    )
    assert widths[0] == 1
    finished = 0
    for width in widths[1:]:
        assert width == min(64, 2400 - finished, max(8, finished // 32))
        finished += width
    assert max(widths) == 64
    assert finished == counts.sum() == 2400


@pytest.mark.parametrize(("limit", "width"), [(7, 1), (8, 2)])
def test_waiting_leaf_spreads_later_descents_until_collision_cutoff(
    limit,
    width,
):
    state = _core.GameState(9, 2, 10)
    stop = _core.SearchStop()
    sizes = []

    def evaluate(features, mask):
        sizes.append(len(features))
        logits, values = uniform(features, mask)
        if len(sizes) == 1:
            choices = np.flatnonzero(mask[0])[:2]
            logits.fill(-np.inf)
            logits[0, choices] = [np.log(4), 0]
        else:
            stop.set()
        return logits, values

    _, counts, _, _ = _core.search(
        state,
        evaluate,
        batch_size=64,
        stop=stop,
        c_puct=2.9,
        fpu_reduction=2,
        virtual_loss=0.3,
        collision_limit=limit,
    )
    # The second move becomes preferable after eight collisions.
    assert sizes == [1, width]
    assert counts.sum() == width


@pytest.mark.parametrize(("loss", "width"), [(0.3, 1), (1.0, 8)])
def test_waiting_visits_count_as_partial_losses_in_value(loss, width):
    state = _core.GameState(9, 2, 10)
    stop = _core.SearchStop()
    sizes = []

    def evaluate(features, mask):
        sizes.append(len(features))
        logits, values = uniform(features, mask)
        if len(sizes) == 1:
            values[0, [1, 4]] = [0.9, 0.1]
        elif len(sizes) == 2:
            values[0, [1, 4]] = [0.75, 0.25]
        else:
            stop.set()
        return logits, values

    _, counts, _, _ = _core.search(
        state,
        evaluate,
        stop=stop,
        batch_size=8,
        c_puct=0,
        fpu_reduction=0.45,
        virtual_loss=loss,
        collision_limit=0,
    )
    assert sizes == [1, 1, width]
    assert counts.sum() == width + 1


@pytest.mark.parametrize("end", ["time", "exception"])
def test_in_flight_batch_with_collisions_handles_time_and_evaluator_failure(
    end,
):
    state = _core.GameState(5, 2, 2)
    sizes = []
    reports = []

    def evaluate(features, mask):
        sizes.append(len(features))
        if len(sizes) == 2:
            if end == "exception":
                raise RuntimeError("evaluation failed")
            sleep(0.21)
        return uniform(features, mask)

    def search(evaluator):
        return _core.search(
            state,
            evaluator,
            simulations=16,
            time_ms=200,
            batch_size=64,
            c_puct=0,
            fpu_reduction=2,
            virtual_loss=0.3,
            collision_limit=8,
            batch_visit_divisor=32,
            on_progress=reports.append,
        )

    if end == "exception":
        with pytest.raises(RuntimeError, match="evaluation failed"):
            search(evaluate)
        assert search(uniform)[1].sum() == 16
    else:
        _, counts, _, _ = search(evaluate)
        assert reports[-1]["visits"] == counts.sum() == 1
        assert reports[-1]["time_ms"] >= 200
    assert sizes == [1, 1]


@pytest.mark.parametrize("collisions", [False, True])
def test_stop_from_another_thread_finishes_the_in_flight_batch(collisions):
    state = _core.GameState(5, 2, 2)
    stop = _core.SearchStop()
    batch_started, stop_set = Event(), Event()
    batch_sizes = []

    def evaluator(features, mask):
        batch_sizes.append(len(features))
        if len(batch_sizes) == 2:
            batch_started.set()
            assert stop_set.wait(5)
        assert len(batch_sizes) <= 2
        return uniform(features, mask)

    def request_stop():
        if batch_started.wait(5):
            stop.set()
            stop_set.set()

    assert not stop.is_set()
    thread = Thread(target=request_stop)
    thread.start()
    settings = (
        {"c_puct": 0, "fpu_reduction": 2, "collision_limit": 8}
        if collisions
        else {}
    )
    try:
        action, counts, _, pv = _core.search(
            state, evaluator, batch_size=16, stop=stop, **settings
        )
    finally:
        thread.join(5)
    assert stop.is_set()
    width = 1 if collisions else 16
    assert batch_sizes == [1, width]
    assert counts.sum() == width
    assert action == pv[0] and action in state.legal_actions()
    stop.clear()
    assert not stop.is_set()


def test_preset_stop_returns_the_highest_prior_legal_action():
    state = _core.GameState(5, 2, 2)
    stop = _core.SearchStop()
    stop.set()

    def evaluator(features, mask):
        logits, values = uniform(features, mask)
        logits[0, state.action_index("c2")] = 100
        return logits, values

    reports = []
    action, counts, _, pv = _core.search(
        state,
        evaluator,
        stop=stop,
        lines=3,
        on_progress=reports.append,
    )
    assert action == "c2"
    assert not counts.any()
    assert pv == [action]
    assert reports[-1]["lines"] == [{"visits": 0, "pv": pv, "value": None}]


def test_search_progress_respects_cadence_and_reports_the_final_result():
    state = _core.GameState(5, 2, 1)
    reports = []
    interval = 20

    def evaluator(features, mask):
        sleep(0.012)
        return uniform(features, mask)

    _, counts, values, pv = _core.search(
        state,
        evaluator,
        simulations=12,
        batch_size=1,
        on_progress=reports.append,
        progress_ms=interval,
    )
    times = [report["time_ms"] for report in reports]
    visits = [report["visits"] for report in reports]
    assert len(reports) >= 3
    assert times == sorted(times) and times[0] >= interval
    periodic_pairs = zip(times[:-2], times[1:-1], strict=True)
    assert all(end - start >= interval for start, end in periodic_pairs)
    assert visits == sorted(visits) and visits[-1] == counts.sum() == 12
    assert reports[-1]["pv"] == pv
    np.testing.assert_array_equal(reports[-1]["value"], values)
    assert all(report["depth"] >= len(report["pv"]) for report in reports)


def test_search_lines_report_child_values_best_first():
    state = _core.GameState(5, 2, 1)
    favored = state.action_index("c2")
    reports = []

    def evaluator(features, mask):
        logits, values = uniform(features, mask)
        logits[:, favored] += 1
        # A pawn off its starting row receives a higher value.
        favored_seat = features[:, :2, 1:-1, :].sum(axis=(2, 3))
        values[:, :2] = (favored_seat + 1) / (
            favored_seat.sum(axis=1, keepdims=True) + 2
        )
        values[:, 4] = 0
        return logits, values

    action, counts, root_value, pv = _core.search(
        state,
        evaluator,
        simulations=400,
        lines=3,
        on_progress=reports.append,
    )
    lines = reports[-1]["lines"]
    assert len(lines) == 3
    assert lines[0]["pv"] == pv and lines[0]["pv"][0] == action
    assert lines[0]["visits"] == counts.max()
    assert lines[1]["value"][0] >= lines[2]["value"][0]
    for line in lines:
        assert line["visits"] >= 400 // 16
        assert line["visits"] == counts[state.action_index(line["pv"][0])]
    assert any(not np.array_equal(line["value"], root_value) for line in lines)


@pytest.mark.parametrize("batch_size", [1, 64])
def test_search_lines_visit_moves_that_a_confident_policy_ignores(batch_size):
    state = _core.GameState(5, 2, 1)
    favored = state.action_index("c2")

    def evaluator(features, mask):
        logits, values = uniform(features, mask)
        logits[:, favored] += 20
        return logits, values

    def lines_of(count):
        reports = []
        action, counts, _, _ = _core.search(
            state,
            evaluator,
            simulations=640,
            batch_size=batch_size,
            collision_limit=8,
            batch_visit_divisor=32,
            lines=count,
            on_progress=reports.append,
        )
        assert action == "c2"
        assert counts.sum() == 640
        return [line["visits"] for line in reports[-1]["lines"]]

    assert len(lines_of(1)) == 1
    visits = lines_of(3)
    assert len(visits) == 3
    assert visits[0] >= 640 * 13 // 16
    assert min(visits) >= 640 // 16 - 8
