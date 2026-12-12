"""Exercise the Python batch protocol and native self-play targets."""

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


def play_pool(pool, size, evaluator, width=8):
    features, mask = batch_buffers(size, width)
    sizes, samples = [], []
    while not pool.done():
        count = pool.collect(features, mask)
        if count:
            sizes.append(count)
            pool.submit(*evaluator(features[:count], mask[:count]))
        else:
            assert pool.done()
        samples.extend(pool.take_samples())
    assert pool.collect(features, mask) == 0
    assert pool.take_samples() == []
    return sizes, samples


def test_pool_rejects_bad_buffers_and_can_retry_invalid_submission():
    config = _core.SelfPlayConfig(size=5, max_plies=2, full_visits=8)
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


def test_pool_batches_distinct_leaves_from_one_tree():
    config = _core.SelfPlayConfig(
        size=5, walls=4, full_visits=12, full_probability=1
    )
    pool = _core.SelfPlayPool(config, games=1, seed=23)
    features, mask = batch_buffers(5, 8)
    assert pool.collect(features, mask) == 1
    pool.submit(*uniform(features[:1], mask[:1]))
    assert pool.collect(features, mask) == 8
    assert len({feature.tobytes() for feature in features}) == 8
    assert mask.any(axis=1).all()
    pool.submit(*uniform(features, mask))


def test_self_play_samples_replay_in_the_canonical_frame():
    config = _core.SelfPlayConfig(
        size=3, walls=0, max_plies=5, full_visits=1, full_probability=1
    )
    pool = _core.SelfPlayPool(config, games=3, seed=2)
    game = _core.GameState(3, 2, 0, 5)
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

    sizes, samples = play_pool(pool, 3, scripted)
    assert sizes[0] == 3
    assert len(samples) == 6
    for index, sample in enumerate(samples):
        state, planes, mask, action = expected[index % len(expected)]
        assert sample["full_search"] and sample["players"] == 2
        np.testing.assert_array_equal(sample["features"], planes)
        np.testing.assert_array_equal(sample["legal_mask"], mask)
        policy = np.zeros_like(mask, dtype=np.float32)
        policy[state.action_index(action)] = 1
        np.testing.assert_array_equal(sample["policy"], policy)
        assert sample["value_category"] == _core.value_index(
            state, game.winner
        )


def test_seeded_playout_caps_record_only_full_searches():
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
        for field in ("features", "legal_mask", "policy"):
            np.testing.assert_array_equal(left[field], right[field])
        assert not left["policy"][left["legal_mask"] == 0].any()
        np.testing.assert_allclose(left["policy"].sum(), 1)
        counts = left["policy"] * 17
        np.testing.assert_allclose(counts, np.rint(counts), atol=1e-6)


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

    action, counts, _, pv = _core.search(state, slow, time_ms=1)
    assert action == "c4"
    assert pv == ["c4"]
    assert not counts.any()
    with pytest.raises(ValueError, match="positive"):
        _core.search(state, evaluator, simulations=21, time_ms=1)
