"""Exercise encoding into caller-owned NumPy arrays."""

import pytest

np = pytest.importorskip("numpy", reason="NN arrays require NumPy")
_core = pytest.importorskip(
    "quoridor._core", reason="quoridor._core is unavailable (run make build)"
)


def buffers(count: int, mask_dtype="bool"):
    return (
        np.full((count, 16, 5, 5), -17, dtype=np.float32),
        np.ones((count, 76), dtype=mask_dtype),
    )


@pytest.mark.parametrize("mask_dtype", ["bool", "uint8"])
def test_batch_fills_buffers_for_mixed_positions(mask_dtype: str):
    south = _core.GameState(5, 2, 10)
    north = south.copy()
    north.apply("c2")
    west = _core.GameState(5, 4, 5, 1)
    west.apply("b1h")
    states = [south, north, west, north]
    features, mask = buffers(len(states), mask_dtype)

    assert _core.encode_batch(states, features, mask) is None
    np.testing.assert_array_equal(
        features, [state.features() for state in states]
    )
    np.testing.assert_array_equal(
        mask, [state.policy_mask() for state in states]
    )
    assert mask.dtype == np.dtype(mask_dtype)
    assert not mask[2].any()
    np.testing.assert_array_equal(
        _core.mirror_features(features),
        [_core.mirror_features(state.features()) for state in states],
    )


def test_batch_accepts_empty_buffers():
    features, mask = buffers(0)
    assert _core.encode_batch([], features, mask) is None
    assert _core.mirror_features(features).shape == features.shape


@pytest.mark.parametrize(
    "invalid_pair",
    [
        lambda features, mask: (features.astype(np.float64), mask),
        lambda features, mask: (features.astype(">f4"), mask),
        lambda features, mask: (features, mask.astype(np.int8)),
        lambda features, mask: (features[0], mask),
        lambda features, mask: (features[:, :-1], mask),
        lambda features, mask: (features, mask[:, :-1].copy()),
        lambda features, mask: (features[..., ::-1], mask),
        lambda features, mask: (features, mask[..., ::-1]),
        lambda features, mask: (
            features,
            np.broadcast_to(mask[0], mask.shape),
        ),
        lambda features, mask: (features.tolist(), mask),
    ],
)
def test_batch_rejects_invalid_outputs_before_writing(invalid_pair):
    state = _core.GameState(5, 2, 10)
    features, mask = buffers(1)
    with pytest.raises(ValueError):
        _core.encode_batch([state], *invalid_pair(features, mask))
    assert np.all(features == -17)
    assert mask.all()


def test_batch_rejects_unaligned_and_overlapping_arrays():
    states = [_core.GameState(5, 2, 10)]
    features, mask = buffers(1)
    unaligned = np.ndarray(
        features.shape,
        dtype=features.dtype,
        buffer=bytearray(features.nbytes + 1),
        offset=1,
    )
    overlapping = features.view(np.uint8).reshape(1, -1)[:, : mask.size]
    with pytest.raises(ValueError, match="aligned"):
        _core.encode_batch(states, unaligned, mask)
    with pytest.raises(ValueError, match="disjoint"):
        _core.encode_batch(states, features, overlapping)
    assert np.all(features == -17)
    assert mask.all()


def test_batch_rejects_invalid_states_before_writing():
    state = _core.GameState(5, 2, 10)
    other_size = _core.GameState(7, 2, 10)
    features, mask = buffers(2)
    for invalid in (other_size, None):
        with pytest.raises(ValueError):
            _core.encode_batch([state, invalid], features, mask)
        assert np.all(features == -17)
        assert mask.all()
