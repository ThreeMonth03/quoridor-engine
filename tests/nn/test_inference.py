"""Verify the folded evaluator against the unfused search model."""

import importlib

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("quoridor._core", reason="run make build first")
baseline = importlib.import_module("contrib.benchmark.inference")
config = importlib.import_module("quoridor.nn.config")
inference = importlib.import_module("quoridor.nn.inference")
model = importlib.import_module("quoridor.nn.model")
selfplay = importlib.import_module("quoridor.nn.selfplay")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def network():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(55)
        source = model.Network(blocks=2, channels=8)
        for layer in source.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_mean.uniform_(-0.25, 0.25)
                layer.running_var.uniform_(0.5, 1.5)
                layer.weight.uniform_(0.75, 1.25)
                layer.bias.uniform_(-0.25, 0.25)
    return source


def example(size, count):
    rng = np.random.default_rng(29)
    features = rng.standard_normal((count, 16, size, size), dtype=np.float32)
    mask = rng.integers(0, 2, (count, 3 * size**2 + 1), dtype=np.uint8)
    return features, mask


def assert_agreement(actual, expected, mask, atol):
    mask = torch.from_numpy(mask)
    for outputs in (actual, expected):
        assert outputs[0].shape == mask.shape
        assert outputs[1].shape == (len(mask), 5)
    actual_logs = model.masked_log_softmax(torch.from_numpy(actual[0]), mask)
    expected_logs = model.masked_log_softmax(
        torch.from_numpy(expected[0]), mask
    )
    torch.testing.assert_close(actual_logs, expected_logs, rtol=0, atol=atol)
    np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=atol)


@pytest.mark.parametrize(
    ("dtype", "tolerance"), [(torch.float32, 1e-4), (torch.float16, 5e-3)]
)
def test_folded_network_matches_eval_policy_and_value(
    network, dtype, tolerance
):
    folded = inference.FoldedNetwork(network).to(dtype=dtype)
    assert network.training
    assert not any(
        isinstance(layer, torch.nn.BatchNorm2d) for layer in folded.modules()
    )
    assert (
        sum(
            isinstance(layer, torch.nn.Conv2d) and layer.bias is not None
            for layer in folded.trunk.modules()
        )
        == 5
    )
    reference = baseline.AutocastEvaluator(network, torch.device("cpu"))
    with torch.inference_mode():
        for size in (5, 9):
            features, mask = example(size, 3)
            policy, value = folded(torch.from_numpy(features).to(dtype))
            assert policy.dtype == value.dtype == dtype
            actual = policy.float().numpy(), value.float().softmax(1).numpy()
            assert_agreement(
                actual, reference(features, mask), mask, tolerance
            )


def test_cpu_checkpoint_uses_buckets_without_compiling(network, monkeypatch):
    def unexpected_compile(*_args, **_kwargs):
        pytest.fail("CPU inference called torch.compile")

    monkeypatch.setattr(torch, "compile", unexpected_compile)
    checkpoint = {
        "config": {"model": {"blocks": 2, "channels": 8}, "cpu_threads": 1},
        "model": network.state_dict(),
    }
    device = torch.device("cpu")
    evaluator = inference.Evaluator.from_checkpoint(
        checkpoint, device, config.InferenceConfig(True, (2, 4, 8))
    )
    reference = baseline.AutocastEvaluator(network, device)
    batches = []
    hook = evaluator.model.register_forward_pre_hook(
        lambda _, args: batches.append(args[0])
    )
    for count, bucket in ((1, 2), (3, 4), (4, 4), (5, 8), (8, 8), (2, 2)):
        features, mask = example(5, count)
        actual = evaluator(features, mask)
        inputs = batches.pop()
        assert len(inputs) == bucket
        torch.testing.assert_close(inputs[:count], torch.from_numpy(features))
        assert not inputs[count:].count_nonzero()
        assert actual[0].dtype == actual[1].dtype == np.float32
        assert_agreement(actual, reference(features, mask), mask, 1e-4)
    hook.remove()
    with pytest.raises(ValueError, match="exceeds bucket 8"):
        evaluator(*example(5, 9))

    weight = next(evaluator.model.parameters())
    with torch.no_grad():
        network.trunk[1].running_mean.add_(0.5)
        network.value[-1].bias[0].add_(0.5)
    evaluator.refresh(network)
    assert next(evaluator.model.parameters()) is weight
    assert_agreement(
        evaluator(features, mask), reference(features, mask), mask, 1e-4
    )


def test_global_pooling_exports_folded_search_model(tmp_path):
    network = model.Network(blocks=3, channels=8, global_pooling=2).eval()
    assert [
        name
        for name, layer in network.named_modules()
        if isinstance(layer, torch.nn.Linear) and name.endswith("global_pool")
    ] == ["trunk.4.global_pool"]
    with torch.no_grad():
        network.trunk[4].global_pool.weight.fill_(0.05)
        network.trunk[4].global_pool.bias.fill_(0.02)
    folded = inference.FoldedNetwork(network)
    features = torch.from_numpy(example(7, 2)[0])
    board = torch.export.Dim("board", min=3, max=9)
    exported = torch.export.export(
        folded, (features,), dynamic_shapes=({2: board, 3: board},)
    )
    path = tmp_path / "pooled.pt2"
    torch.export.save(exported, path)
    restored = torch.export.load(path).module()
    with torch.inference_mode():
        for size in (5, 7, 9):
            features = torch.from_numpy(example(size, 2)[0])
            torch.testing.assert_close(restored(features), network(features))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compiled"])
def test_cuda_evaluator_reuses_bucket_and_refreshes_weights(network, compile):
    evaluator = inference.Evaluator(
        network, torch.device("cuda"), config.InferenceConfig(compile, (2, 4))
    )
    weight = next(evaluator.model.parameters())
    pointer = weight.data_ptr()
    assert weight.dtype == torch.float16
    assert weight.is_contiguous(memory_format=torch.channels_last)
    reference = baseline.AutocastEvaluator(network, torch.device("cpu"))
    for count in (3, 4, 3, 2, 1, 3):
        features, mask = example(5, count)
        expected = reference(features, mask)
        assert_agreement(evaluator(features, mask), expected, mask, 5e-3)

    with torch.no_grad():
        network.trunk[1].running_mean.add_(0.5)
        network.policy.bias[0].add_(0.5)
        network.value[-1].bias[0].add_(0.5)
    evaluator.refresh(network)
    assert next(evaluator.model.parameters()).data_ptr() == pointer
    expected = reference(features, mask)
    for _ in range(3):
        assert_agreement(evaluator(features, mask), expected, mask, 5e-3)


def test_folded_5x5_self_play_matches_baseline_game_statistics(network):
    settings = config.SelfPlayConfig(
        size=5,
        walls=4,
        max_plies=64,
        games=64,
        pools=2,
        batch_size=32,
        full_visits=16,
        fast_visits=4,
        full_probability=0.25,
    )
    device = torch.device("cpu")
    folded = inference.Evaluator(
        network, device, config.InferenceConfig(batch_buckets=(1, 8, 16, 32))
    )
    old = baseline.AutocastEvaluator(network, device)
    expected = selfplay.self_play(settings, old, np.random.default_rng(55))
    actual = selfplay.self_play(settings, folded, np.random.default_rng(55))
    assert actual.games == expected.games == settings.games
    assert actual.plies / actual.games == pytest.approx(
        expected.plies / expected.games, abs=1
    )
    assert actual.draws == pytest.approx(expected.draws, abs=2)
    assert len(actual.samples) / actual.games == pytest.approx(
        len(expected.samples) / expected.games, abs=1
    )


def test_checkpoint_with_auxiliary_heads_serves_only_search_outputs():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(52)
        source = model.Network(
            blocks=2, channels=8, aux_opponent_policy=True, aux_moves_left=True
        ).eval()
    checkpoint = {
        "config": {
            "model": {
                "blocks": 2,
                "channels": 8,
                "aux_opponent_policy": True,
                "aux_moves_left": True,
            },
            "cpu_threads": 1,
        },
        "model": source.state_dict(),
    }
    device = torch.device("cpu")
    evaluator = inference.Evaluator.from_checkpoint(checkpoint, device)
    features, mask = example(5, 3)
    expected = baseline.AutocastEvaluator(source, device)(features, mask)
    assert_agreement(evaluator(features, mask), expected, mask, 1e-4)
