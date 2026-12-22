"""Check board-size independence and masking of policy logits."""

import importlib

import pytest

torch = pytest.importorskip("torch")
model = importlib.import_module("quoridor.nn.model")


def test_network_shapes_and_policy_layout():
    network = model.Network(blocks=2, channels=8).eval()
    with torch.inference_mode():
        network.policy.weight.zero_()
        network.policy.bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
        network.pass_logit.weight.zero_()
        network.pass_logit.bias.fill_(4.0)
        for size in (3, 4, 5, 9):
            policy, value = network(torch.zeros(2, 16, size, size))
            assert policy.shape == (2, 3 * size**2 + 1)
            assert value.shape == (2, 5)
            expected = torch.tensor(
                [1.0] * size**2 + [2.0] * size**2 + [3.0] * size**2 + [4.0]
            )
            torch.testing.assert_close(policy, expected.expand_as(policy))


def test_policy_loss_excludes_illegal_actions_and_terminal_rows():
    policy = torch.tensor(
        [[0.0, 1000.0, 0.0], [float("nan"), 3.0, 0.0]], requires_grad=True
    )
    mask = torch.tensor([[1, 0, 1], [0, 0, 0]], dtype=torch.uint8)
    visits = torch.tensor([[0.75, 0.0, 0.25], [0.0, 0.0, 0.0]])
    outcome = torch.tensor([0, 4])
    value = torch.zeros((2, 5), requires_grad=True)

    probability = model.masked_log_softmax(policy, mask).exp()
    expected = torch.tensor([[0.5, 0.0, 0.5], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(probability, expected)
    losses = model.training_loss(policy, value, mask, visits, outcome)
    torch.testing.assert_close(losses.policy, torch.tensor(2.0).log())
    torch.testing.assert_close(losses.policy_entropy, torch.tensor(2.0).log())
    torch.testing.assert_close(losses.value, torch.tensor(5.0).log())
    torch.testing.assert_close(losses.value_accuracy, torch.tensor(0.5))
    losses.total.backward()
    expected_grad = torch.tensor([[-0.25, 0.0, 0.25], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(policy.grad, expected_grad)
    assert torch.isfinite(value.grad).all()


def test_mixed_value_loss_uses_final_result_for_missing_search_values():
    logits = torch.tensor(
        [[2.0, 1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0]]
    )
    logits.requires_grad_()
    outcome = torch.tensor([1, 1])
    roots = torch.tensor(
        [[0.75, 0.25, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    policy = torch.zeros(2, 1)
    mix = 0.4
    losses = model.training_loss(
        policy,
        logits,
        torch.ones_like(policy),
        torch.ones_like(policy),
        outcome,
        root_value=roots,
        value_mix=mix,
    )
    target = torch.tensor(
        [[0.3, 0.7, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]
    )
    torch.testing.assert_close(
        losses.value, -(target * logits.log_softmax(dim=1)).sum() / 2
    )
    torch.testing.assert_close(
        losses.value_result, -logits.log_softmax(dim=1)[:, 1].mean()
    )
    assert losses.value_accuracy.item() == 0.5
    losses.total.backward()
    torch.testing.assert_close(
        logits.grad, (logits.detach().softmax(dim=1) - target) / 2
    )


def test_opponent_policy_loss_uses_reply_mask_and_ignores_missing_rows():
    logits = torch.tensor(
        [[0.0, 1000.0, 0.0], [float("nan"), 3.0, 0.0]], requires_grad=True
    )
    mask = torch.tensor([[1, 0, 1], [0, 0, 0]], dtype=torch.uint8)
    target = torch.tensor([[0.75, 0.0, 0.25], [0.0, 0.0, 0.0]])
    loss = model.opponent_policy_loss(logits, mask, target)
    torch.testing.assert_close(loss, torch.tensor(2.0).log())
    loss.backward()
    torch.testing.assert_close(
        logits.grad, torch.tensor([[-0.25, 0.0, 0.25], [0.0, 0.0, 0.0]])
    )
    assert model.opponent_policy_loss(logits, mask * 0, target * 0) == 0


def test_moves_left_loss_regresses_sigmoid_and_ignores_missing_rows():
    logits = torch.tensor([0.0, float("nan")], requires_grad=True)
    target = torch.tensor([0.25, -1.0])
    loss = model.moves_left_loss(logits, target)
    torch.testing.assert_close(loss, torch.tensor(0.0625))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([0.125, 0.0]))
    assert model.moves_left_loss(logits, torch.full_like(target, -1)) == 0
