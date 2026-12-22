"""Check the fitted score mapping and the probabilities exposed per seat."""

import pytest

from quoridor.qtp import Info
from quoridor.ui.probability import seat_probabilities, win_probability


@pytest.mark.parametrize(
    ("players", "expected"), [(2, 0.573352), (4, 0.457477)]
)
def test_hundredths_of_a_step_use_the_fitted_mapping(players, expected):
    assert win_probability(players, "cp", 100) == pytest.approx(
        expected, abs=1e-6
    )
    assert win_probability(players, "cp", -100) < win_probability(
        players, "cp", 0
    )
    assert win_probability(players, "cp", -(10**9)) == 0
    assert win_probability(players, "cp", 10**9) == 1
    assert win_probability(players, None, None) is None


@pytest.mark.parametrize(
    ("players", "seat", "kind", "expected"),
    [
        (2, 1, "win", [0, 1]),
        (2, 0, "loss", [0, 1]),
        (4, 2, "win", [0, 0, 1, 0]),
        (4, 2, "loss", [1 / 3, 1 / 3, 0, 1 / 3]),
    ],
)
def test_mates_override_the_logistic_curve(players, seat, kind, expected):
    assert seat_probabilities(players, seat, Info(3, kind, 3)) == expected


@pytest.mark.parametrize(("players", "chance"), [(2, 0.7), (4, 0.65)])
def test_network_scores_are_scaled_outcome_shares(players, chance):
    probabilities = seat_probabilities(
        players, 1, Info(3, "cp", 40), network=True
    )
    assert probabilities[1] == pytest.approx(chance)
    assert sum(probabilities) == pytest.approx(1)
