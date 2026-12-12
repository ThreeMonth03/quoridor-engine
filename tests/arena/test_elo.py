"""Verify fitted ratings, confidence intervals, and partial schedules."""

from math import log, log10, sqrt

import pytest

from quoridor.arena.elo import PairCounts, fit_elo


def test_synthetic_ratings_with_draws():
    names = ["anchor", "twice", "four_times"]
    pairs = [
        PairCounts("anchor", "twice", 22, 16, 52),
        PairCounts("twice", "four_times", 24, 12, 54),
        PairCounts("anchor", "four_times", 12, 12, 66),
    ]
    anchor, twice, four_times = fit_elo(names, pairs, anchor="anchor")
    assert (anchor.elo, anchor.confidence, anchor.status) == (0, 0, "anchor")
    assert twice.elo == pytest.approx(400 * log10(2))
    assert four_times.elo == pytest.approx(400 * log10(4))
    assert twice.confidence > 0
    assert four_times.confidence > 0


def test_confidence_matches_binomial_information():
    names = ["anchor", "equal"]
    pairs = [PairCounts("anchor", "equal", 25, 50, 25)]
    rating = fit_elo(names, pairs, anchor="anchor")[1]
    assert rating.elo == pytest.approx(0)
    assert rating.confidence == pytest.approx(
        1.95996398454 * 400 / (log(10) * sqrt(100 * 0.25))
    )


def test_one_way_and_disconnected_results_have_no_finite_rating():
    names = ["anchor", "only_wins", "only_losses", "absent"]
    pairs = [
        PairCounts("anchor", "only_wins", losses=10),
        PairCounts("anchor", "only_losses", wins=12),
    ]
    ratings = fit_elo(names, pairs, anchor="anchor")
    assert [rating.status for rating in ratings] == [
        "anchor",
        "unbounded",
        "unbounded",
        "unrated",
    ]
    assert all(rating.elo is None for rating in ratings[1:])


def test_directly_one_sided_pairs_can_have_finite_ratings():
    names = ["anchor", "second", "third"]
    counts = [
        PairCounts("anchor", "second", wins=20),
        PairCounts("second", "third", wins=20),
        PairCounts("third", "anchor", wins=20),
    ]
    assert [
        rating.elo for rating in fit_elo(names, counts, anchor="anchor")
    ] == [
        0,
        0,
        0,
    ]
