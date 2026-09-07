"""The rank correlation, the memberships, and the evidential combination."""

import numpy as np
import pytest
from scipy.stats import spearmanr

from brbwarm.prior import evidential, memberships, spearman_columns


def test_spearman_matches_scipy_including_ties():
    g = np.random.default_rng(0)
    x = g.random((200, 3))
    y = np.column_stack([x[:, 1] + 0.1 * g.random(200), g.random(200)])
    y[::7, 0] = 0.3  # ties
    mine = spearman_columns(x, y)
    for i in range(3):
        for j in range(2):
            assert mine[i, j] == pytest.approx(spearmanr(x[:, i], y[:, j]).statistic, abs=1e-9)


def test_a_constant_column_correlates_with_nothing():
    x = np.random.default_rng(1).random((100, 3))
    assert np.all(spearman_columns(x, np.zeros((100, 1))) == 0.0)


def test_memberships_are_normalised_and_peak_at_the_point():
    points = np.array([0.0, 0.5, 1.0])
    member = memberships(np.array([0.0, 0.5, 1.0, 0.25]), points, 0.6)
    assert member.shape == (4, 3)
    assert np.allclose(member.sum(axis=1), 1.0)
    assert member[0].argmax() == 0 and member[1].argmax() == 1 and member[2].argmax() == 2


def test_evidential_combination_is_the_desdeo_brb_one_and_keeps_ignorance():
    from desdeo_brb.inference import compute_combined_belief_degrees

    g = np.random.default_rng(2)
    weights = g.random((6, 4))
    weights /= weights.sum(axis=1, keepdims=True)
    beliefs = g.random((4, 3))
    beliefs /= beliefs.sum(axis=1, keepdims=True)
    beliefs *= g.uniform(0.3, 0.9, (4, 1))
    combined = evidential(weights, beliefs)
    assert np.allclose(combined, compute_combined_belief_degrees(beliefs, weights), atol=1e-12)
    assert np.all(combined.sum(axis=1) < 1.0)
    # A design activating no rule gets no belief at all.
    silent = evidential(np.zeros((1, 4)), beliefs)
    assert np.all(silent == 0.0)
