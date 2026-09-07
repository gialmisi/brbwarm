"""The design history the engineer answers from."""

import numpy as np

from brbwarm.prior import design_history
from brbwarm.problem.registry import family_for


class _Cell:
    def __init__(self, n):
        self.n, self.k, self.lam, self.epsilon = n, n, 0.0, 0.0


def test_the_history_keeps_the_better_share_of_a_modest_number_of_attempts():
    """The attempts are the first count / keep_share feasible draws, ranked, and the best keep_share kept."""
    family = family_for("rocket", _Cell(4))
    half = design_history(family, 100, seed=5, keep_share=0.5, failed_share=0.3)
    everything = design_history(family, 100, seed=5, keep_share=1.0, failed_share=0.3)
    assert half.shape == (100, 4) and everything.shape == (100, 4)
    # With no selection, the seventy successes are the first seventy feasible draws, in merit order.
    generator = np.random.default_rng(5)
    generator.random((30, 4))  # the raw attempts are drawn first
    generator.random(family.n_objectives)  # then the weighting of the objectives
    draws = generator.random((5000, 4))
    feasible = draws[np.asarray(family.violations(draws)) <= 0.0]
    as_rows = lambda a: sorted(map(tuple, np.round(a, 12)))  # noqa: E731
    assert as_rows(everything[:70]) == as_rows(feasible[:70])
    # With selection, the seventy are a subset of the first hundred and forty feasible draws, not of all five thousand.
    first = feasible[:140]
    assert all(any(np.allclose(row, cand) for cand in first) for row in half[:70])
    assert not np.allclose(half[:70], everything[:70])


def test_the_batch_size_does_not_change_the_history():
    family = family_for("rocket", _Cell(4))
    assert np.allclose(
        design_history(family, 100, seed=3, batch=5000),
        design_history(family, 100, seed=3, batch=300),
    )


def test_a_smaller_keep_share_does_not_shorten_the_history():
    family = family_for("truss", _Cell(3))
    assert len(design_history(family, 40, seed=1, keep_share=0.5)) == 40
    assert len(design_history(family, 40, seed=1, keep_share=0.25)) == 40


def test_the_history_holds_failures_on_a_constrained_problem():
    family = family_for("carsidec", _Cell(7))
    history = design_history(family, 100, seed=1)
    broken = np.asarray(family.violations(history)) > 0.0
    assert len(history) == 100
    # The raw thirty percent are uniform draws; most of them break a constraint on this problem.
    assert broken.sum() >= 15
    assert not broken[:70].any()
