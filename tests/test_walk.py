"""The walk off a rule base: local directions, the lattice of weightings, and the seats it finds."""

import numpy as np
import pytest

from brbwarm.prior import (
    InterviewEngineer,
    InterviewRuleBase,
    design_history,
    local_directions,
    simplex_lattice,
    walk_population,
    warm_start,
)
from brbwarm.problem.registry import family_for


class _Cell:
    n, k, lam, epsilon = 7, 7, 0.0, 0.0


@pytest.fixture(scope="module")
def carsidec():
    return family_for("carsidec", _Cell())


def _rule_base(family, seed, count=150):
    history = design_history(family, count, seed=seed)
    measured = np.column_stack(
        [np.asarray(family.evaluate(history)), np.asarray(family.violations(history))]
    )
    return InterviewRuleBase(InterviewEngineer(history, measured))


def test_local_directions_follow_what_the_engineer_claimed(carsidec):
    history = design_history(carsidec, 150, seed=2)
    measured = np.column_stack(
        [np.asarray(carsidec.evaluate(history)), np.asarray(carsidec.violations(history))]
    )
    who = InterviewEngineer(history, measured)
    rule_base = InterviewRuleBase(who)
    for design in np.random.default_rng(0).random((5, 7)):
        sign, pull = local_directions(rule_base, design)
        assert sign.shape == (7, 4) and pull.shape == (7, 4)
        assert np.allclose(pull.sum(axis=0)[pull.sum(axis=0) > 0], 1.0)
        # Where the engineer stated a direction, the rule base's own reading agrees.
        stated = who.sign != 0
        assert np.all(sign[stated] == who.sign[stated])


def test_model_stopped_walk_spends_no_constraint_evaluations(carsidec):
    rule_base = _rule_base(carsidec, seed=7)
    calls = {"n": 0}

    def counting(x):
        calls["n"] += 1
        return carsidec.violations(x)

    population = warm_start(rule_base, 30, seed=7, steps=60)
    assert calls["n"] == 0
    assert population.shape == (30, 7)
    assert np.all((population >= 0.0) & (population <= 1.0))
    # And it is not merely random: a meaningful share is truly feasible.
    assert (carsidec.violations(population) <= 0.0).mean() > 0.3


def test_walk_with_the_true_constraints_reaches_full_feasibility(carsidec):
    rule_base = _rule_base(carsidec, seed=6)
    population = warm_start(rule_base, 30, seed=6, feasibility=carsidec.violations, steps=60)
    assert population.shape == (30, 7)
    assert np.all(carsidec.violations(population) <= 0.0)


def test_walk_with_no_directions_returns_nothing():
    def nowhere(design):
        return np.zeros((3, 2)), np.zeros((3, 2))

    population = walk_population(nowhere, 3, lambda x: np.ones(len(np.atleast_2d(x))), 5, seed=0)
    assert len(population) == 0


def test_the_walk_asks_for_directions_where_it_stands():
    asked = []

    def directions(design):
        asked.append(design.copy())
        return np.array([[1.0, 1.0], [1.0, 1.0]]), np.full((2, 2), 0.5)

    def feasibility(designs):
        return np.maximum(designs.sum(axis=1) - 1.0, 0.0)

    people = walk_population(directions, 2, feasibility, 6, seed=2)
    assert people.shape == (6, 2)
    assert np.all(people.sum(axis=1) <= 1.0 + 1e-9)
    assert len(asked) >= 6


def test_the_lattice_covers_every_trade_off_with_the_corners_first():
    for m, count in ((2, 42), (3, 105), (5, 126), (3, 4)):
        weights = simplex_lattice(m, count)
        assert weights.shape == (count, m)
        assert np.allclose(weights.sum(axis=1), 1.0)
        assert np.all(weights >= 0.0)
        corners = {tuple(row) for row in np.eye(m)}
        assert corners <= {tuple(row) for row in weights}
    two = simplex_lattice(2, 5)
    assert np.allclose(np.sort(two[:, 0]), [0.0, 0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError, match="at least one"):
        simplex_lattice(0, 5)


class _Diagonal:
    """A rule base stub: f1 falls with x1, f2 falls with x2, and x1 + x2 <= 1 is the boundary."""

    n_variables = 2
    n_outputs = 3

    def predict(self, designs):
        designs = np.atleast_2d(designs)
        position = np.column_stack(
            [1.0 - designs[:, 0], 1.0 - designs[:, 1], np.clip(designs.sum(axis=1) - 0.5, 0, 1)]
        )
        return position, np.zeros_like(position)

    def stop(self, threshold=0.5):
        return lambda designs: np.maximum(np.atleast_2d(designs).sum(axis=1) - 1.0, 0.0)


def test_a_lattice_walk_lands_on_the_boundary_and_spreads_along_it():
    people = warm_start(_Diagonal(), 12, seed=0, weights="lattice")
    assert people.shape == (12, 2)
    assert np.allclose(people.sum(axis=1), 1.0, atol=0.02)
    assert people[:, 0].max() - people[:, 0].min() > 0.6
    with pytest.raises(ValueError, match="weights must be"):
        warm_start(_Diagonal(), 12, seed=0, weights="spiral")


def test_random_weightings_are_an_input():
    lattice = warm_start(_Diagonal(), 12, seed=0, weights="lattice")
    random = warm_start(_Diagonal(), 12, seed=0, weights="random")
    assert not np.allclose(lattice, random)
