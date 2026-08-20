"""Properties of the problem family, asserted across a matrix of parameters.

The parameter combinations come from ``tests/data/problem_grid.yaml`` rather
than from literals here, and within each combination Hypothesis generates the
decision vectors. So the claims below are made about the family, not about one
setting that happens to work.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from desdeo.tools.indicators_unary import distance_indicators
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from brbwarm.config import FactorGrid
from brbwarm.prior.rules import Referential
from brbwarm.problem.family import FILLER_OPTIMUM, MAX_FILLER_PENALTY, ProblemFamily
from brbwarm.problem.oracle import classify

GRID = FactorGrid.model_validate(
    yaml.safe_load((Path(__file__).parent / "data" / "problem_grid.yaml").read_text())
)
CELLS = [cell for cell in GRID.cells() if cell.k <= cell.n]
IDS = [f"n{c.n}-k{c.k}-lam{c.lam}-eps{c.epsilon}" for c in CELLS]

# Hypothesis draws the decision vectors; the outer parametrize supplies the
# problem. Function-scoped fixtures are not involved, so the health check that
# guards against them does not apply.
SETTINGS = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@pytest.fixture(params=CELLS, ids=IDS)
def family(request):
    return ProblemFamily.from_cell(request.param)


def _unit(n):
    """Decision vectors uniformly over the unit cube."""
    return st.lists(st.floats(0.0, 1.0), min_size=n, max_size=n).map(np.asarray)


def test_the_pareto_set_maps_exactly_onto_the_front(family):
    points = family.analytic_pareto_set(50)
    np.testing.assert_allclose(family.evaluate(points), family.analytic_front(50), atol=1e-12)


def test_needle_points_with_arbitrary_filler_land_within_epsilon_of_the_front(family):
    @SETTINGS
    @given(t=st.floats(0.0, 1.0), filler=st.floats(0.0, 1.0))
    def check(t, filler):
        point = np.full(family.n, filler)
        point[: family.k] = t
        on_front = np.array([t, 1.0 - t, (2.0 * t - 1.0) ** 2])
        deviation = family.evaluate(point)[0] - on_front
        assert np.all(deviation >= -1e-12)
        assert np.all(deviation <= family.epsilon * MAX_FILLER_PENALTY + 1e-12)

    check()


def test_points_off_the_needle_are_dominated_by_their_projection(family):
    @SETTINGS
    @given(x=_unit(family.n))
    def check(x):
        projection = np.full(family.n, FILLER_OPTIMUM)
        projection[: family.k] = x[0]

        here = family.evaluate(x)[0]
        there = family.evaluate(projection)[0]
        penalty = family.lam * family.coupling(x)[0] + family.epsilon * family.filler(x)[0]

        # The projection shares x_1, so the h terms agree and only the penalty
        # separates them: it weakly dominates always, strictly whenever the
        # point carries any penalty at all.
        assert np.all(there <= here + 1e-12)
        if penalty > 1e-9:
            assert np.all(there < here)

    check()


def test_the_penalty_terms_vanish_only_on_the_needle(family):
    @SETTINGS
    @given(x=_unit(family.n))
    def check(x):
        assert family.coupling(x)[0] >= 0.0
        assert family.filler(x)[0] >= 0.0

    check()

    on_needle = family.analytic_pareto_set(20)
    np.testing.assert_allclose(family.coupling(on_needle), 0.0, atol=1e-12)
    np.testing.assert_allclose(family.filler(on_needle), 0.0, atol=1e-12)


def test_efficient_cells_are_exactly_the_diagonal_ones(family):
    assert set(family.efficient_cells()) == {(value,) * family.k for value in Referential}


def test_every_efficient_cell_sits_on_the_needle(family):
    for cell in family.efficient_cells():
        representative = family.cell_representative(cell)
        assert family.coupling(representative)[0] == pytest.approx(0.0, abs=1e-12)
        assert family.filler(representative)[0] == pytest.approx(0.0, abs=1e-12)


def test_the_needle_passes_through_every_efficient_cell(family):
    """Each efficient cell is visited by the needle, and no band is missed."""
    visited = set()
    for point in family.analytic_pareto_set(300):
        visited.add(tuple(classify(point[: family.k])))
    assert visited == set(family.efficient_cells())


def test_the_derived_efficient_cells_match_brute_force_dominance(family):
    """The analytic derivation agrees with filtering every cell by dominance."""
    cells = family.all_cells()
    objectives = np.stack([family.cell_to_true_objectives(cell) for cell in cells])

    non_dominated = []
    for index, cell in enumerate(cells):
        others = np.delete(objectives, index, axis=0)
        dominated = np.any(
            np.all(others <= objectives[index] + 1e-12, axis=1)
            & np.any(others < objectives[index] - 1e-12, axis=1)
        )
        if not dominated:
            non_dominated.append(cell)

    if family.lam > 0:
        assert set(non_dominated) == set(family.efficient_cells())
    else:
        # With the coupling inert every cell sharing an x_1 band ties, so the
        # diagonal cells survive but are no longer the only survivors.
        assert set(family.efficient_cells()) <= set(non_dominated)


def test_cell_tuples_are_referential_values_one_per_objective(family):
    for cell in family.all_cells():
        tuple_ = family.cell_to_true_tuple(cell)
        assert len(tuple_) == 3
        assert all(isinstance(value, Referential) for value in tuple_)


def test_igd_of_the_front_against_itself_is_zero(family):
    front = family.analytic_front(200)
    assert distance_indicators(front, front).igd == pytest.approx(0.0, abs=1e-12)


def test_igd_shrinks_as_a_set_approaches_the_front(family):
    front = family.analytic_front(200)
    reference = family.analytic_front(50)
    far = reference + 0.5
    near = reference + 0.01
    assert distance_indicators(near, front).igd < distance_indicators(far, front).igd


def test_the_front_does_not_depend_on_lambda_or_epsilon():
    """Only the difficulty changes with the weights; the front stays put."""
    base = ProblemFamily(n=6, k=3, lam=0.0, epsilon=0.0).analytic_front(50)
    for lam, epsilon in [(2.0, 0.0), (0.0, 0.05), (10.0, 0.5)]:
        other = ProblemFamily(n=6, k=3, lam=lam, epsilon=epsilon).analytic_front(50)
        np.testing.assert_allclose(other, base)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n": 5, "k": 1, "lam": 1.0, "epsilon": 0.0}, "at least 2"),
        ({"n": 2, "k": 3, "lam": 1.0, "epsilon": 0.0}, "at least k"),
        ({"n": 5, "k": 2, "lam": -1.0, "epsilon": 0.0}, "non-negative"),
    ],
)
def test_inconsistent_parameters_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ProblemFamily(**kwargs)


def test_a_wrong_width_decision_vector_is_rejected(family):
    with pytest.raises(ValueError, match="Expected"):
        family.evaluate(np.zeros(family.n + 1))
