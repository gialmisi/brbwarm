"""Properties of DTLZ2 as the study reads it.

The problem itself comes from DESDEO and is not re-derived here; what is checked
is that the referential reading laid over it is right (the oracle, the front,
and the claim that its structure differs from the needle's).
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from desdeo.tools.indicators_unary import distance_indicators

from brbwarm.config import FactorGrid
from brbwarm.prior.rules import Referential
from brbwarm.problem.dtlz2 import (
    DISTANCE_OPTIMUM,
    N_OBJECTIVES,
    N_POSITION_VARIABLES,
    DTLZ2Family,
)

GRID = FactorGrid.model_validate(
    yaml.safe_load((Path(__file__).parent / "data" / "problem_grid.yaml").read_text())
)
CELLS = [cell for cell in GRID.cells() if N_POSITION_VARIABLES <= cell.k <= cell.n]
IDS = [f"n{cell.n}-k{cell.k}" for cell in CELLS]


@pytest.fixture(params=CELLS, ids=IDS)
def family(request):
    return DTLZ2Family.from_cell(request.param)


def _rng():
    return np.random.default_rng(0)


def test_the_front_lies_on_the_unit_sphere(family):
    """DTLZ2's front is the positive octant of the unit sphere."""
    front = family.analytic_front(200)
    np.testing.assert_allclose((front**2).sum(axis=1), 1.0, atol=1e-9)
    assert (front >= 0.0).all()


def test_the_pareto_set_maps_onto_the_front(family):
    points = family.analytic_pareto_set(100)
    objectives = family.evaluate(points)
    np.testing.assert_allclose((objectives**2).sum(axis=1), 1.0, atol=1e-9)


def test_the_distance_term_vanishes_exactly_on_the_pareto_set(family):
    points = family.analytic_pareto_set(100)
    np.testing.assert_allclose(family.distance_to_efficient_set(points), 0.0, atol=1e-12)
    assert (points[:, N_POSITION_VARIABLES:] == DISTANCE_OPTIMUM).all()


def test_the_distance_term_is_positive_away_from_it(family):
    if family.n <= N_POSITION_VARIABLES:
        pytest.skip("no distance variables to move")
    points = family.analytic_pareto_set(20)
    points[:, N_POSITION_VARIABLES] = 0.0
    assert (family.distance_to_efficient_set(points) > 0).all()


def test_igd_of_the_front_against_itself_is_zero(family):
    front = family.analytic_front(200)
    assert distance_indicators(front, front).igd == pytest.approx(0.0, abs=1e-12)


def test_a_point_off_the_pareto_set_is_dominated_by_its_projection(family):
    """The distance term scales every objective, so moving onto the set helps all three."""
    if family.n <= N_POSITION_VARIABLES:
        pytest.skip("no distance variables to move")

    drawn = _rng().random((40, family.n))
    projected = drawn.copy()
    projected[:, N_POSITION_VARIABLES:] = DISTANCE_OPTIMUM

    here = family.evaluate(drawn)
    there = family.evaluate(projected)
    penalty = family.distance_to_efficient_set(drawn)

    assert np.all(there <= here + 1e-12)
    moved = penalty > 1e-9
    assert np.all(there[moved] < here[moved] + 1e-12)
    assert np.any(there[moved] < here[moved])


def test_the_efficient_cells_are_those_with_every_distance_variable_medium(family):
    free = set(family.free_variables)
    for cell in family.efficient_cells():
        assert all(
            value is Referential.MEDIUM for index, value in enumerate(cell) if index not in free
        )


def test_there_is_one_efficient_cell_per_position_pattern(family):
    expected = len(Referential) ** len(family.free_variables)
    assert len(family.efficient_cells()) == expected


def test_every_efficient_cell_sits_on_the_pareto_set(family):
    for cell in family.efficient_cells():
        representative = family.cell_representative(cell)
        assert family.distance_to_efficient_set(representative)[0] == pytest.approx(0.0, abs=1e-12)


def test_the_derived_efficient_cells_match_brute_force_dominance(family):
    """The derivation must agree with filtering every cell by dominance."""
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
    assert set(non_dominated) == set(family.efficient_cells())


def test_cell_tuples_are_referential_values_one_per_objective(family):
    for cell in family.efficient_cells():
        tuple_ = family.cell_to_true_tuple(cell)
        assert len(tuple_) == N_OBJECTIVES
        assert all(isinstance(value, Referential) for value in tuple_)


def test_the_position_variables_are_free(family):
    assert family.free_variables == tuple(range(min(N_POSITION_VARIABLES, family.k)))
    assert set(family.slaved_variables) == set(family.key_variables) - set(family.free_variables)


def test_a_comment_on_position_variables_alone_carries_no_information():
    """Every band of them is efficient, so naming one excludes nothing.

    On the needle a comment about the free variable does narrow the region; here
    it only says which trade-off is wanted, which is why DTLZ2's ignorance axis
    should not start paying off until a distance variable is named.
    """
    family = DTLZ2Family(n=8, k=5)
    projected = {
        tuple(cell[index] for index in family.free_variables) for cell in family.efficient_cells()
    }
    assert len(projected) == len(Referential) ** len(family.free_variables)


def test_naming_a_distance_variable_does_carry_information():
    family = DTLZ2Family(n=8, k=5)
    first_slaved = family.slaved_variables[0]
    values = {cell[first_slaved] for cell in family.efficient_cells()}
    assert values == {Referential.MEDIUM}


def test_the_desdeo_problem_is_reused_not_rebuilt(family):
    assert family.desdeo_problem() is family.desdeo_problem()


def test_evaluation_agrees_with_the_desdeo_problem_it_came_from(family):
    import polars as pl
    from desdeo.problem.evaluator import PolarsEvaluator

    drawn = _rng().random((16, family.n))
    symbols = [f"x_{index + 1}" for index in range(family.n)]
    expected = (
        PolarsEvaluator(family.desdeo_problem())
        .evaluate(pl.DataFrame(drawn, schema=symbols, orient="row"))
        .select("f_1", "f_2", "f_3")
        .to_numpy()
    )
    np.testing.assert_allclose(family.evaluate(drawn), expected)


def test_the_weights_a_cell_carries_for_another_problem_are_read_past():
    """A cell keeps one shape whatever problem it describes."""
    from brbwarm.config import FactorCell

    cell = FactorCell(
        n=8,
        k=5,
        **{"lambda": 99.0},
        epsilon=99.0,
        quality=1.0,
        regions=1,
        population=21,
        addressed=3,
        budget=10,
    )
    family = DTLZ2Family.from_cell(cell)
    assert (family.n, family.k) == (8, 5)


@pytest.mark.parametrize(
    ("n", "k", "match"),
    [
        (2, 2, "n must be at least 3"),
        (8, 1, r"k must be in \[2, 8\]"),
        (8, 9, r"k must be in \[2, 8\]"),
    ],
)
def test_inconsistent_dimensions_are_rejected(n, k, match):
    with pytest.raises(ValueError, match=match):
        DTLZ2Family(n=n, k=k)


def test_a_wrong_width_decision_vector_is_rejected(family):
    with pytest.raises(ValueError, match="Expected"):
        family.evaluate(np.zeros(family.n + 1))


@pytest.mark.parametrize("num_points", [0, -1])
def test_a_nonpositive_point_count_is_rejected(family, num_points):
    with pytest.raises(ValueError, match="num_points must be positive"):
        family.analytic_pareto_set(num_points)
