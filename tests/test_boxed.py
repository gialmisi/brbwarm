"""The unit-cube reading laid over a real engineering problem.

The problem itself comes from DESDEO and is not re-derived here. What is checked
is that the affine map between the unit cube and the problem's own units is
faithful, that the referential reading over it is right, and that the parts a
real problem cannot supply fail loudly rather than returning something invented.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import pytest
from desdeo.problem.evaluator import PolarsEvaluator
from desdeo.problem.testproblems import car_side_impact, vehicle_crashworthiness

from brbwarm.problem.boxed import N_OBJECTIVES, BoxedProblem
from brbwarm.problem.registry import CRASHWORTHINESS, available_problems, family_for

# The problem's own dimensions, stated once so a change in DESDEO shows up as a
# failure here rather than as a silently different sweep.
N_VARIABLES = 5
LOWER, UPPER = 1.0, 3.0


@dataclass(frozen=True)
class Cell:
    """The bit of a factor cell a problem reads."""

    n: int
    k: int
    lam: float = 0.0
    epsilon: float = 0.0


def _family(k: int = N_VARIABLES) -> BoxedProblem:
    return BoxedProblem(CRASHWORTHINESS, vehicle_crashworthiness, k=k)


def test_registered():
    assert CRASHWORTHINESS in available_problems()
    family = family_for(CRASHWORTHINESS, Cell(n=N_VARIABLES, k=3))
    assert family.n == N_VARIABLES
    assert family.k == 3


def test_the_problem_is_read_on_the_unit_cube():
    """Every variable of the restated problem runs from zero to one."""
    problem = _family().desdeo_problem()

    assert len(problem.variables) == N_VARIABLES
    for variable in problem.variables:
        assert variable.lowerbound == 0.0
        assert variable.upperbound == 1.0


def test_evaluation_matches_desdeo_in_its_own_units():
    """The affine map must not perturb the objectives it feeds.

    Evaluating on the unit cube and evaluating the mapped points against
    DESDEO's own problem are the same computation stated twice, so they should
    agree exactly rather than closely.
    """
    family = _family()
    rng = np.random.default_rng(0)
    unit = rng.random((200, N_VARIABLES))

    ours = family.evaluate(unit)

    evaluator = PolarsEvaluator(vehicle_crashworthiness())
    frame = pl.DataFrame(
        family.to_units(unit),
        schema=[f"x_{index + 1}" for index in range(N_VARIABLES)],
        orient="row",
    )
    theirs = frame.pipe(evaluator.evaluate).select(["f_1", "f_2", "f_3"]).to_numpy()

    np.testing.assert_array_equal(ours, theirs)


def test_the_map_covers_the_whole_box():
    """The corners of the cube are the corners of the box, not a subset of it."""
    family = _family()

    np.testing.assert_allclose(family.to_units(np.zeros(N_VARIABLES))[0], LOWER)
    np.testing.assert_allclose(family.to_units(np.ones(N_VARIABLES))[0], UPPER)


def test_the_map_round_trips():
    family = _family()
    rng = np.random.default_rng(1)
    unit = rng.random((50, N_VARIABLES))

    np.testing.assert_allclose(family.from_units(family.to_units(unit)), unit, atol=1e-12)


def test_efficient_cells_are_mutually_non_dominated():
    """Nothing the oracle calls efficient is dominated by another cell."""
    family = _family()
    efficient = family.efficient_cells()
    objectives = np.vstack([family.cell_to_true_objectives(cell) for cell in efficient])

    for index in range(len(objectives)):
        others = np.delete(objectives, index, axis=0)
        dominated = np.any(
            np.all(others <= objectives[index], axis=1) & np.any(others < objectives[index], axis=1)
        )
        assert not dominated


def test_the_problem_is_selective():
    """The point of choosing this problem: most cells are not efficient.

    A problem where nearly everything is non-dominated cannot distinguish a
    prior that knows something from one that does not, which is why DTLZ2 was
    set aside. Twenty-one of the two hundred and forty-three cells here are
    efficient, and the count is pinned so that a change in DESDEO's objectives
    is noticed rather than absorbed.
    """
    family = _family()

    assert len(family.all_cells()) == 3**N_VARIABLES
    assert len(family.efficient_cells()) == 21


def test_efficiency_is_joint_rather_than_per_variable():
    """The efficient cells are not a product of per-variable choices.

    If they were, the problem would decompose and a prior naming one variable
    would learn as much as one naming all of them.
    """
    family = _family()
    efficient = family.efficient_cells()

    per_variable = [{cell[index] for cell in efficient} for index in range(family.k)]
    product_size = int(np.prod([len(values) for values in per_variable]))

    assert len(efficient) < product_size


def test_distance_is_zero_at_an_efficient_representative():
    family = _family()
    representative = family.cell_representative(family.efficient_cells()[0])

    assert family.distance_to_efficient_set(representative)[0] == pytest.approx(0.0, abs=1e-12)


def test_distance_is_positive_away_from_the_efficient_set():
    family = _family()
    rng = np.random.default_rng(2)

    distances = family.distance_to_efficient_set(rng.random((20, N_VARIABLES)))
    assert np.all(distances >= 0.0)
    assert np.any(distances > 0.0)


def test_no_analytic_pareto_set():
    """A real problem has none, and inventing one would be worse than failing."""
    with pytest.raises(NotImplementedError, match="analytic Pareto set"):
        _family().analytic_pareto_set(10)


def test_a_missing_front_says_so(tmp_path, monkeypatch):
    """Asking for the front before generating it names the file and the fix."""
    monkeypatch.setattr("brbwarm.problem.reference.DEFAULT_DIRECTORY", tmp_path)

    with pytest.raises(FileNotFoundError, match="No reference front"):
        _family().analytic_front(100)


def test_a_stored_front_is_returned(tmp_path, monkeypatch):
    """The front comes from the stored file rather than being recomputed."""
    from brbwarm.problem.reference import ReferenceFront, front_path, save_reference_front

    monkeypatch.setattr("brbwarm.problem.reference.DEFAULT_DIRECTORY", tmp_path)
    family = _family()
    stored = np.arange(30.0).reshape(10, N_OBJECTIVES)
    save_reference_front(
        front_path(CRASHWORTHINESS, family.instance_key, tmp_path),
        ReferenceFront(objectives=stored, provenance={"note": "test"}),
    )

    np.testing.assert_allclose(family.analytic_front(100), stored)


def test_a_large_front_is_narrowed_rather_than_resampled(tmp_path, monkeypatch):
    """Asking for fewer points returns a subset of the stored points."""
    from brbwarm.problem.reference import ReferenceFront, front_path, save_reference_front

    monkeypatch.setattr("brbwarm.problem.reference.DEFAULT_DIRECTORY", tmp_path)
    family = _family()
    stored = np.arange(300.0).reshape(100, N_OBJECTIVES)
    save_reference_front(
        front_path(CRASHWORTHINESS, family.instance_key, tmp_path),
        ReferenceFront(objectives=stored, provenance={"note": "test"}),
    )

    narrowed = family.analytic_front(10)
    assert len(narrowed) <= 10
    for row in narrowed:
        assert any(np.array_equal(row, original) for original in stored)


def test_the_front_is_named_without_k():
    """The front does not depend on how much a prior is allowed to say.

    A real problem's objectives are fixed, so approximating one front per value
    of k would spend hours to store the same points several times.
    """
    assert _family(k=5).instance_key == "n5"
    assert _family(k=3).instance_key == _family(k=5).instance_key


def test_no_variable_traces_the_front():
    """Free variables have no meaning here.

    In the needle one variable places a solution along the front. Here the
    trade-off is joint, so a prior is not made to comment on any variable first.
    """
    assert _family().free_variables == ()


def test_a_cell_of_the_wrong_width_is_refused():
    family = _family(k=3)
    with pytest.raises(ValueError, match="3 key variables"):
        family.cell_representative(family.all_cells()[0] + family.all_cells()[0])


def test_from_cell_checks_the_width():
    """A sweep asking for a width the problem does not have is a mistake."""
    with pytest.raises(ValueError, match="5 variables"):
        family_for(CRASHWORTHINESS, Cell(n=8, k=3))


@pytest.mark.parametrize("k", [0, N_VARIABLES + 1])
def test_k_must_fit_the_problem(k):
    with pytest.raises(ValueError, match="k must be in"):
        _family(k=k)


def test_a_single_objective_problem_is_refused_and_two_are_accepted():
    """At least two objectives; a boxed problem carries its own count."""
    from desdeo.problem.testproblems import binh_and_korn
    from desdeo.problem.testproblems.single_objective import rosenbrock_disk

    with pytest.raises(ValueError, match="expected at least 2"):
        BoxedProblem("rosenbrock", rosenbrock_disk, k=2)
    assert BoxedProblem("binh", binh_and_korn, k=2).n_objectives == 2


def _with_front(tmp_path, monkeypatch, objectives):
    """Return a family whose stored front is *objectives*."""
    from brbwarm.problem.reference import ReferenceFront, front_path, save_reference_front

    monkeypatch.setattr("brbwarm.problem.reference.DEFAULT_DIRECTORY", tmp_path)
    family = _family()
    save_reference_front(
        front_path(CRASHWORTHINESS, family.instance_key, tmp_path),
        ReferenceFront(objectives=objectives, provenance={"note": "test"}),
    )
    return family


def test_bounds_do_not_move_with_the_reference_set_size(tmp_path, monkeypatch):
    """Asking for a smaller reference set must not rescale the objectives.

    The size of the set a run is scored against and the scale its objectives
    are normalised on are separate concerns. Deriving the second from the first,
    as the default does, makes two sweeps that asked for different amounts
    produce numbers that cannot be compared.
    """
    rng = np.random.default_rng(3)
    objectives = rng.random((400, N_OBJECTIVES)) * [30.0, 4.0, 0.2] + [1660.0, 6.0, 0.04]
    family = _with_front(tmp_path, monkeypatch, objectives)

    reference = [family.bounds(size) for size in (10, 100, 400, 4000)]
    for lower, upper in reference:
        np.testing.assert_allclose(lower, objectives.min(axis=0))
        np.testing.assert_allclose(upper, objectives.max(axis=0))


def test_bounds_are_the_extremes_a_narrowed_front_can_miss(tmp_path, monkeypatch):
    """The extremes come from every stored point, not from the sample.

    A subsample can only miss an extreme, never beat it, so deriving the ideal
    from one biases it pessimistically.
    """
    objectives = np.column_stack(
        [
            np.linspace(1660.0, 1690.0, 101),
            np.linspace(10.0, 6.0, 101),
            np.linspace(0.3, 0.04, 101),
        ]
    )
    # Hide the best f_2 and f_3 in a point an even subsample will not pick.
    objectives[57] = [1675.0, 1.0, 0.001]
    family = _with_front(tmp_path, monkeypatch, objectives)

    narrowed = family.analytic_front(5)
    lower, _ = family.bounds(5)

    assert lower[1] == pytest.approx(1.0)
    assert lower[2] == pytest.approx(0.001)
    # The point carrying those extremes really is absent from the narrowed set,
    # so the two would disagree if bounds followed it.
    assert not any(np.allclose(row, objectives[57]) for row in narrowed)


class TestConstraints:
    """Constraints on a boxed problem, and the feasibility they decide.

    Car side impact is the only registered problem stated both ways, so it is
    also the only one where the two readings can be checked against each other.
    """

    def _constrained(self) -> BoxedProblem:
        return family_for("carsidec", Cell(n=7, k=7))

    def _unconstrained(self) -> BoxedProblem:
        return family_for("carside", Cell(n=7, k=7))

    def test_constraints_reach_the_unit_cube_problem(self):
        """The constraint expressions survive the restatement."""
        problem = self._constrained().desdeo_problem()
        assert problem.constraints is not None
        assert len(problem.constraints) == 10

    def test_a_problem_without_constraints_never_reports_a_violation(self):
        """The unconstrained reading is the same problem with the ten dropped."""
        family = self._unconstrained()
        assert family.desdeo_problem().constraints is None
        points = np.random.default_rng(0).random((64, family.n))
        assert np.all(family.violations(points) == 0.0)
        assert np.all(family.feasible(points))

    def test_violations_are_never_negative_and_agree_with_feasible(self):
        """Slack in a satisfied constraint must not offset a broken one."""
        family = self._constrained()
        points = np.random.default_rng(1).random((256, family.n))
        violations = family.violations(points)
        assert np.all(violations >= 0.0)
        assert np.array_equal(family.feasible(points), violations == 0.0)

    def test_some_of_the_unit_cube_is_infeasible(self):
        """The constraints bind, so the reading is worth having.

        A share is asserted loosely rather than exactly: the point is that the
        feasible region is a minority of the box and not the whole of it, which
        is what makes the problem a useful constrained case at all.
        """
        family = self._constrained()
        points = np.random.default_rng(2).random((2000, family.n))
        share = float(family.feasible(points).mean())
        assert 0.05 < share < 0.5

    def test_feasibility_matches_the_problem_in_its_own_units(self):
        """The unit cube must not move the feasible region."""
        family = self._constrained()
        points = np.random.default_rng(3).random((128, family.n))
        original = car_side_impact(three_obj=True)
        frame = pl.DataFrame(
            {
                variable.symbol: family.to_units(points)[:, index]
                for index, variable in enumerate(original.variables)
            }
        )
        evaluated = PolarsEvaluator(problem=original).evaluate(frame)
        symbols = [constraint.symbol for constraint in original.constraints]
        directly = np.maximum(0.0, evaluated.select(symbols).to_numpy()).sum(axis=1) == 0.0
        assert np.array_equal(family.feasible(points), directly)

    def test_the_two_readings_share_their_objectives(self):
        """Dropping the constraints must not change what is being optimised."""
        points = np.random.default_rng(4).random((32, 7))
        assert np.allclose(
            self._constrained().evaluate(points), self._unconstrained().evaluate(points)
        )

    def test_the_wrong_width_is_refused(self):
        """A point of the wrong width is a mistake, not something to broadcast."""
        family = self._constrained()
        with pytest.raises(ValueError, match="Expected 7 variables"):
            family.violations(np.zeros((4, 3)))
