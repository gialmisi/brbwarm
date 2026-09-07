"""The unit-cube reading laid over a real engineering problem.

The problem itself comes from DESDEO and is not re-derived here. What is checked
is that the affine map between the unit cube and the problem's own units is
faithful, that constraints survive it, and that the front comes from the stored
file rather than being invented.
"""

import numpy as np
import polars as pl
import pytest
from desdeo.problem.evaluator import PolarsEvaluator
from desdeo.problem.testproblems import car_side_impact, vehicle_crashworthiness

from brbwarm.problem.boxed import BoxedProblem
from brbwarm.problem.registry import CRASHWORTHINESS, available_problems, problem

# The problem's own dimensions, stated once so a change in DESDEO shows up as a
# failure here rather than as a silently different sweep.
N_VARIABLES = 5
N_OBJECTIVES = 3
LOWER, UPPER = 1.0, 3.0


def _crashworthiness() -> BoxedProblem:
    return BoxedProblem(CRASHWORTHINESS, vehicle_crashworthiness)


def test_registered():
    assert CRASHWORTHINESS in available_problems()
    built = problem(CRASHWORTHINESS)
    assert built.n == N_VARIABLES
    assert built.n_objectives == N_OBJECTIVES
    assert not built.constrained


def test_an_unknown_name_is_refused():
    with pytest.raises(ValueError, match="Unknown problem"):
        problem("needle")


def test_the_problem_is_read_on_the_unit_cube():
    """Every variable of the restated problem runs from zero to one."""
    desdeo_problem = _crashworthiness().desdeo_problem()
    assert len(desdeo_problem.variables) == N_VARIABLES
    for variable in desdeo_problem.variables:
        assert variable.lowerbound == 0.0
        assert variable.upperbound == 1.0


def test_evaluation_matches_desdeo_in_its_own_units():
    """The affine map must not perturb the objectives it feeds.

    Evaluating on the unit cube and evaluating the mapped points against
    DESDEO's own problem are the same computation stated twice, so they should
    agree exactly rather than closely.
    """
    built = _crashworthiness()
    unit = np.random.default_rng(0).random((200, N_VARIABLES))
    ours = built.evaluate(unit)
    evaluator = PolarsEvaluator(vehicle_crashworthiness())
    frame = pl.DataFrame(
        built.to_units(unit),
        schema=[f"x_{index + 1}" for index in range(N_VARIABLES)],
        orient="row",
    )
    theirs = frame.pipe(evaluator.evaluate).select(["f_1", "f_2", "f_3"]).to_numpy()
    np.testing.assert_array_equal(ours, theirs)


def test_the_map_covers_the_whole_box():
    """The corners of the cube are the corners of the box, not a subset of it."""
    built = _crashworthiness()
    np.testing.assert_allclose(built.to_units(np.zeros(N_VARIABLES))[0], LOWER)
    np.testing.assert_allclose(built.to_units(np.ones(N_VARIABLES))[0], UPPER)


def test_the_map_round_trips():
    built = _crashworthiness()
    unit = np.random.default_rng(1).random((50, N_VARIABLES))
    np.testing.assert_allclose(built.from_units(built.to_units(unit)), unit, atol=1e-12)


def test_the_wrong_width_is_refused():
    with pytest.raises(ValueError, match="Expected 5 variables"):
        _crashworthiness().evaluate(np.zeros((4, 3)))


def test_a_missing_front_says_so(tmp_path, monkeypatch):
    """Asking for the front before generating it names the file and the fix."""
    monkeypatch.setattr("brbwarm.problem.reference.DEFAULT_DIRECTORY", tmp_path)
    with pytest.raises(FileNotFoundError, match="No reference front"):
        _crashworthiness().front()


def _with_front(tmp_path, monkeypatch, objectives):
    """Return a problem whose stored front is *objectives*."""
    from brbwarm.problem.reference import ReferenceFront, front_path, save_reference_front

    monkeypatch.setattr("brbwarm.problem.reference.DEFAULT_DIRECTORY", tmp_path)
    built = _crashworthiness()
    save_reference_front(
        front_path(CRASHWORTHINESS, built.instance_key, tmp_path),
        ReferenceFront(objectives=objectives, provenance={"note": "test"}),
    )
    return built


def test_a_stored_front_is_returned(tmp_path, monkeypatch):
    """The front comes from the stored file rather than being recomputed."""
    stored = np.arange(30.0).reshape(10, N_OBJECTIVES)
    built = _with_front(tmp_path, monkeypatch, stored)
    np.testing.assert_allclose(built.front(), stored)
    np.testing.assert_allclose(built.front(100), stored)


def test_a_large_front_is_narrowed_rather_than_resampled(tmp_path, monkeypatch):
    """Asking for fewer points returns a subset of the stored points."""
    stored = np.arange(300.0).reshape(100, N_OBJECTIVES)
    built = _with_front(tmp_path, monkeypatch, stored)
    narrowed = built.front(10)
    assert len(narrowed) <= 10
    for row in narrowed:
        assert any(np.array_equal(row, original) for original in stored)


def test_the_front_is_named_by_the_dimension():
    assert _crashworthiness().instance_key == "n5"


def test_bounds_are_the_extremes_a_narrowed_front_can_miss(tmp_path, monkeypatch):
    """The extremes come from every stored point, not from a sample.

    A subsample can only miss an extreme, never beat it, so deriving the ideal
    from one would bias it pessimistically.
    """
    objectives = np.column_stack(
        [np.linspace(1660.0, 1690.0, 101), np.linspace(10.0, 6.0, 101), np.linspace(0.3, 0.04, 101)]
    )
    # Hide the best f_2 and f_3 in a point an even subsample will not pick.
    objectives[57] = [1675.0, 1.0, 0.001]
    built = _with_front(tmp_path, monkeypatch, objectives)
    narrowed = built.front(5)
    lower, upper = built.bounds()
    assert lower[1] == pytest.approx(1.0) and lower[2] == pytest.approx(0.001)
    np.testing.assert_allclose(upper, objectives.max(axis=0))
    assert not any(np.allclose(row, objectives[57]) for row in narrowed)


def test_a_single_objective_problem_is_refused_and_two_are_accepted():
    """At least two objectives; a boxed problem carries its own count."""
    from desdeo.problem.testproblems import binh_and_korn
    from desdeo.problem.testproblems.single_objective import rosenbrock_disk

    with pytest.raises(ValueError, match="expected at least 2"):
        BoxedProblem("rosenbrock", rosenbrock_disk)
    assert BoxedProblem("binh", binh_and_korn).n_objectives == 2


class TestConstraints:
    """Constraints on a boxed problem, and the feasibility they decide.

    Car side impact is the only registered problem stated both ways, so it is
    also the only one where the two readings can be checked against each other.
    """

    def _constrained(self) -> BoxedProblem:
        return problem("carsidec")

    def _unconstrained(self) -> BoxedProblem:
        return problem("carside")

    def test_constraints_reach_the_unit_cube_problem(self):
        """The constraint expressions survive the restatement."""
        built = self._constrained()
        assert built.constrained
        desdeo_problem = built.desdeo_problem()
        assert desdeo_problem.constraints is not None
        assert len(desdeo_problem.constraints) == 10

    def test_a_problem_without_constraints_never_reports_a_violation(self):
        """The unconstrained reading is the same problem with the ten dropped."""
        built = self._unconstrained()
        assert not built.constrained
        assert built.desdeo_problem().constraints is None
        points = np.random.default_rng(0).random((64, built.n))
        assert np.all(built.violations(points) == 0.0)
        assert np.all(built.feasible(points))

    def test_violations_are_never_negative_and_agree_with_feasible(self):
        """Slack in a satisfied constraint must not offset a broken one."""
        built = self._constrained()
        points = np.random.default_rng(1).random((256, built.n))
        violations = built.violations(points)
        assert np.all(violations >= 0.0)
        assert np.array_equal(built.feasible(points), violations == 0.0)

    def test_some_of_the_unit_cube_is_infeasible(self):
        """The constraints bind, so the reading is worth having."""
        built = self._constrained()
        points = np.random.default_rng(2).random((2000, built.n))
        share = float(built.feasible(points).mean())
        assert 0.05 < share < 0.5

    def test_feasibility_matches_the_problem_in_its_own_units(self):
        """The unit cube must not move the feasible region."""
        built = self._constrained()
        points = np.random.default_rng(3).random((128, built.n))
        original = car_side_impact(three_obj=True)
        frame = pl.DataFrame(
            {
                variable.symbol: built.to_units(points)[:, index]
                for index, variable in enumerate(original.variables)
            }
        )
        evaluated = PolarsEvaluator(problem=original).evaluate(frame)
        symbols = [constraint.symbol for constraint in original.constraints]
        directly = np.maximum(0.0, evaluated.select(symbols).to_numpy()).sum(axis=1) == 0.0
        assert np.array_equal(built.feasible(points), directly)

    def test_the_two_readings_share_their_objectives(self):
        """Dropping the constraints must not change what is being optimised."""
        points = np.random.default_rng(4).random((32, 7))
        assert np.allclose(
            self._constrained().evaluate(points), self._unconstrained().evaluate(points)
        )

    def test_the_wrong_width_is_refused(self):
        """A point of the wrong width is a mistake, not something to broadcast."""
        with pytest.raises(ValueError, match="Expected 7 variables"):
            self._constrained().violations(np.zeros((4, 3)))
