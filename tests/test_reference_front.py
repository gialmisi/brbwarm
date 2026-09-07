"""Approximating a front for a problem that does not state one."""

import json

import numpy as np
import pytest

from brbwarm.problem import problem
from brbwarm.problem.reference import (
    ReferenceFront,
    front_path,
    generate_reference_front,
    load_reference_front,
    non_dominated_of,
    save_reference_front,
)


def _front(points=None):
    return ReferenceFront(
        objectives=np.asarray(points if points is not None else [[0.1, 0.2, 0.3]], dtype=float),
        provenance={"problem": "dtlz2", "generations": 10},
    )


def test_a_front_round_trips_with_its_record(tmp_path):
    path = save_reference_front(tmp_path / "nested" / "dtlz2_n6.parquet", _front())
    loaded = load_reference_front(path)
    np.testing.assert_allclose(loaded.objectives, [[0.1, 0.2, 0.3]])
    assert loaded.provenance["problem"] == "dtlz2"


def test_the_record_sits_beside_the_front(tmp_path):
    path = save_reference_front(tmp_path / "dtlz2_n6.parquet", _front())
    record = path.with_suffix(".json")
    assert record.is_file()
    assert json.loads(record.read_text())["generations"] == 10


def test_a_missing_front_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="reference-front"):
        load_reference_front(tmp_path / "absent.parquet")


def test_a_front_loads_even_without_its_record(tmp_path):
    path = save_reference_front(tmp_path / "dtlz2_n6.parquet", _front())
    path.with_suffix(".json").unlink()
    assert load_reference_front(path).provenance == {}


def test_the_path_names_the_problem_and_the_instance(tmp_path):
    assert front_path("dtlz2", "n6", tmp_path).name == "dtlz2_n6.parquet"


def test_an_instance_key_names_the_dimension():
    assert problem("crashworthiness").instance_key == "n5"
    assert problem("truss").instance_key == "n3"


def test_dominated_points_are_dropped():
    kept = non_dominated_of(np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.0, 0.5, 0.5]]))
    assert len(kept) == 2
    assert not any(np.allclose(row, [0.2, 0.2, 0.2]) for row in kept)


def test_duplicates_are_dropped():
    kept = non_dominated_of(np.array([[0.1, 0.2, 0.3]] * 5))
    assert len(kept) == 1


def test_filtering_nothing_is_refused():
    with pytest.raises(ValueError, match="No objectives"):
        non_dominated_of(np.empty((0, 3)))


def test_generation_needs_something_to_run():
    truss = problem("truss")
    with pytest.raises(ValueError, match="At least one algorithm"):
        generate_reference_front(truss, algorithms=())
    with pytest.raises(ValueError, match="At least one seed"):
        generate_reference_front(truss, seeds=())


class TestFeasibility:
    """A front is what an admissible design can reach, not what any point can.

    An infeasible solution can dominate every feasible one, so pooling without
    checking would store a front no design achieves and every IGD taken against
    it would be measured from a fiction.
    """

    def _family(self):
        return problem("carsidec")

    def _front(self, family):
        return generate_reference_front(
            family,
            algorithms=("nsga3",),
            population_size=36,
            generations=8,
            seeds=(1,),
        )

    def test_a_stored_front_holds_only_feasible_designs(self):
        """What every later IGD is measured against."""
        family = self._family()
        front = self._front(family)
        assert front.variables is not None
        assert bool(family.feasible(front.variables).all())

    def test_the_record_says_how_many_survived_the_check(self):
        """The counts have to narrow: pooled, then feasible, then non-dominated."""
        front = self._front(self._family())
        assert front.provenance["pooled_feasible"] <= front.provenance["pooled_solutions"]
        assert front.provenance["front_points"] <= front.provenance["pooled_feasible"]

    def test_a_run_that_never_reached_the_feasible_region_is_refused(self):
        """Better to fail than to store a front made entirely of broken designs."""
        import numpy as np

        family = self._family()
        family.violations = lambda x: np.ones(len(np.atleast_2d(x)))
        with pytest.raises(ValueError, match="breaks a constraint"):
            self._front(family)


def test_a_two_objective_front_round_trips_and_is_measurable(tmp_path):
    """The study began at three objectives; the two-objective problems must not be second class."""
    import polars as pl

    from brbwarm.metrics.convergence import hypervolume_trajectory, igd_trajectory
    from brbwarm.problem.reference import ReferenceFront, load_reference_front, save_reference_front

    objectives = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    path = save_reference_front(
        tmp_path / "two.parquet",
        ReferenceFront(objectives=objectives, variables=None, provenance={}),
    )
    loaded = load_reference_front(path)
    assert loaded.objectives.shape == (3, 2)
    assert np.allclose(loaded.objectives, objectives)

    record = pl.DataFrame({"f_1": [0.2, 0.4, 0.2], "f_2": [0.8, 0.6, 0.9], "generation": [0, 0, 1]})
    assert igd_trajectory(record, loaded.objectives).shape == (2,)
    assert hypervolume_trajectory(record).shape == (2,)
