"""Approximating a front for a problem that does not state one."""

import json

import numpy as np
import pytest

from brbwarm.metrics import igd_at
from brbwarm.problem.dtlz2 import DTLZ2Family
from brbwarm.problem.family import ProblemFamily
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


def test_an_instance_key_names_what_changes_the_problem():
    assert DTLZ2Family(n=6, k=4).instance_key == "n6"
    assert DTLZ2Family(n=9, k=4).instance_key == "n9"
    assert ProblemFamily(n=6, k=3, lam=1.0, epsilon=0.0).instance_key == "n6"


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
    family = DTLZ2Family(n=6, k=4)
    with pytest.raises(ValueError, match="At least one algorithm"):
        generate_reference_front(family, "dtlz2", algorithms=())
    with pytest.raises(ValueError, match="At least one seed"):
        generate_reference_front(family, "dtlz2", seeds=())


@pytest.mark.slow
def test_a_generated_front_approximates_the_true_one():
    """The point of pooling long runs: it should land near a front we can check."""
    family = DTLZ2Family(n=6, k=4)
    front = generate_reference_front(
        family,
        "dtlz2",
        algorithms=("nsga3", "rvea", "nsga2"),
        population_size=100,
        generations=60,
        seeds=(1,),
    )
    truth = family.analytic_front(600)

    assert len(front) > 50
    # Every point is non-dominated within the pool, and close to the real front.
    assert igd_at(front.objectives, truth) < 0.1
    # DTLZ2's front is the unit sphere; an unconverged run sits just outside it.
    radius = np.sqrt((front.objectives**2).sum(axis=1))
    assert (radius >= 1.0 - 1e-9).all()
    # On the median rather than the maximum: a single straggler from an
    # unconverged run can sit anywhere, while the bulk of the front does not
    # move, and the assertion should be about the front rather than about how
    # far the worst point happened to land.
    assert np.median(radius) < 1.01


@pytest.mark.slow
def test_the_record_says_what_produced_the_front():
    front = generate_reference_front(
        DTLZ2Family(n=6, k=4),
        "dtlz2",
        algorithms=("nsga3",),
        population_size=100,
        generations=20,
        seeds=(1,),
    )
    provenance = front.provenance
    assert provenance["problem"] == "dtlz2"
    assert provenance["instance"] == "n6"
    assert provenance["algorithms"] == ["nsga3"]
    assert provenance["generations"] == 20
    # The requested size is kept beside the one the lattice realised.
    assert provenance["population_size"] == 105
    assert provenance["population_size_requested"] == 100
    assert provenance["front_points"] == len(front)
    assert provenance["pooled_solutions"] >= provenance["front_points"]


@pytest.mark.slow
def test_pooling_more_optimizers_reaches_more_of_the_front():
    """Each has its own bias about where on a front it ends up."""
    family = DTLZ2Family(n=6, k=4)
    truth = family.analytic_front(600)
    one = generate_reference_front(
        family, "dtlz2", algorithms=("nsga2",), population_size=100, generations=40, seeds=(1,)
    )
    three = generate_reference_front(
        family,
        "dtlz2",
        algorithms=("nsga3", "rvea", "nsga2"),
        population_size=100,
        generations=40,
        seeds=(1,),
    )
    assert igd_at(three.objectives, truth) <= igd_at(one.objectives, truth)


@pytest.mark.slow
def test_generating_a_front_twice_gives_the_same_front():
    """A front is a yardstick, so it should not depend on when it was built."""
    family = DTLZ2Family(n=6, k=4)
    settings = {
        "algorithms": ("nsga3", "rvea", "nsga2"),
        "population_size": 100,
        "generations": 40,
        "seeds": (1,),
    }
    first = generate_reference_front(family, "dtlz2", **settings)
    second = generate_reference_front(family, "dtlz2", **settings)
    np.testing.assert_allclose(first.objectives, second.objectives)


class TestFeasibility:
    """A front is what an admissible design can reach, not what any point can.

    An infeasible solution can dominate every feasible one, so pooling without
    checking would store a front no design achieves and every IGD taken against
    it would be measured from a fiction.
    """

    def _family(self):
        from dataclasses import dataclass

        from brbwarm.problem.registry import family_for

        @dataclass(frozen=True)
        class Cell:
            n: int
            k: int
            lam: float = 0.0
            epsilon: float = 0.0

        return family_for("carsidec", Cell(n=7, k=7))

    def _front(self, family):
        return generate_reference_front(
            family,
            "carsidec",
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
