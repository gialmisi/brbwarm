"""Convergence metrics behave as the calibration criterion needs them to."""

import numpy as np
import polars as pl
import pytest

from brbwarm.metrics import (
    area_under_curve,
    budget_to_target,
    igd_at,
    igd_trajectory,
    summarise_convergence,
)
from brbwarm.problem import ProblemFamily

FAMILY = ProblemFamily(n=6, k=3, lam=2.0, epsilon=0.01)
FRONT = FAMILY.analytic_front(200)


def _record(offsets):
    """Build a record whose generation g is the front shifted by `offsets[g-1]`.

    The shift is applied to all three objectives, so a shift of ``d`` displaces
    the set by ``d * sqrt(3)``, not by ``d``.
    """
    blocks = []
    for generation, offset in enumerate(offsets, start=1):
        points = FAMILY.analytic_front(20) + offset
        blocks.append(
            pl.DataFrame(points, schema=["f_1", "f_2", "f_3"], orient="row").with_columns(
                generation=pl.lit(generation, pl.Int64)
            )
        )
    return pl.concat(blocks)


def test_igd_of_the_front_against_itself_is_zero():
    assert igd_at(FRONT, FRONT) == pytest.approx(0.0, abs=1e-12)


def test_igd_grows_with_distance_from_the_front():
    near = igd_at(FAMILY.analytic_front(50) + 0.01, FRONT)
    far = igd_at(FAMILY.analytic_front(50) + 0.5, FRONT)
    assert 0 < near < far


def test_a_trajectory_has_one_value_per_generation():
    trajectory = igd_trajectory(_record([0.5, 0.2, 0.05]), FRONT)
    assert trajectory.shape == (3,)
    assert np.all(np.diff(trajectory) < 0)


def test_a_record_missing_columns_is_reported():
    with pytest.raises(ValueError, match="missing columns"):
        igd_trajectory(pl.DataFrame({"f_1": [0.1], "generation": [1]}), FRONT)


def test_budget_to_target_finds_the_first_crossing():
    trajectory = np.array([1.0, 0.5, 0.2, 0.05, 0.04])
    assert budget_to_target(trajectory, 0.5) == 2
    assert budget_to_target(trajectory, 0.06) == 4


def test_budget_to_target_is_none_when_never_reached():
    assert budget_to_target(np.array([1.0, 0.9, 0.8]), 0.1) is None


def test_area_under_curve_rewards_an_earlier_descent():
    """The scalar that keeps a head start visible once both arms converge."""
    late = np.array([1.0, 1.0, 1.0, 0.0])
    early = np.array([1.0, 0.0, 0.0, 0.0])
    assert area_under_curve(early) < area_under_curve(late)


def test_area_under_curve_of_a_single_point_is_zero():
    assert area_under_curve(np.array([0.5])) == 0.0


def test_summary_carries_the_trajectory_and_its_scalars():
    summary = summarise_convergence(_record([0.5, 0.2, 0.05]), FRONT, targets=(0.5, 0.01))
    assert summary["generations"] == 3
    assert len(summary["igd_trajectory"]) == 3
    assert summary["igd_initial"] > summary["igd_final"]
    assert summary["igd_auc"] > 0
    assert summary["budget_to_target"]["0.01"] is None
    # Shifts of 0.5, 0.2, 0.05 give IGD of roughly 0.80, 0.32, 0.09.
    assert summary["budget_to_target"]["0.5"] == 2


def test_the_front_dominates_the_most_hypervolume():
    """Nothing feasible can dominate more than the front itself."""
    from brbwarm.metrics import hypervolume_at

    best = hypervolume_at(FRONT)
    assert hypervolume_at(FAMILY.analytic_front(50) + 0.1) < best
    assert hypervolume_at(FAMILY.analytic_front(20)) <= best + 1e-9


def test_hypervolume_grows_as_a_set_approaches_the_front():
    from brbwarm.metrics import hypervolume_at

    near = hypervolume_at(FAMILY.analytic_front(50) + 0.01)
    far = hypervolume_at(FAMILY.analytic_front(50) + 0.5)
    assert far < near


def test_points_beyond_the_reference_contribute_nothing():
    """An early population lying outside it scores zero, which is a real reading."""
    from brbwarm.metrics import hypervolume_at

    inside = np.array([[0.2, 0.2, 0.2]])
    outside = np.array([[5.0, 5.0, 5.0]])
    assert hypervolume_at(outside) == 0.0
    assert hypervolume_at(np.vstack([inside, outside])) == pytest.approx(hypervolume_at(inside))


def test_an_empty_set_has_no_hypervolume():
    from brbwarm.metrics import hypervolume_at

    assert hypervolume_at(np.empty((0, 3))) == 0.0


def test_a_reference_point_inside_the_front_is_rejected():
    from brbwarm.metrics import hypervolume_at

    with pytest.raises(ValueError, match="at least 1"):
        hypervolume_at(FRONT, reference_point=0.5)


def test_both_problems_share_a_front_nadir_of_one():
    """Which is what lets one reference point compare them."""
    from brbwarm.problem.dtlz2 import DTLZ2Family

    for family in (FAMILY, DTLZ2Family(n=6, k=4)):
        np.testing.assert_allclose(family.analytic_front(200).max(axis=0), 1.0, atol=1e-9)


def test_a_hypervolume_trajectory_has_one_value_per_generation():
    from brbwarm.metrics import hypervolume_trajectory

    trajectory = hypervolume_trajectory(_record([0.5, 0.2, 0.05]))
    assert trajectory.shape == (3,)
    # Closing on the front dominates more, so this rises where IGD falls.
    assert np.all(np.diff(trajectory) > 0)


def test_a_record_missing_columns_is_reported_for_hypervolume_too():
    from brbwarm.metrics import hypervolume_trajectory

    with pytest.raises(ValueError, match="missing columns"):
        hypervolume_trajectory(pl.DataFrame({"f_1": [0.1], "generation": [1]}))


def test_the_two_indicators_disagree_where_they_should():
    """A population converged onto part of the front is close but not spread.

    This is the failure a warm start can fall into, and it is why both are
    reported: distance alone would call it a success.
    """
    from brbwarm.metrics import hypervolume_at, igd_at

    whole = FAMILY.analytic_front(60)
    sliver = whole[:12]

    assert igd_at(sliver, FRONT) > igd_at(whole, FRONT)
    assert hypervolume_at(sliver) < hypervolume_at(whole)


def test_the_summary_carries_both_indicators():
    summary = summarise_convergence(_record([0.5, 0.2, 0.05]), FRONT)
    assert len(summary["hv_trajectory"]) == 3
    assert summary["hv_final"] > summary["hv_initial"]
    assert summary["igd_final"] < summary["igd_initial"]
    assert summary["hv_auc"] > 0
    assert summary["hv_reference_point"] == pytest.approx(1.1)


def test_the_reference_point_is_configurable():
    far = summarise_convergence(_record([0.2]), FRONT, reference_point=2.0)
    near = summarise_convergence(_record([0.2]), FRONT, reference_point=1.1)
    assert far["hv_final"] > near["hv_final"]
    assert far["hv_reference_point"] == 2.0
