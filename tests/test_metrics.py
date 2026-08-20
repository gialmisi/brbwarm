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
