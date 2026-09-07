"""Convergence metrics behave as the calibration criterion needs them to."""

import numpy as np
import polars as pl
import pytest

from brbwarm.metrics import (
    area_under_curve,
    budget_to_target,
    epsilon_at,
    epsilon_trajectory,
    feasible_share_trajectory,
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


def test_normalisation_puts_the_front_on_the_unit_range():
    from brbwarm.metrics import normalise

    ideal, nadir = FAMILY.bounds()
    # An odd sample count includes the midpoint, where the third objective
    # reaches zero; an even one steps over it, which is why the extremes are
    # stated by the problem rather than read off a sample.
    scaled = normalise(FAMILY.analytic_front(201), ideal, nadir)
    np.testing.assert_allclose(scaled.min(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.max(axis=0), 1.0, atol=1e-12)

    stepped_over = normalise(FAMILY.analytic_front(200), ideal, nadir)
    assert stepped_over.min(axis=0)[2] > 0.0
    assert (stepped_over >= 0.0).all() and (stepped_over <= 1.0).all()


def test_points_short_of_the_front_are_not_clipped():
    """Early generations sit outside it, which is the thing being measured."""
    from brbwarm.metrics import normalise

    ideal, nadir = FAMILY.bounds()
    scaled = normalise(FRONT + 2.0, ideal, nadir)
    assert (scaled > 1.0).all()


def test_an_objective_with_no_range_is_refused():
    from brbwarm.metrics import normalise

    with pytest.raises(ValueError, match="positive range"):
        normalise(FRONT, np.zeros(3), np.array([1.0, 1.0, 0.0]))


def test_an_objective_in_large_units_cannot_dominate_the_indicator():
    """The reason this exists: one candidate problem spans 1664 to 1701 in f_1."""
    from brbwarm.metrics import igd_at, normalise

    scale = np.array([1000.0, 1.0, 1.0])
    front = FAMILY.analytic_front(80)
    near_in_first = front + np.array([0.02, 0.0, 0.0])
    near_in_third = front + np.array([0.0, 0.0, 0.02])

    # Rescaled and left alone, the first objective swamps the comparison.
    raw_first = igd_at(near_in_first * scale, front * scale)
    raw_third = igd_at(near_in_third * scale, front * scale)
    assert raw_first > 10 * raw_third

    # Normalised by that same scale, the two deviations count equally.
    ideal, nadir = np.zeros(3), np.array([1000.0, 1.0, 1.0])
    scaled_front = normalise(front * scale, ideal, nadir)
    assert igd_at(normalise(near_in_first * scale, ideal, nadir), scaled_front) == pytest.approx(
        igd_at(normalise(near_in_third * scale, ideal, nadir), scaled_front), rel=0.05
    )


def test_the_summary_records_whether_it_normalised():
    plain = summarise_convergence(_record([0.5, 0.2]), FRONT)
    scaled = summarise_convergence(_record([0.5, 0.2]), FRONT, bounds=FAMILY.bounds())
    assert plain["normalised"] is False
    assert scaled["normalised"] is True


def test_normalising_a_problem_already_on_that_scale_changes_nothing():
    """Both analytic problems have a front from 0 to 1, so this is the identity.

    Which is what keeps results comparable with those produced before the
    indicators were normalised at all.
    """
    record = _record([0.5, 0.2, 0.05])
    plain = summarise_convergence(record, FRONT)
    scaled = summarise_convergence(record, FRONT, bounds=FAMILY.bounds())
    assert scaled["igd_trajectory"] == plain["igd_trajectory"]
    assert scaled["hv_trajectory"] == plain["hv_trajectory"]


def test_both_analytic_problems_state_their_extremes_exactly():
    """Sampling a front at an even number of points steps over the needle's midpoint."""
    from brbwarm.problem.dtlz2 import DTLZ2Family

    for family in (FAMILY, DTLZ2Family(n=6, k=4)):
        ideal, nadir = family.bounds()
        np.testing.assert_array_equal(ideal, np.zeros(3))
        np.testing.assert_array_equal(nadir, np.ones(3))


class TestFeasibility:
    """Measuring a constrained run means measuring only what is admissible.

    An infeasible solution can dominate every feasible one, so a hypervolume
    taken without dropping them reports a result no design achieves. A record
    from a problem with no constraints has to pass through untouched, since
    that is every other problem in the study.
    """

    def _record(self, constraints=True):
        columns = {
            "f_1": [0.5, 0.6, 0.01],
            "f_2": [0.5, 0.6, 0.01],
            "f_3": [0.5, 0.6, 0.01],
            "generation": [1, 1, 1],
        }
        if constraints:
            # The third solution is the good-looking infeasible one.
            columns["g_1"] = [0.0, -1.0, 3.0]
            columns["g_2"] = [-2.0, 0.0, 0.0]
        return pl.DataFrame(columns)

    def test_constraint_columns_are_found_in_order(self):
        """Numbered columns sort numerically, so g_10 follows g_9 rather than g_1."""
        from brbwarm.metrics.convergence import constraint_columns

        record = self._record().rename({"g_2": "g_10"})
        # Ordered numerically, so g_10 sorts after g_1 rather than beside it.
        assert constraint_columns(record) == ["g_1", "g_10"]

    def test_a_record_without_constraints_has_none(self):
        """Every other problem in the study is unconstrained and must pass through."""
        from brbwarm.metrics.convergence import constraint_columns, feasible_only

        record = self._record(constraints=False)
        assert constraint_columns(record) == []
        assert feasible_only(record).equals(record)

    def test_zero_is_feasible_and_positive_is_not(self):
        """DESDEO's convention: a constraint at exactly zero is satisfied."""
        from brbwarm.metrics.convergence import feasible_only

        kept = feasible_only(self._record())
        assert len(kept) == 2
        assert kept["f_1"].to_list() == [0.5, 0.6]

    def test_an_infeasible_solution_cannot_inflate_hypervolume(self):
        """The failure this filter exists to prevent."""
        from brbwarm.metrics import hypervolume_trajectory

        with_constraints = float(hypervolume_trajectory(self._record())[0])
        ignoring_them = float(hypervolume_trajectory(self._record(constraints=False))[0])
        assert with_constraints < ignoring_them

    def test_every_generation_survives_even_when_none_of_it_is_feasible(self):
        """A generation in which nothing was admissible still happened."""
        from brbwarm.metrics import hypervolume_trajectory

        record = pl.DataFrame(
            {
                "f_1": [0.5, 0.5],
                "f_2": [0.5, 0.5],
                "f_3": [0.5, 0.5],
                "g_1": [4.0, 0.0],
                "generation": [1, 2],
            }
        )
        trajectory = hypervolume_trajectory(record)
        assert len(trajectory) == 2
        assert trajectory[0] == 0.0
        assert trajectory[1] > 0.0


def test_igd_of_an_empty_set_is_missing_not_zero():
    from brbwarm.metrics.convergence import hypervolume_at, igd_at

    front = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.isnan(igd_at(np.zeros((0, 2)), front))
    assert hypervolume_at(np.zeros((0, 2))) == 0.0


def test_epsilon_is_the_worst_uniform_shift_needed_to_cover_the_front():
    front = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert epsilon_at(front, front) == 0.0
    assert epsilon_at(front + 0.1, front) == pytest.approx(0.1)
    # One front point left uncovered sets the value alone.
    assert epsilon_at(np.array([[0.0, 1.0]]), front) == pytest.approx(1.0)
    assert epsilon_at(np.array([[-0.5, -0.5]]), front) == pytest.approx(-0.5)
    assert np.isnan(epsilon_at(np.empty((0, 2)), front))


def test_epsilon_trajectory_follows_the_shift_and_skips_infeasible_members():
    record = _record([0.3, 0.1, 0.0])
    trajectory = epsilon_trajectory(record, FRONT)
    assert trajectory.shape == (3,)
    # Twenty points cannot cover two hundred, so the unshifted set keeps a
    # small positive epsilon; a uniform shift adds to it exactly.
    assert 0.0 < trajectory[2] < 0.1
    assert trajectory - trajectory[2] == pytest.approx([0.3, 0.1, 0.0])
    # Marking every member of generation 1 infeasible leaves that generation empty.
    broken = record.with_columns(
        pl.when(pl.col("generation") == 1).then(1.0).otherwise(-1.0).alias("g_1")
    )
    assert np.isnan(epsilon_trajectory(broken, FRONT)[0])
    assert epsilon_trajectory(broken, FRONT)[2] == pytest.approx(trajectory[2])


def test_feasible_share_is_one_without_constraints_and_counts_with_them():
    record = _record([0.3, 0.1])
    assert feasible_share_trajectory(record).tolist() == [1.0, 1.0]
    half = record.with_columns(
        pl.when(pl.int_range(pl.len()) % 2 == 0).then(0.5).otherwise(-1.0).alias("g_1")
    )
    shares = feasible_share_trajectory(half)
    assert shares.shape == (2,)
    assert np.all(shares > 0.0) and np.all(shares < 1.0)
    with pytest.raises(ValueError, match="generation"):
        feasible_share_trajectory(record.drop("generation"))


def test_summary_carries_epsilon_and_feasible_share():
    computed = summarise_convergence(_record([0.2, 0.0]), FRONT)
    assert len(computed["epsilon_trajectory"]) == 2
    assert computed["epsilon_initial"] > computed["epsilon_final"]
    assert computed["feasible_share_trajectory"] == [1.0, 1.0]
