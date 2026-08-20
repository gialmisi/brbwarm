"""The calibration criterion separates usable cells from unusable ones."""

import numpy as np
import polars as pl
import pytest

from brbwarm.metrics.calibration import (
    CANDIDATE,
    CONVERGED,
    STALLED,
    Criterion,
    assess,
    classify,
    median_trajectories,
    tail_improvement,
)

CRITERION = Criterion()


def _row(n, k, lam, budget, seed, trajectory):
    return {
        "n": n,
        "k": k,
        "lambda": lam,
        "budget": budget,
        "seed": seed,
        "igd_initial": trajectory[0],
        "igd_final": trajectory[-1],
        "igd_auc": float(np.trapezoid(trajectory)),
        "igd_trajectory": list(trajectory),
    }


def test_tail_improvement_is_zero_for_a_flat_run():
    assert tail_improvement(np.ones(20)) == pytest.approx(0.0)


def test_tail_improvement_tracks_a_still_descending_run():
    assert tail_improvement(np.linspace(1.0, 0.5, 20)) > 0.1


def test_tail_improvement_is_negative_when_a_run_gets_worse():
    assert tail_improvement(np.linspace(0.5, 1.0, 20)) < 0


def test_tail_improvement_of_a_short_trajectory_is_zero():
    assert tail_improvement(np.array([0.5])) == 0.0


def test_a_cell_at_the_floor_is_converged():
    trajectory = np.linspace(1.0, 0.01, 20)
    assert classify(0.01, trajectory, floor=0.01, criterion=CRITERION) == CONVERGED


def test_a_flat_cell_far_from_the_floor_is_stalled():
    trajectory = np.concatenate([np.linspace(1.0, 0.5, 5), np.full(15, 0.5)])
    assert classify(0.5, trajectory, floor=0.01, criterion=CRITERION) == STALLED


def test_a_cell_still_descending_short_of_the_floor_is_a_candidate():
    trajectory = np.linspace(1.0, 0.1, 20)
    assert classify(0.1, trajectory, floor=0.01, criterion=CRITERION) == CANDIDATE


def test_assessment_aggregates_over_seeds_and_ranks_candidates_first():
    rows = []
    for seed in (1, 2, 3):
        # Converged: reaches the floor.
        rows.append(_row(10, 3, 0.5, 100, seed, np.linspace(0.5, 0.01, 40)))
        # Stalled: flat, far from the floor.
        rows.append(
            _row(
                20,
                8,
                20.0,
                100,
                seed,
                np.concatenate([np.linspace(1.0, 0.6, 10), np.full(30, 0.6)]),
            )
        )
        # Candidate: still descending, short of the floor.
        rows.append(_row(20, 5, 2.0, 100, seed, np.linspace(1.0, 0.08, 40)))

    assessed = assess(pl.DataFrame(rows), CRITERION)
    assert assessed.height == 3
    assert assessed["seeds"].to_list() == [3, 3, 3]
    assert assessed["verdict"][0] == CANDIDATE
    assert set(assessed["verdict"]) == {CANDIDATE, CONVERGED, STALLED}

    candidate = assessed.filter(pl.col("verdict") == CANDIDATE)
    assert candidate["k"][0] == 5
    assert candidate["headroom"][0] > 1.0


def test_the_floor_is_measured_from_the_sweep():
    rows = [_row(10, 3, 0.5, 100, seed, np.linspace(0.5, 0.02, 40)) for seed in (1, 2)]
    assessed = assess(pl.DataFrame(rows), CRITERION)
    assert assessed["igd_floor"][0] == pytest.approx(0.02)
    assert assessed["verdict"][0] == CONVERGED


def test_median_trajectories_are_keyed_by_factor_cell():
    rows = [_row(10, 3, 0.5, 100, seed, np.linspace(0.5, 0.1, 10)) for seed in (1, 2, 3)]
    trajectories = median_trajectories(pl.DataFrame(rows))
    assert list(trajectories) == [(10, 3, 0.5, 100)]
    assert trajectories[(10, 3, 0.5, 100)].shape == (10,)


def test_an_empty_sweep_is_rejected():
    with pytest.raises(ValueError, match="No runs to assess"):
        assess(pl.DataFrame())


def test_missing_columns_are_reported():
    with pytest.raises(ValueError, match="missing columns"):
        assess(pl.DataFrame({"n": [10], "k": [3]}))


def test_comfort_prefers_a_cell_far_from_both_thresholds():
    """Ranking on headroom alone would favour cells on the edge of stalling."""
    rows = []
    for seed in (1, 2):
        # Far from the front but barely descending: high headroom, low comfort.
        rows.append(
            _row(
                20,
                8,
                20.0,
                100,
                seed,
                np.concatenate([np.linspace(2.0, 0.9, 30), np.linspace(0.9, 0.85, 10)]),
            )
        )
        # Moderately short of the front and descending steadily.
        rows.append(_row(20, 5, 2.0, 100, seed, np.linspace(1.0, 0.1, 40)))
        # The floor.
        rows.append(_row(10, 3, 0.5, 100, seed, np.linspace(0.5, 0.01, 40)))

    assessed = assess(pl.DataFrame(rows), CRITERION)
    candidates = assessed.filter(pl.col("verdict") == CANDIDATE)

    assert candidates.height == 2
    # The barely-descending cell has the larger headroom...
    assert candidates.sort("headroom", descending=True)["k"][0] == 8
    # ...but the steadily-descending one is ranked first, and is recommended.
    assert candidates["k"][0] == 5
    assert candidates["comfort"][0] > candidates["comfort"][1]
