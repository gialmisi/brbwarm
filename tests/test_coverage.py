"""Set coverage and design novelty behave as their definitions say."""

import numpy as np
import polars as pl
import pytest

from brbwarm.metrics.coverage import (
    coverage_trajectory,
    design_novelty,
    dominates,
    set_coverage,
)


def test_a_set_that_dominates_everything_covers_fully():
    a = np.array([[0.0, 0.0]])
    b = np.array([[1.0, 1.0], [0.5, 2.0], [3.0, 0.1]])
    assert set_coverage(a, b) == 1.0
    assert set_coverage(b, a) == 0.0


def test_identical_sets_cover_nothing():
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert set_coverage(a, a) == 0.0
    assert set_coverage(a, a.copy()) == 0.0


def test_coverage_is_the_share_dominated():
    a = np.array([[0.0, 0.5]])
    b = np.array([[0.1, 0.6], [0.0, 0.4], [1.0, 1.0], [0.0, 0.5]])
    # dominated: (0.1,0.6) and (1,1); not (0,0.4), which is better on f2; not (0,0.5), which is equal
    assert set_coverage(a, b) == pytest.approx(0.5)


def test_coverage_of_empty_is_zero():
    assert set_coverage(np.zeros((0, 2)), np.array([[1.0, 1.0]])) == 0.0
    assert set_coverage(np.array([[0.0, 0.0]]), np.zeros((0, 2))) == 0.0


def test_dominates_is_strict_somewhere():
    assert not dominates(np.array([[1.0, 1.0]]), np.array([[1.0, 1.0]]))[0]
    assert dominates(np.array([[1.0, 0.9]]), np.array([[1.0, 1.0]]))[0]


def test_novelty_is_zero_on_a_reference_design_and_euclidean_off_it():
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    designs = np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.0], [1.0, 1.0, 0.9]])
    got = design_novelty(designs, reference)
    assert got[0] == 0.0
    assert got[1] == pytest.approx(0.5)
    assert got[2] == pytest.approx(0.1)


def test_novelty_needs_a_reference():
    with pytest.raises(ValueError):
        design_novelty(np.zeros((2, 3)), np.zeros((0, 3)))


def _record(points_by_generation, feasible=None):
    blocks = []
    for generation, points in enumerate(points_by_generation, start=1):
        block = pl.DataFrame(points, schema=["f_1", "f_2"], orient="row").with_columns(
            pl.lit(generation).alias("generation")
        )
        if feasible is not None:
            block = block.with_columns(pl.lit(feasible[generation - 1]).alias("g_1"))
        blocks.append(block)
    return pl.concat(blocks)


def test_coverage_trajectory_is_read_in_both_directions_per_generation():
    close = [[0.0, 1.0], [1.0, 0.0]]
    far = [[0.5, 1.5], [1.5, 0.5]]
    warm = _record([close, close])
    cold = _record([far, close])
    generations, warm_over_cold = coverage_trajectory(warm, cold)
    assert generations.tolist() == [1, 2]
    assert warm_over_cold.tolist() == [1.0, 0.0]
    assert coverage_trajectory(cold, warm)[1].tolist() == [0.0, 0.0]


def test_coverage_trajectory_skips_infeasible_members_and_unshared_generations():
    close = [[0.0, 1.0], [1.0, 0.0]]
    far = [[0.5, 1.5], [1.5, 0.5]]
    # The covering run's only generation is infeasible, so it covers nothing.
    warm = _record([close], feasible=[1.0])
    cold = _record([far, far], feasible=[-1.0, -1.0])
    generations, values = coverage_trajectory(warm, cold)
    assert generations.tolist() == [1]
    assert values.tolist() == [0.0]
    with pytest.raises(ValueError, match="generation"):
        coverage_trajectory(warm.drop("generation"), cold)
