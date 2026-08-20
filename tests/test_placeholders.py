"""The stand-ins produce well-formed, reproducible artifacts."""

import numpy as np
import pytest

from brbwarm.harness import placeholders


def _population(size=8, n=4, seed=0):
    return placeholders.random_initial_population(size, n, np.random.default_rng(seed))


def test_evaluate_returns_three_objectives():
    assert placeholders.evaluate(_population()).shape == (8, placeholders.N_OBJECTIVES)


def test_evaluate_accepts_a_single_point():
    assert placeholders.evaluate(np.zeros(4)).shape == (1, placeholders.N_OBJECTIVES)


def test_initial_population_lies_in_the_unit_cube():
    population = _population()
    assert population.shape == (8, 4)
    assert ((population >= 0.0) & (population <= 1.0)).all()


def test_run_record_carries_one_block_per_generation():
    record = placeholders.random_search(_population(), 5, np.random.default_rng(1))
    assert record["generation"].unique().sort().to_list() == [1, 2, 3, 4, 5]
    assert record.height == 5 * 8
    assert {"x_1", "x_4", "f_1", "f_3", "fitness", "generation"} <= set(record.columns)


def test_search_is_reproducible_under_its_seed():
    population = _population()
    first = placeholders.random_search(population, 4, np.random.default_rng(3))
    second = placeholders.random_search(population, 4, np.random.default_rng(3))
    assert first.equals(second)


def test_search_depends_on_the_initial_population():
    a = placeholders.random_search(_population(seed=0), 4, np.random.default_rng(3))
    b = placeholders.random_search(_population(seed=1), 4, np.random.default_rng(3))
    assert not a.equals(b)


def test_search_stays_in_the_unit_cube():
    record = placeholders.random_search(_population(), 6, np.random.default_rng(2))
    decisions = record.select("x_1", "x_2", "x_3", "x_4").to_numpy()
    assert ((decisions >= 0.0) & (decisions <= 1.0)).all()


def test_nonpositive_budget_is_rejected():
    with pytest.raises(ValueError, match="budget must be positive"):
        placeholders.random_search(_population(), 0, np.random.default_rng(0))


def test_summary_trajectory_matches_the_budget():
    record = placeholders.random_search(_population(), 7, np.random.default_rng(0))
    summary = placeholders.summarise(record)
    assert summary["generations"] == 7
    assert len(summary["best_fitness_trajectory"]) == 7
    assert summary["final_best_fitness"] == summary["best_fitness_trajectory"][-1]
