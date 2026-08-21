"""The optimizer runs from a supplied population and records every generation."""

import numpy as np
import pytest

from brbwarm.config import EMOConfig
from brbwarm.glue.emo import DEFAULT_ALGORITHM, effective_population_size, run_emo
from brbwarm.glue.problem_adapter import as_desdeo_problem
from brbwarm.prior.initialization import cold_latin_hypercube
from brbwarm.problem import ProblemFamily

CONFIG = EMOConfig(engine="desdeo", population_size=50)


@pytest.fixture(scope="module")
def completed_run():
    family = ProblemFamily(n=6, k=3, lam=2.0, epsilon=0.01)
    size = effective_population_size(DEFAULT_ALGORITHM, CONFIG.population_size)
    population = cold_latin_hypercube(size, family.n, seed=1)
    record, provenance = run_emo(
        as_desdeo_problem(family), population, CONFIG, budget=4, seed=1, algorithm=DEFAULT_ALGORITHM
    )
    return record, provenance, size


def test_the_record_starts_at_generation_one(completed_run):
    """The supplied population never passes a selector, so it is added by hand."""
    record, _, size = completed_run
    assert record["generation"].unique().sort().to_list() == [1, 2, 3, 4]
    assert record.filter(record["generation"] == 1).height == size


def test_the_record_carries_decisions_and_objectives(completed_run):
    record, _, _ = completed_run
    assert {"x_1", "x_6", "f_1", "f_2", "f_3", "generation"} <= set(record.columns)


def test_provenance_names_what_actually_ran(completed_run):
    _, provenance, size = completed_run
    assert provenance["algorithm"] == DEFAULT_ALGORITHM
    assert provenance["template"] == "Template1"
    assert provenance["selection"] == "NSGA3SelectorOptions"
    assert provenance["population_size"] == size
    assert provenance["budget_generations"] == 4
    assert provenance["generations_recorded"] == 4


def test_the_supplied_population_is_the_one_that_starts_the_run(completed_run):
    """Otherwise the arms would not differ in the way the study assumes."""
    record, _, size = completed_run
    family = ProblemFamily(n=6, k=3, lam=2.0, epsilon=0.01)
    population = cold_latin_hypercube(size, family.n, seed=1)

    first = record.filter(record["generation"] == 1)
    np.testing.assert_allclose(
        first.select([f"x_{i}" for i in range(1, 7)]).to_numpy(), population, atol=1e-12
    )
    np.testing.assert_allclose(
        first.select("f_1", "f_2", "f_3").to_numpy(), family.evaluate(population), atol=1e-9
    )


def test_the_effective_size_is_what_the_lattice_realises():
    """Asking for 100 reference vectors over three objectives yields 91."""
    assert effective_population_size("nsga3", 100) == 91
    assert effective_population_size("nsga3", 91) == 91


def test_an_unknown_algorithm_lists_the_available_ones():
    with pytest.raises(ValueError, match="Unknown algorithm 'nope'.*nsga3"):
        run_emo(
            as_desdeo_problem(ProblemFamily(n=4, k=2, lam=1.0, epsilon=0.0)),
            np.zeros((4, 4)),
            CONFIG,
            budget=2,
            seed=0,
            algorithm="nope",
        )


def test_a_nonpositive_budget_is_rejected():
    with pytest.raises(ValueError, match="budget must be positive"):
        run_emo(
            as_desdeo_problem(ProblemFamily(n=4, k=2, lam=1.0, epsilon=0.0)),
            np.zeros((4, 4)),
            CONFIG,
            budget=0,
            seed=0,
        )


@pytest.mark.parametrize(("size", "n"), [(0, 3), (5, 0)])
def test_latin_hypercube_rejects_degenerate_shapes(size, n):
    with pytest.raises(ValueError, match="must be positive"):
        cold_latin_hypercube(size, n, seed=0)


def test_latin_hypercube_is_space_filling_and_reproducible():
    first = cold_latin_hypercube(20, 5, seed=3)
    assert first.shape == (20, 5)
    assert ((first >= 0.0) & (first <= 1.0)).all()
    np.testing.assert_allclose(first, cold_latin_hypercube(20, 5, seed=3))
    # One point per stratum in every dimension is what makes it space-filling.
    for column in first.T:
        assert len(np.unique(np.floor(column * 20))) == 20


def test_lattice_sizes_match_what_desdeo_builds():
    """The arithmetic here must agree with the simplex DESDEO actually constructs."""
    from desdeo.tools.reference_vectors import create_simplex

    from brbwarm.glue.emo import lattice_population_sizes

    for size in lattice_population_sizes(3, 140):
        assert create_simplex(number_of_objectives=3, number_of_vectors=size).shape[0] == size


@pytest.mark.parametrize(
    ("target", "expected"),
    [(91, 91), (100, 105), (104, 105), (110, 105), (130, 136), (3, 3)],
)
def test_the_nearest_realisable_size_is_chosen_not_the_one_below(target, expected):
    """Rounding down can land much further from the target than rounding up."""
    from brbwarm.glue.emo import nearest_lattice_size

    assert nearest_lattice_size(target, 3) == expected


def test_a_tie_goes_to_the_larger_size():
    from brbwarm.glue.emo import nearest_lattice_size

    # 50 sits exactly between 45 and 55.
    assert nearest_lattice_size(50, 3) == 55


def test_every_algorithm_gets_the_same_size():
    """Otherwise equal generations would not be equal evaluations."""
    from brbwarm.glue.emo import nearest_lattice_size

    size = nearest_lattice_size(100, 3)
    assert size == 105
    assert {effective_population_size(name, size) for name in ("nsga2", "nsga3", "rvea")} == {105}


def test_the_lattice_binds_algorithms_that_would_accept_any_size():
    """A size chosen per algorithm would put two runs on different budgets.

    It has to hold across sweeps run separately too, so the size follows from
    the study rather than from whichever optimizers happen to be present.
    """
    from brbwarm.glue.emo import nearest_lattice_size, uses_reference_vectors

    assert not uses_reference_vectors("nsga2")
    assert uses_reference_vectors("nsga3")
    # NSGA-II would take 100, but is held to the lattice regardless.
    assert effective_population_size("nsga2", 100) == 100
    assert effective_population_size("nsga2", nearest_lattice_size(100, 3)) == 105
