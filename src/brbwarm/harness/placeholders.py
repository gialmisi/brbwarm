"""Stand-in problem, search, and metric used to exercise the workflow.

These are not final. These exist so the file-based DAG, the seeding, and the
artifact paths can be run and verified before the real problem family, the real
optimizer, and the real indicators are introduced. Everything here is selected by
``engine: placeholder`` in the configuration and is replaced later by
``engine: desdeo``.

Each function is deterministic given its generator, so a cell reproduces exactly.
"""

import numpy as np
import polars as pl

from brbwarm.glue.population import variable_symbols

# Number of objectives the stand-in problem reports, matching the real family.
N_OBJECTIVES = 3
# Fraction of a population kept as parents between stand-in generations.
_ELITE_FRACTION = 0.5
# Standard deviation of the stand-in mutation.
_STEP = 0.1


def evaluate(population: np.ndarray) -> np.ndarray:
    """Evaluate the stand-in three-objective problem.

    A separable, unimodal function with an obvious optimum. Chosen only because
    its behaviour is easy to eyeball while checking that artifacts flow.

    Args:
        population: Decision vectors of shape ``(n_individuals, n_variables)``.

    Returns:
        Objective vectors of shape ``(n_individuals, 3)``.
    """
    array = np.atleast_2d(np.asarray(population, dtype=float))
    targets = np.linspace(0.0, 1.0, N_OBJECTIVES)
    return np.stack([np.mean((array - target) ** 2, axis=1) for target in targets], axis=1)


def random_initial_population(
    population_size: int, n_variables: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw a uniform random initial population.

    The stand-in for both the Latin-hypercube baseline and the rule-base sampler.

    Args:
        population_size: Number of individuals.
        n_variables: Number of decision variables.
        rng: Seeded generator.

    Returns:
        Array of shape ``(population_size, n_variables)`` with entries in ``[0, 1]``.
    """
    return rng.random((population_size, n_variables))


def random_search(
    initial_population: np.ndarray, budget: int, rng: np.random.Generator
) -> pl.DataFrame:
    """Run a stand-in search and return a per-generation run record.

    Elitist random mutation: each generation evaluates the population, keeps the
    better half, and perturbs resampled copies of it. The initial population is
    genuinely consumed, so a cell's record depends on the artifact upstream of it.

    Args:
        initial_population: Array of shape ``(population_size, n_variables)``.
        budget: Number of generations to run.
        rng: Seeded generator.

    Returns:
        A frame of decision vectors, objective vectors, ``fitness``, and
        ``generation``, one block of rows per generation.

    Raises:
        ValueError: If *budget* is not positive.
    """
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}.")

    population = np.asarray(initial_population, dtype=float)
    population_size, n_variables = population.shape
    symbols = variable_symbols(n_variables)
    n_elite = max(1, int(_ELITE_FRACTION * population_size))
    blocks: list[pl.DataFrame] = []

    for generation in range(1, budget + 1):
        objectives = evaluate(population)
        fitness = objectives.sum(axis=1)
        blocks.append(
            pl.DataFrame(population, schema=symbols, orient="row")
            .with_columns(
                **{f"f_{i + 1}": pl.Series(objectives[:, i]) for i in range(N_OBJECTIVES)}
            )
            .with_columns(fitness=pl.Series(fitness), generation=pl.lit(generation, pl.Int64))
        )
        elite = population[np.argsort(fitness)[:n_elite]]
        parents = elite[rng.integers(0, n_elite, population_size)]
        population = np.clip(parents + rng.normal(0.0, _STEP, parents.shape), 0.0, 1.0)

    return pl.concat(blocks, how="vertical")


def summarise(run_record: pl.DataFrame) -> dict[str, object]:
    """Reduce a run record to a stand-in metric.

    Best fitness per generation, the shape a real convergence trajectory will
    take, so downstream aggregation can be built against it now.

    Args:
        run_record: A frame carrying ``fitness`` and ``generation`` columns.

    Returns:
        Mapping with the per-generation trajectory and its final value.
    """
    per_generation = (
        run_record.group_by("generation").agg(pl.col("fitness").min()).sort("generation")
    )
    trajectory = [float(value) for value in per_generation["fitness"]]
    return {
        "generations": len(trajectory),
        "best_fitness_trajectory": trajectory,
        "final_best_fitness": trajectory[-1],
    }
