"""Running a DESDEO optimizer from an externally supplied initial population.

An ``ArchiveGeneratorOptions`` assigned to ``EMOOptions.template.generator``
hands the optimizer a population we built, in place of the generator it would
otherwise construct for itself. Every other option is left at the algorithm's
documented defaults and is identical across arms, so the initial population is
the only thing that varies.

The run record is assembled from the archive of selected populations, with the
supplied initial population prepended as generation 1: it never passes through a
selector, so the archive does not see it, and without it every convergence curve
would be missing the point that the arms actually differ at.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from brbwarm.config import EMOConfig
from brbwarm.glue.population import population_to_frame, variable_symbols

if TYPE_CHECKING:
    from desdeo.problem import Problem

#: Algorithm used when the configuration does not name one. NSGA-III is the
#: standard front-approximating template, and the one DESDEO's own defaults
#: treat as the reference implementation for three objectives.
DEFAULT_ALGORITHM = "nsga3"


def effective_population_size(algorithm: str, population_size: int, n_objectives: int = 3) -> int:
    """Return the population size the algorithm will actually work with.

    Reference-vector algorithms carry their population size in their reference
    vectors, and a simplex lattice only realises certain counts: asking for 100
    vectors over three objectives yields 91. Supplying an initial population of
    a different size would leave the first generation under almost no selection
    pressure, and would make the evaluation budget differ from
    ``population_size * generations``. So the initial population is built at the
    size the algorithm will settle on, not the size that was asked for.

    Args:
        algorithm: Name of the optimizer.
        population_size: The size asked for.
        n_objectives: Number of objectives.

    Returns:
        The realised population size, which for algorithms without reference
        vectors is just the one asked for.
    """
    options = _options_factory(algorithm or DEFAULT_ALGORITHM)()
    vector_options = getattr(options.template.selection, "reference_vector_options", None)
    if vector_options is None:
        return population_size

    from desdeo.tools.reference_vectors import create_simplex

    vectors = create_simplex(number_of_objectives=n_objectives, number_of_vectors=population_size)
    return int(vectors.shape[0])


def _options_factory(algorithm: str) -> Callable[[], Any]:
    """Return the DESDEO options factory named by *algorithm*.

    Args:
        algorithm: Name such as ``nsga3`` or ``rvea``.

    Returns:
        The factory producing that algorithm's default options.

    Raises:
        ValueError: If DESDEO exposes no such factory.
    """
    from desdeo.emo.options import algorithms as desdeo_algorithms

    factory = getattr(desdeo_algorithms, f"{algorithm}_options", None)
    if factory is None:
        available = sorted(
            name.removesuffix("_options")
            for name in dir(desdeo_algorithms)
            if name.endswith("_options")
        )
        raise ValueError(f"Unknown algorithm {algorithm!r}. DESDEO provides: {available}.")
    return factory


def run_emo(
    problem: "Problem",
    initial_population: np.ndarray,
    emo_config: EMOConfig,
    budget: int,
    seed: int,
    algorithm: str = DEFAULT_ALGORITHM,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run the optimizer and return its run record and provenance.

    Args:
        problem: The problem to solve.
        initial_population: Array of shape ``(population_size, n)`` in ``[0, 1]``.
        emo_config: Operator settings, identical across arms.
        budget: Budget horizon, in generations.
        seed: Seed for the run.
        algorithm: Which optimizer to run.

    Returns:
        A pair of the per-generation run record: decision vectors, objective
        vectors, and a ``generation`` column, and a dictionary recording what
        actually ran.

    Raises:
        ValueError: If *budget* is not positive or the archive stayed empty.
    """
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}.")

    from desdeo.emo.options.generator import ArchiveGeneratorOptions
    from desdeo.emo.options.templates import emo_constructor

    options = _options_factory(algorithm or DEFAULT_ALGORITHM)()
    template = options.template
    template.seed = seed
    template.termination.max_generations = budget

    vector_options = getattr(template.selection, "reference_vector_options", None)
    if vector_options is not None:
        vector_options.number_of_vectors = emo_config.population_size
        vector_options.lattice_resolution = None

    symbols = variable_symbols(initial_population.shape[1])
    template.generator = ArchiveGeneratorOptions(
        solutions=population_to_frame(initial_population, symbols), outputs=pl.DataFrame()
    )

    run, extras = emo_constructor(options, problem)
    run()

    if extras.archive is None or extras.archive.selections is None:
        raise ValueError("The run produced no archived selections; cannot build a run record.")

    selections = extras.archive.selections
    initial = _evaluate_initial(problem, initial_population, symbols, selections.columns)
    # The archive types `generation` narrower than the literal we attach, so
    # settle on one width before stacking the two blocks.
    record = pl.concat([initial, selections.select(initial.columns)], how="vertical").with_columns(
        pl.col("generation").cast(pl.Int64)
    )

    provenance = {
        "algorithm": algorithm,
        "template": template.name,
        "population_size": int(initial_population.shape[0]),
        "budget_generations": budget,
        "generations_recorded": int(record["generation"].n_unique()),
        "selection": type(template.selection).__name__,
        "crossover": type(template.crossover).__name__,
        "mutation": type(template.mutation).__name__,
        "seed": seed,
    }
    return record, provenance


def _evaluate_initial(
    problem: "Problem",
    initial_population: np.ndarray,
    symbols: list[str],
    columns: list[str],
) -> pl.DataFrame:
    """Return the initial population as a generation-1 block of the run record."""
    from desdeo.problem.evaluator import PolarsEvaluator

    frame = population_to_frame(initial_population, symbols)
    evaluated = PolarsEvaluator(problem).evaluate(frame)
    block = evaluated.with_columns(generation=pl.lit(1, pl.Int32))
    # The archive carries whatever columns the selector emitted; keep only the
    # ones both sides share so the two blocks concatenate cleanly.
    shared = [name for name in columns if name in block.columns]
    return block.select(shared)
