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
from math import comb
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from brbwarm.config import EMOConfig
from brbwarm.glue.population import population_to_frame

if TYPE_CHECKING:
    from desdeo.problem import Problem
    from desdeo.tools.message import Message
    from desdeo.tools.patterns import Publisher

DEFAULT_ALGORITHM = "nsga3"


def uses_reference_vectors(algorithm: str) -> bool:
    """Return whether *algorithm* carries its population in reference vectors.

    Args:
        algorithm: Name of the optimizer.

    Returns:
        True when the algorithm's selection is driven by reference vectors, and
        so cannot take an arbitrary population size.
    """
    options = _options_factory(algorithm or DEFAULT_ALGORITHM)()
    return getattr(options.template.selection, "reference_vector_options", None) is not None


def lattice_population_sizes(n_objectives: int, upper: int) -> list[int]:
    """Return every population size a simplex lattice realises, up to *upper*.

    Args:
        n_objectives: Number of objectives.
        upper: Largest size to consider; the first size at or above it is the
            last returned, so a target can always be bracketed.

    Returns:
        The realisable sizes, ascending.

    Raises:
        ValueError: If *n_objectives* is below two or *upper* is not positive.
    """
    if n_objectives < 2:
        raise ValueError(f"n_objectives must be at least 2, got {n_objectives}.")
    if upper <= 0:
        raise ValueError(f"upper must be positive, got {upper}.")

    sizes = []
    resolution = 1
    while True:
        # The count a simplex lattice of this resolution produces, matching
        # what DESDEO's create_simplex builds.
        size = comb(resolution + n_objectives - 1, n_objectives - 1)
        sizes.append(size)
        if size >= upper:
            return sizes
        resolution += 1


def nearest_lattice_size(target: int, n_objectives: int = 3) -> int:
    """Return the population size to run every optimizer at.

    Reference-vector methods carry their population in their reference vectors
    and so realise only the counts a simplex lattice produces. Methods without
    reference vectors take any size, but they are held to the lattice too: a
    size chosen per algorithm would leave two runs on different evaluation
    budgets, and comparing them at equal generations would be meaningless. The
    size is a property of the study  (of how many objectives it has and what
    population it wants) not of whichever optimizer happens to be running, so
    it also holds across sweeps run separately.

    Rounding down would be the obvious way to land on the lattice, but it can
    fall much further from the target than rounding up: over three objectives a
    request of 100 sits between 91 and 105, and 105 is the nearer. Ties go to
    the larger, which covers the front more finely.

    Args:
        target: The population size wanted.
        n_objectives: Number of objectives.

    Returns:
        The nearest size a simplex lattice realises.
    """
    sizes = lattice_population_sizes(n_objectives, target)
    return min(sizes, key=lambda size: (abs(size - target), -size))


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
    if not uses_reference_vectors(algorithm):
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


class _EvaluationTally:
    """Listen on the run's message bus for the evaluation count.

    The constructor hands back neither the terminator nor the selector, only the
    publisher they talk through. A subscriber records the terminator's running
    evaluation count, which the archive cannot give since it keeps only
    selected individuals.
    """

    def __init__(self, publisher: "Publisher") -> None:
        from desdeo.tools.message import TerminatorMessageTopics
        from desdeo.tools.patterns import Subscriber

        topics = TerminatorMessageTopics
        owner = self

        class Listener(Subscriber):
            @property
            def interested_topics(self) -> list[Any]:
                return [topics.EVALUATION]

            @property
            def provided_topics(self) -> dict[int, list[Any]]:
                # One entry per verbosity level: the subscriber base class
                # registers what it provides at its own level on creation.
                return {0: [], 1: [], 2: []}

            def update(self, message: "Message") -> None:
                if message.topic == topics.EVALUATION:
                    owner.value = int(message.value)

            def state(self) -> list[Any]:
                return []

        self.value = 0
        # Subscribed on creation by the base class, to the topics it names.
        self._listener = Listener(publisher=publisher, verbosity=0)


def run_emo(
    problem: "Problem",
    initial_population: np.ndarray,
    emo_config: EMOConfig,
    budget: int,
    seed: int,
    algorithm: str = DEFAULT_ALGORITHM,
    evaluations: int | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run the optimizer and return its run record and provenance.

    Args:
        problem: The problem to solve.
        initial_population: Array of shape ``(population_size, n)`` in ``[0, 1]``.
        emo_config: Operator settings, identical across arms.
        budget: Budget horizon, in generations.
        seed: Seed for the run.
        algorithm: Which optimizer to run.
        evaluations: If given, stop by evaluations spent rather than by
            generations. Optimizers spend different numbers of evaluations
            per generation, RVEA far fewer and IBEA slightly more than
            NSGA-III at the same population, so a generation budget is not
            comparable across them and an evaluation budget is.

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
    if evaluations is not None:
        if evaluations <= 0:
            raise ValueError(f"evaluations must be positive, got {evaluations}.")
        from desdeo.emo.options.termination import MaxEvaluationsTerminatorOptions

        # A plain evaluations terminator. DESDEO's composite terminator resets
        # its children's notifications and the inner evaluation count never
        # updates, so combining this with a generation cap is not an option;
        # RVEA, whose penalty schedule needs max_generations, cannot take an
        # evaluation budget through this path.
        template.termination = MaxEvaluationsTerminatorOptions(max_evaluations=evaluations)
    else:
        template.termination.max_generations = budget

    vector_options = getattr(template.selection, "reference_vector_options", None)
    if vector_options is not None:
        vector_options.number_of_vectors = emo_config.population_size
        vector_options.lattice_resolution = None
    # Selectors without reference vectors, NSGA-II among them, carry the
    # population as a plain size on the selector. Left unset it stays at the
    # template's default of 100 whatever was asked for.
    if hasattr(template.selection, "population_size"):
        template.selection.population_size = emo_config.population_size
    # Tournament mate selection decides how many parents, and so how many
    # offspring, a generation produces. Its default of 100 winners is
    # independent of the population, so at any other size the run would spend
    # a hundred evaluations a generation whatever was asked for.
    mate_selection = getattr(template, "mate_selection", None)
    if mate_selection is not None and hasattr(mate_selection, "winner_size"):
        mate_selection.winner_size = emo_config.population_size

    symbols = [variable.symbol for variable in problem.variables]
    if len(symbols) != initial_population.shape[1]:
        raise ValueError(
            f"{problem.name} has {len(symbols)} variables, but the initial population "
            f"has {initial_population.shape[1]} columns."
        )
    template.generator = ArchiveGeneratorOptions(
        solutions=population_to_frame(initial_population, symbols), outputs=pl.DataFrame()
    )

    if evaluations is not None:
        strategy = getattr(template.selection, "parameter_adaptation_strategy", None)
        if strategy is not None:
            # RVEA's penalty and adaptation read either generation or evaluation
            # messages, chosen by this strategy; the default is generation based
            # and an evaluations terminator sends no generation messages.
            from desdeo.emo.operators.selection import ParameterAdaptationStrategy

            template.selection.parameter_adaptation_strategy = (
                ParameterAdaptationStrategy.FUNCTION_EVALUATION_BASED
            )
    run, extras = emo_constructor(options, problem)
    tally = _EvaluationTally(extras.publisher) if evaluations is not None else None
    run()
    spent = tally.value if tally is not None else None

    if extras.archive is None or extras.archive.selections is None:
        raise ValueError("The run produced no archived selections; cannot build a run record.")

    selections = extras.archive.selections
    initial = _evaluate_initial(problem, initial_population, symbols, selections.columns)
    # Some selectors, NSGA-II and IBEA among them, pass the initial population
    # through as their first selection, and the archive files it under
    # generation 1, the label the initial block already carries. Kept, that
    # generation would hold the same population twice, and the generation
    # count would differ between optimizers at one evaluation budget.
    selections = selections.filter(pl.col("generation").cast(pl.Int64) > 1)
    # The archive types `generation` narrower than the literal we attach, so
    # settle on one width before stacking the two blocks.
    record = pl.concat([initial, selections.select(initial.columns)], how="vertical").with_columns(
        pl.col("generation").cast(pl.Int64)
    )
    record = _canonical_objectives(problem, record)

    provenance = {
        "algorithm": algorithm,
        "template": template.name,
        "population_size": int(initial_population.shape[0]),
        "budget_generations": budget,
        "budget_evaluations": evaluations,
        "evaluations_spent": int(spent) if spent is not None else None,
        "generations_recorded": int(record["generation"].n_unique()),
        "selection": type(template.selection).__name__,
        "crossover": type(template.crossover).__name__,
        "mutation": type(template.mutation).__name__,
        "seed": seed,
    }
    return record, provenance


def _canonical_objectives(problem: "Problem", record: pl.DataFrame) -> pl.DataFrame:
    """Rename a problem's objective columns to ``f_1 .. f_n``.

    A run record is this study's artifact, not DESDEO's, and everything that
    reads one afterwards, the metrics, the stored fronts, the dashboard, refers
    to objectives by position.

    Args:
        problem: The problem the record came from.
        record: The run record, carrying that problem's objective columns.

    Returns:
        The record with objectives renamed by position. Columns that already
        carry the canonical name are left alone.
    """
    # DESDEO evaluates every objective twice: under its own symbol as stated,
    # and under ``<symbol>_min`` in the form the optimizer minimises, which
    # is the negation for an objective to be maximised. The record keeps the
    # minimised form, so that it agrees with the family's own evaluation and
    # a stored front, both of which minimise every objective.
    renames = {}
    stated: list[str] = []
    for index, objective in enumerate(problem.objectives):
        canonical = f"f_{index + 1}"
        source = f"{objective.symbol}_min"
        if source in record.columns:
            # The objective as stated is a second copy under its own name;
            # dropped so that nothing downstream can read it by mistake.
            if objective.symbol != canonical and objective.symbol in record.columns:
                stated.append(objective.symbol)
        else:
            source = objective.symbol
        if source != canonical and source in record.columns:
            renames[source] = canonical
    record = record.drop(stated)
    if not renames:
        return record
    # A problem could name one objective f_2 and another something else, so
    # drop any canonical column not claimed by the objective it names.
    clashing = [name for name in renames.values() if name in record.columns]
    return record.drop(clashing).rename(renames)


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
