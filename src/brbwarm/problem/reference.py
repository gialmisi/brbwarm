"""Building and storing a reference front for a problem that has no analytic one.

* An approximated front is only as good as the runs that made it. IGD
  against it is a comparison with the best anyone found, not with the truth, and
  a later result that beats it would show the front was lacking rather than that
  the result was wrong.
* It has to be generated once and then left alone. Regenerating with
  different settings moves changes the front, and IGD values stop being
  comparable. That is why the front is written to a file with a record of exactly
  what produced it, rather than recomputed per run.

Pooling several optimizers is what makes the front worth trusting: each has its
own bias about which parts of a front it reaches, and the union of three covers
more than any one of them.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from brbwarm.problem.base import ReferentialProblem

# Optimizers pooled to build a front. Reference-vector and dominance-based
# methods spread differently, so the union covers more than any one.
DEFAULT_ALGORITHMS = ("nsga3", "rvea", "nsga2")

# Population each of them runs at. Large: this is done once, and a finer front
# makes a better yardstick for every run measured against it.
DEFAULT_POPULATION = 1000

# Generations each of them runs for. Long, for the same reason.
DEFAULT_GENERATIONS = 2000

# Seeds per optimizer. More runs reach more of the front.
DEFAULT_SEEDS = (1, 2, 3)

# Where fronts are kept. Version-controlled rather than left among results: a
# front is an input to every measurement, not an output of one.
DEFAULT_DIRECTORY = Path("data/reference_fronts")


@dataclass(frozen=True)
class ReferenceFront:
    """An approximated front and the record of what produced it.

    Attributes:
        objectives: Non-dominated objective vectors, shape ``(n_points, n_objectives)``.
        variables: The decision vectors that produced them, shape
            ``(n_points, n)``, or ``None`` for a front stored before these were
            kept. A front is the only record of what a good design looks like
            for a problem with no analytic Pareto set, so discarding them would
            leave nothing to point a prior at.
        provenance: What was run to find them.
    """

    objectives: np.ndarray
    provenance: dict[str, object]
    variables: np.ndarray | None = None

    def __len__(self) -> int:
        """Return how many points the front holds."""
        return len(self.objectives)


def front_path(problem: str, instance: str, directory: Path = DEFAULT_DIRECTORY) -> Path:
    """Return where a problem instance's front is kept.

    Args:
        problem: The problem's registered name.
        instance: What distinguishes this instance of it, such as its dimension.
        directory: Where fronts are kept.

    Returns:
        The path of the front's data file. Its provenance sits beside it with a
        ``.json`` suffix.
    """
    return Path(directory) / f"{problem}_{instance}.parquet"


def _provenance_path(path: Path) -> Path:
    """Return the path of the record sitting beside a front."""
    return path.with_suffix(".json")


def save_reference_front(path: str | Path, front: ReferenceFront) -> Path:
    """Write a front and its record.

    Args:
        path: Destination for the front itself.
        front: The front to write.

    Returns:
        The path written.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    width = np.asarray(front.objectives).shape[1]
    frame = pl.DataFrame(
        front.objectives, schema=[f"f_{i + 1}" for i in range(width)], orient="row"
    )
    if front.variables is not None:
        schema = [f"x_{index + 1}" for index in range(front.variables.shape[1])]
        frame = pl.concat(
            [frame, pl.DataFrame(front.variables, schema=schema, orient="row")], how="horizontal"
        )
    frame.write_parquet(destination)
    _provenance_path(destination).write_text(
        json.dumps(front.provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


def load_reference_front(path: str | Path) -> ReferenceFront:
    """Read a front and its record.

    Args:
        path: The front's data file.

    Returns:
        The front.

    Raises:
        FileNotFoundError: If no front has been generated at that path. The
            message says how to make one, since a missing front is a step not
            yet taken rather than a broken installation.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"No reference front at {source}. Generate one with "
            f"`brbwarm reference-front`, then keep it: IGD values are only "
            f"comparable against the same front."
        )
    frame = pl.read_parquet(source)
    objective_names = sorted(
        (c for c in frame.columns if re.fullmatch(r"f_\d+", c)), key=lambda c: int(c[2:])
    )
    objectives = frame.select(objective_names).to_numpy()
    columns = [name for name in frame.columns if name.startswith("x_")]
    variables = np.asarray(frame.select(columns).to_numpy(), dtype=float) if columns else None
    record = _provenance_path(source)
    provenance = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    return ReferenceFront(
        objectives=np.asarray(objectives, dtype=float),
        variables=variables,
        provenance=provenance,
    )


def non_dominated_of(objectives: np.ndarray) -> np.ndarray:
    """Return the non-dominated rows of *objectives*, duplicates removed.

    Args:
        objectives: Objective vectors of shape ``(n_points, 3)``.

    Returns:
        The non-dominated subset.

    Raises:
        ValueError: If *objectives* is empty.
    """
    from desdeo.tools.non_dominated_sorting import non_dominated

    array = np.asarray(objectives, dtype=float)
    if array.size == 0:
        raise ValueError("No objectives to filter.")
    unique = np.unique(array, axis=0)
    return unique[non_dominated(unique)]


def non_dominated_indices(objectives: np.ndarray) -> np.ndarray:
    """Return the indices of the non-dominated rows, duplicates removed.

    The paired form of :func:`non_dominated_of`, for when the decision vectors
    that produced the objectives have to survive the filter alongside them.

    Args:
        objectives: Objective vectors of shape ``(n_points, 3)``.

    Returns:
        Indices into *objectives*, in ascending order.

    Raises:
        ValueError: If *objectives* is empty.
    """
    from desdeo.tools.non_dominated_sorting import non_dominated

    array = np.asarray(objectives, dtype=float)
    if array.size == 0:
        raise ValueError("No objectives to filter.")
    _, first = np.unique(array, axis=0, return_index=True)
    first = np.sort(first)
    keep = non_dominated(array[first])
    return first[keep]


def generate_reference_front(
    family: ReferentialProblem,
    problem: str,
    algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS,
    population_size: int = DEFAULT_POPULATION,
    generations: int = DEFAULT_GENERATIONS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> ReferenceFront:
    """Approximate a problem's front by pooling several long runs.

    Args:
        family: The problem to approximate a front for.
        problem: Its registered name, recorded in the provenance.
        algorithms: Optimizers to pool.
        population_size: Population each runs at, before it is resolved to one
            the reference-vector methods realise.
        generations: Generations each runs for.
        seeds: Seeds per optimizer.

    Returns:
        The non-dominated set of every final population, and a record of what
        produced it.

    Raises:
        ValueError: If no algorithms or seeds were given.
    """
    from brbwarm.config import EMOConfig
    from brbwarm.glue.emo import nearest_lattice_size, run_emo
    from brbwarm.glue.problem_adapter import as_desdeo_problem
    from brbwarm.prior.initialization import cold_latin_hypercube

    if not algorithms:
        raise ValueError("At least one algorithm is needed to build a front.")
    if not seeds:
        raise ValueError("At least one seed is needed to build a front.")

    realised = nearest_lattice_size(population_size, getattr(family, "n_objectives", 3))
    desdeo_problem = as_desdeo_problem(family)
    config = EMOConfig(engine="desdeo", population_size=realised)

    # Read the variable symbols off the problem: a real one names them after
    # what they are, not x_1..x_n. Objectives are already canonical by the time
    # a run record is built.
    symbols = [variable.symbol for variable in desdeo_problem.variables]
    objective_symbols = [objective.symbol for objective in desdeo_problem.objectives]

    pooled_objectives, pooled_variables = [], []
    for algorithm in algorithms:
        for seed in seeds:
            population = cold_latin_hypercube(realised, family.n, seed=seed)
            record, _ = run_emo(
                desdeo_problem, population, config, generations, seed, algorithm=algorithm
            )
            final = record.filter(pl.col("generation") == record["generation"].max())
            pooled_objectives.append(final.select(objective_symbols).to_numpy())
            pooled_variables.append(final.select(symbols).to_numpy())

    all_objectives = np.vstack(pooled_objectives)
    all_variables = np.vstack(pooled_variables)

    # An infeasible solution can dominate every feasible one, so a front pooled
    # without checking would be a fiction and every IGD measured against it
    # would be wrong. Problems stated without constraints report no violation
    # and pass through unchanged.
    pooled = len(all_objectives)
    violations = getattr(family, "violations", None)
    if violations is not None:
        feasible = violations(all_variables) == 0.0
        if not feasible.any():
            raise ValueError(
                f"Every pooled solution for {problem} breaks a constraint, so there is no "
                "front to store. The optimizer never reached the feasible region."
            )
        all_objectives = all_objectives[feasible]
        all_variables = all_variables[feasible]

    keep = non_dominated_indices(all_objectives)
    objectives = all_objectives[keep]
    variables = all_variables[keep]
    return ReferenceFront(
        objectives=objectives,
        variables=variables,
        provenance={
            "problem": problem,
            "instance": family.instance_key,
            "algorithms": list(algorithms),
            "seeds": list(seeds),
            "population_size": realised,
            "population_size_requested": population_size,
            "generations": generations,
            "pooled_solutions": pooled,
            "pooled_feasible": int(len(all_objectives)),
            "front_points": int(len(objectives)),
        },
    )
