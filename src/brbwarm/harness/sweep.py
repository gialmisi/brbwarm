"""Running a sweep: every arm on every problem, optimizer, population and seed.

One cell is one problem, one optimizer and one population size; every seed
and every arm of the cell runs inside it. Every arm starts the same optimizer
from its own initial population and runs to the same evaluation budget. What
is kept per arm and seed is the trajectory of each indicator over
generations, the share of the population that is feasible per generation,
the set coverage against the cold arm in both directions per generation, and
two scalars read off the trajectories: the head start, the generation at
which the cold arm first reaches the arm's generation-one value, and the
catch-up, the first generation at which the cold arm is no worse than the arm.

Each cell is written as its own JSON file, ``{algorithm}_p{population}/
{problem}.json`` under the results directory, so that a workflow can run
cells as separate jobs and a report can be made from whichever have
finished.
"""

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from brbwarm.config import EMOConfig, SweepConfig
from brbwarm.glue.emo import nearest_lattice_size, run_emo
from brbwarm.glue.problem_adapter import as_desdeo_problem
from brbwarm.harness.environment import library_provenance
from brbwarm.metrics.convergence import summarise_convergence
from brbwarm.metrics.coverage import coverage_trajectory
from brbwarm.prior.arms import COLD, initial_population
from brbwarm.problem.boxed import BoxedProblem
from brbwarm.problem.registry import problem as build_problem

# The indicators a head start and a catch-up are read for, and whether lower is better.
INDICATORS = {"igd": True, "igd_plus": True, "hv": False, "epsilon": True}


def _first(trajectory: Sequence[float], test: Callable[[float], bool]) -> int | None:
    """Return the one-based generation at which *test* first holds, or ``None``."""
    hits = [g for g, value in enumerate(trajectory, start=1) if test(value)]
    return hits[0] if hits else None


def cell_path(directory: Path, algorithm: str, population: int, problem: str) -> Path:
    """Return where one cell's results are written."""
    return Path(directory) / f"{algorithm}_p{population}" / f"{problem}.json"


def run_cell(
    problem: BoxedProblem,
    config: SweepConfig,
    algorithm: str,
    population: int,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run every arm and seed of one problem at one optimizer and population size.

    Args:
        problem: The problem, with its stored front available.
        config: The sweep's settings.
        algorithm: The optimizer's name.
        population: The population size asked for; resolved to the lattice.
        log: Where to send a line per seed, or ``None`` for silence.

    Returns:
        A record with one entry per arm holding lists over seeds, the
        realised population size, and the provenance of the run.
    """
    realised = nearest_lattice_size(population, problem.n_objectives)
    desdeo_problem = as_desdeo_problem(problem)
    front = problem.front()
    bounds = problem.bounds()
    arms = list(config.arms)
    record: dict[str, Any] = {
        arm: {
            "igd": [],
            "igd_plus": [],
            "hv": [],
            "epsilon": [],
            "feasible": [],
            "cover": [],
            "covered": [],
            "rules": [],
            "walk_failed": [],
            **{f"head_{key}": [] for key in INDICATORS},
            **{f"catch_{key}": [] for key in INDICATORS},
        }
        for arm in arms
    }
    record["population"] = realised
    started = time.time()
    for seed in config.seeds:
        population_seed = config.base_seed + config.population_seed_offset + seed
        run_seed = config.base_seed + config.run_seed_offset + seed
        starts, runs = {}, {}
        for arm in arms:
            start, built = initial_population(
                arm, problem, realised, population_seed, **config.engineer.model_dump()
            )
            starts[arm] = start
            record[arm]["rules"].append(int(built.get("rules", 0)))
            record[arm]["walk_failed"].append(bool(built.get("walk_failed", False)))
        for arm, start in starts.items():
            run, _ = run_emo(
                problem=desdeo_problem,
                initial_population=start,
                emo_config=EMOConfig(population_size=realised),
                # The evaluation budget stops the run; the generation cap is a
                # guard far beyond it.
                budget=10 * (config.evaluations // realised + 1),
                seed=run_seed,
                algorithm=algorithm,
                evaluations=config.evaluations,
            )
            runs[arm] = run
            summary = summarise_convergence(
                run, front, reference_point=config.hypervolume_reference, bounds=bounds
            )
            record[arm]["igd"].append(summary["igd_trajectory"])
            record[arm]["igd_plus"].append(summary["igd_plus_trajectory"])
            record[arm]["hv"].append(summary["hv_trajectory"])
            record[arm]["epsilon"].append(summary["epsilon_trajectory"])
            record[arm]["feasible"].append(summary["feasible_share_trajectory"])
        for arm in arms:
            if arm == COLD or COLD not in runs:
                record[arm]["cover"].append([])
                record[arm]["covered"].append([])
                for key in INDICATORS:
                    record[arm][f"head_{key}"].append(None)
                    record[arm][f"catch_{key}"].append(None)
                continue
            record[arm]["cover"].append(coverage_trajectory(runs[arm], runs[COLD])[1].tolist())
            record[arm]["covered"].append(coverage_trajectory(runs[COLD], runs[arm])[1].tolist())
            for key, lower in INDICATORS.items():
                warm = [float(v) for v in record[arm][key][-1]]
                cold = [float(v) for v in record[COLD][key][-1]]
                first = warm[0]
                head = None
                if np.isfinite(first):
                    reached = (
                        (lambda v, target=first: v <= target)
                        if lower
                        else (lambda v, target=first: v >= target)
                    )
                    head = _first(cold, reached)
                shared = range(min(len(warm), len(cold)))
                caught = [(cold[g] <= warm[g]) if lower else (cold[g] >= warm[g]) for g in shared]
                record[arm][f"head_{key}"].append(head)
                record[arm][f"catch_{key}"].append(_first(caught, bool))
        if log is not None:
            log(f"  {problem.name} seed {seed} done ({time.time() - started:.0f}s)")
    record["_provenance"] = {
        "config": config.model_dump(),
        "problem": problem.name,
        "algorithm": algorithm,
        "population_asked": population,
        **library_provenance(),
    }
    return record


def run_sweep(
    config: SweepConfig,
    directory: Path,
    *,
    algorithms: Sequence[str] | None = None,
    populations: Sequence[int] | None = None,
    problems: Sequence[str] | None = None,
    front_directory: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> list[Path]:
    """Run the cells of a sweep and write one file per cell.

    Args:
        config: The sweep's settings.
        directory: The results directory.
        algorithms: Only these optimizers, or ``None`` for every one configured.
        populations: Only these population sizes, or ``None`` for every one.
        problems: Only these problems, or ``None`` for every one.
        front_directory: Where the stored fronts are, or ``None`` for the default.
        log: Where to send progress lines, or ``None`` for silence.

    Returns:
        The paths written.

    Raises:
        ValueError: If a requested problem, optimizer or population is not in
            the configuration.
    """

    def chosen(asked: Sequence[Any] | None, configured: list[Any], what: str) -> list[Any]:
        if asked is None:
            return list(configured)
        unknown = [item for item in asked if item not in configured]
        if unknown:
            raise ValueError(f"{what} {unknown} are not in the sweep's configuration.")
        return list(asked)

    written = []
    for algorithm in chosen(algorithms, config.algorithms, "Algorithms"):
        for population in chosen(populations, config.populations, "Populations"):
            for name in chosen(problems, config.problems, "Problems"):
                if log is not None:
                    log(f"### {algorithm} population {population} {name}")
                record = run_cell(
                    build_problem(name, front_directory), config, algorithm, population, log
                )
                path = cell_path(directory, algorithm, population, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record), encoding="utf-8")
                written.append(path)
    return written
