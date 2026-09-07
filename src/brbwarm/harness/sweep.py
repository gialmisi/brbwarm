"""Running a sweep: every arm on every problem, optimizer, population and seed.

One cell is one problem, one optimizer, one population size and one seed.
Every arm of a cell starts the same optimizer from its own initial population
and runs to the same evaluation budget. What is kept per arm and seed is the
trajectory of each indicator over generations, the share of the population
that is feasible per generation, the set coverage against the cold arm in
both directions per generation, and two scalars read off the trajectories:
the head start, the generation at which the cold arm first reaches the arm's
generation-one value, and the catch-up, the first generation at which the
cold arm is no worse than the arm.

Results are written as one JSON file per optimizer and population size, with
one entry per problem.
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
INDICATORS = {"igd": True, "hv": False, "epsilon": True}


def _first(trajectory: Sequence[float], test: Callable[[float], bool]) -> int | None:
    """Return the one-based generation at which *test* first holds, or ``None``."""
    hits = [g for g, value in enumerate(trajectory, start=1) if test(value)]
    return hits[0] if hits else None


def result_path(directory: Path, algorithm: str, population: int) -> Path:
    """Return where the results of one optimizer at one population size are written."""
    return Path(directory) / f"{algorithm}_p{population}.json"


def run_problem(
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
        A record with one entry per arm holding lists over seeds, plus the
        realised population size.
    """
    realised = nearest_lattice_size(population, problem.n_objectives)
    desdeo_problem = as_desdeo_problem(problem)
    front = problem.front()
    bounds = problem.bounds()
    arms = list(config.arms)
    record: dict[str, Any] = {
        arm: {
            "igd": [],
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
    return record


def run_sweep(
    config: SweepConfig,
    directory: Path,
    *,
    problems: list[str] | None = None,
    front_directory: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> list[Path]:
    """Run a whole sweep and write one result file per optimizer and population.

    Args:
        config: The sweep's settings.
        directory: Where the result files go.
        problems: Only these problems, or ``None`` for every one in the config.
        front_directory: Where the stored fronts are, or ``None`` for the default.
        log: Where to send progress lines, or ``None`` for silence.

    Returns:
        The paths written.
    """
    names = list(problems) if problems is not None else list(config.problems)
    unknown = [name for name in names if name not in config.problems]
    if unknown:
        raise ValueError(f"Problems {unknown} are not in the sweep's configuration.")
    written = []
    for algorithm in config.algorithms:
        for population in config.populations:
            path = result_path(directory, algorithm, population)
            results: dict[str, Any] = {}
            if path.exists():
                results = json.loads(path.read_text(encoding="utf-8"))
            if log is not None:
                log(f"### {algorithm} population {population}")
            for name in names:
                results[name] = run_problem(
                    build_problem(name, front_directory), config, algorithm, population, log
                )
            results["_provenance"] = {
                "config": config.model_dump(),
                "algorithm": algorithm,
                "population_asked": population,
                **library_provenance(),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results), encoding="utf-8")
            written.append(path)
    return written
