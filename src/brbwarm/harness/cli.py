"""CLI entry points, one per stage of the file-based DAG.

No experiment logic lives here or in the workflow rules. Each subcommand parses
wildcards and paths, calls into the library, and writes exactly one artifact.
This keeps the computational core runnable without an orchestrator, and keeps
the orchestrator changeable.

Every subcommand takes the same cell coordinates -- ``--arm``, ``--cell``,
``--seed`` -- so a single cell can be reproduced from the shell without
replaying the ones around it.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from brbwarm import __version__
from brbwarm.config import ExperimentConfig, FactorCell
from brbwarm.harness import placeholders
from brbwarm.harness.artifacts import (
    load_initial_population,
    load_metrics,
    load_run_record,
    save_initial_population,
    save_metrics,
    save_run_record,
)
from brbwarm.harness.environment import library_provenance
from brbwarm.harness.seeds import rng
from brbwarm.metrics.convergence import summarise_convergence
from brbwarm.prior.arms import ARMS
from brbwarm.prior.arms import initial_population as build_initial_population
from brbwarm.problem.reference import (
    DEFAULT_ALGORITHMS as REFERENCE_ALGORITHMS,
)
from brbwarm.problem.reference import (
    DEFAULT_DIRECTORY as REFERENCE_DIRECTORY,
)
from brbwarm.problem.reference import (
    DEFAULT_GENERATIONS as REFERENCE_GENERATIONS,
)
from brbwarm.problem.reference import (
    DEFAULT_POPULATION as REFERENCE_POPULATION,
)
from brbwarm.problem.reference import (
    DEFAULT_SEEDS as REFERENCE_SEEDS,
)
from brbwarm.problem.registry import available_problems, family_for


@dataclass(frozen=True)
class _Dimensions:
    """The little a problem constructor needs when there is no factor cell."""

    n: int
    k: int
    lam: float = 0.0
    epsilon: float = 0.0

    @classmethod
    def of(cls, n: int, k: int | None) -> "_Dimensions":
        """Return dimensions where the key variables default to every variable."""
        return cls(n=n, k=n if k is None else k)


def _add_cell_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the coordinates shared by every stage to *parser*."""
    parser.add_argument("--config", required=True, type=Path, help="Path to the configuration.")
    parser.add_argument("--problem", required=True, help="Problem to solve.")
    parser.add_argument("--algorithm", required=True, help="Optimizer to run.")
    parser.add_argument("--arm", required=True, help="Experimental arm.")
    parser.add_argument("--cell", required=True, help="Factor cell identifier.")
    parser.add_argument("--seed", required=True, type=int, help="Repetition seed.")
    parser.add_argument("--out", required=True, type=Path, help="Artifact to write.")


def _coordinates(args: argparse.Namespace) -> tuple[ExperimentConfig, FactorCell, dict[str, Any]]:
    """Load the configuration and cell named by *args*, plus their provenance."""
    config = ExperimentConfig.from_yaml(args.config)
    cell = FactorCell.from_cell_id(args.cell)
    # Checked here rather than where the problem is first built. The cold arm
    # never touches it, so a mistyped name would otherwise write a population
    # and only fail a stage later.
    if args.problem not in available_problems():
        raise ValueError(
            f"Unknown problem {args.problem!r}; expected one of {available_problems()}."
        )
    provenance = {
        "problem": args.problem,
        "algorithm": args.algorithm,
        "arm": args.arm,
        "cell": cell.cell_id,
        "seed": args.seed,
        "engine": config.emo.engine,
        # Which libraries produced this
        **library_provenance(),
    }
    return config, cell, provenance


def initial_population(args: argparse.Namespace) -> int:
    """Build a cell's initial population and persist it.

    The only stage that differs between arms: the arm decides whether the
    population comes from a cold sample or from a prior.

    Args:
        args: Parsed cell coordinates and output path.

    Returns:
        A process exit status.
    """
    config, cell, provenance = _coordinates(args)
    generator = rng(config.base_seed, args.arm, cell.cell_id, args.seed, "initial-population")

    def realised_size() -> int:
        """Return the population size the algorithm will settle on.

        Taken from the caller when supplied, since deriving it costs a DESDEO
        import of nearly three seconds and an orchestrator already knows it.
        Otherwise from the cell, which is where the population is decided. The
        configuration's own size is a fallback for callers with no cell, and
        using it here would run a cell at a size its identifier does not name.
        """
        if args.population_size is not None:
            return int(args.population_size)
        from brbwarm.glue.emo import effective_population_size

        # Three objectives is the default here: this path serves the original
        # sweep, whose problems all have three. The library harness for the
        # two-objective problems sizes its own populations.
        return effective_population_size(args.algorithm, cell.population)

    if args.arm not in ARMS:
        raise ValueError(f"Unknown arm {args.arm!r}; expected one of {ARMS}.")
    if config.emo.engine == "placeholder":
        population = placeholders.random_initial_population(cell.population, cell.n, generator)
        provenance["source"] = "placeholder:uniform"
    else:
        # Built at the size the algorithm will settle on rather than the size
        # requested, so the first generation is under the same selection
        # pressure as every later one.
        size = realised_size()
        population, built = build_initial_population(
            args.arm,
            family_for(args.problem, cell),
            size,
            int(generator.integers(2**32)),
            **config.engineer.model_dump(),
        )
        provenance.update(built)
        provenance["population_size"] = size
    save_initial_population(args.out, population, provenance)
    return 0


def run(args: argparse.Namespace) -> int:
    """Run a cell's search from its persisted initial population.

    Args:
        args: Parsed cell coordinates, the initial population, and output path.

    Returns:
        A process exit status.

    Raises:
        ValueError: If the initial population was built for a different arm.
    """
    config, cell, provenance = _coordinates(args)
    population, population_provenance = load_initial_population(args.initial_population)

    # Checked before anything runs, so a mismatch costs nothing and leaves no
    # half-written artifacts behind.
    if population_provenance.get("arm") != args.arm:
        raise ValueError(
            f"Initial population was built for arm {population_provenance.get('arm')!r}, "
            f"not {args.arm!r}."
        )

    generator = rng(config.base_seed, args.arm, cell.cell_id, args.seed, "run")
    if config.emo.engine == "placeholder":
        record = placeholders.random_search(population, cell.budget, generator)
        provenance["algorithm"] = "placeholder:elitist-random-search"
    else:
        from brbwarm.glue.emo import run_emo
        from brbwarm.glue.problem_adapter import as_desdeo_problem

        family = family_for(args.problem, cell)
        # The cell decides the population, not the configuration's fallback.
        # Passing the fallback here ran every cell at that size whatever its
        # path said, which makes the population axis of a sweep fictitious
        # while leaving the initial population the right size to hide it.
        emo_config = config.emo.model_copy(update={"population_size": cell.population})
        record, emo_provenance = run_emo(
            problem=as_desdeo_problem(family),
            initial_population=population,
            emo_config=emo_config,
            budget=cell.budget,
            seed=int(generator.integers(2**32)),
            algorithm=args.algorithm,
        )
        provenance.update(emo_provenance)

    # Two things are persisted beside the run. What actually ran, since the
    # realized population size and template are decided by the algorithm rather
    # than asked for; and what the initial population recorded about itself,
    # since how it was built and what the prior behind it demonstrably knew are
    # the properties every downstream comparison is drawn against. Leaving the
    # latter upstream would strand it one artifact short of the metrics that
    # need it.
    save_metrics(args.provenance, {**population_provenance, **provenance})
    save_run_record(args.out, record)
    return 0


def metrics(args: argparse.Namespace) -> int:
    """Reduce a cell's run record to metrics and persist them.

    Args:
        args: Parsed cell coordinates, the run record, and output path.

    Returns:
        A process exit status.
    """
    config, cell, provenance = _coordinates(args)
    record = load_run_record(args.run_record)
    provenance.update(load_metrics(args.provenance))

    if config.emo.engine == "placeholder":
        computed = placeholders.summarise(record)
    else:
        family = family_for(args.problem, cell)
        front = family.analytic_front(config.reference_front_points)
        computed = summarise_convergence(
            record,
            front,
            reference_point=config.hypervolume_reference,
            bounds=family.bounds(config.reference_front_points),
        )

    save_metrics(args.out, {**provenance, **cell.model_dump(by_alias=True), **computed})
    return 0


def summarise(args: argparse.Namespace) -> int:
    """Collect every cell's metrics into one table.

    Args:
        args: The metrics files to collect and the output path.

    Returns:
        A process exit status.
    """
    rows = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.metrics]
    frame = pl.DataFrame(rows, infer_schema_length=None).sort("arm", "cell", "seed")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(args.out)
    return 0


def reference_front(args: argparse.Namespace) -> int:
    """Approximate a problem's front and keep it.

    Done once per problem instance, not per run: an approximated front is the
    reference every later measurement is taken against, and regenerating it with
    different settings makes results from either side incomparable.

    Args:
        args: Which problem to approximate, at what size, and how hard to look.

    Returns:
        A process exit status.
    """
    from brbwarm.problem.reference import (
        front_path,
        generate_reference_front,
        save_reference_front,
    )

    family = family_for(args.problem, _Dimensions.of(args.n, args.k))
    path = front_path(args.problem, family.instance_key, args.directory)
    if path.exists() and not args.overwrite:
        raise ValueError(
            f"A reference front already exists at {path}. Measurements taken "
            f"against it would not be comparable with ones taken against a new "
            f"one; pass --overwrite only if that is understood."
        )

    front = generate_reference_front(
        family,
        args.problem,
        algorithms=tuple(args.algorithms),
        population_size=args.population_size,
        generations=args.generations,
        seeds=tuple(args.seeds),
    )
    save_reference_front(path, front)
    print(f"{path} ({len(front)} points)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level argument parser.

    Returns:
        A parser with one subcommand per stage of the DAG.
    """
    parser = argparse.ArgumentParser(prog="brbwarm", description=__doc__)
    parser.add_argument("--version", action="version", version=f"brbwarm {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    population_parser = subparsers.add_parser(
        "initial-population", help="Build and persist a cell's initial population."
    )
    _add_cell_arguments(population_parser)
    population_parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="The realised population size. Derived from the algorithm when omitted.",
    )
    population_parser.set_defaults(handler=initial_population)

    run_parser = subparsers.add_parser("run", help="Run a cell's search and persist its record.")
    _add_cell_arguments(run_parser)
    run_parser.add_argument(
        "--initial-population", required=True, type=Path, help="The population to start from."
    )
    run_parser.add_argument(
        "--provenance", required=True, type=Path, help="Where to record what actually ran."
    )
    run_parser.set_defaults(handler=run)

    metrics_parser = subparsers.add_parser("metrics", help="Reduce a run record to metrics.")
    _add_cell_arguments(metrics_parser)
    metrics_parser.add_argument(
        "--run-record", required=True, type=Path, help="The run record to reduce."
    )
    metrics_parser.add_argument(
        "--provenance", required=True, type=Path, help="What the run recorded about itself."
    )
    metrics_parser.set_defaults(handler=metrics)

    summarise_parser = subparsers.add_parser(
        "summarise", help="Collect every cell's metrics into one table."
    )
    summarise_parser.add_argument("--out", required=True, type=Path, help="Table to write.")
    summarise_parser.add_argument("--metrics", required=True, nargs="+", type=Path)
    summarise_parser.set_defaults(handler=summarise)

    front_parser = subparsers.add_parser(
        "reference-front", help="Approximate and store a problem's front."
    )
    front_parser.add_argument("--problem", required=True)
    front_parser.add_argument("--n", required=True, type=int, help="Decision variables.")
    front_parser.add_argument("--k", type=int, default=None, help="Key variables; defaults to n.")
    front_parser.add_argument("--algorithms", nargs="+", default=list(REFERENCE_ALGORITHMS))
    front_parser.add_argument("--seeds", nargs="+", type=int, default=list(REFERENCE_SEEDS))
    front_parser.add_argument("--population-size", type=int, default=REFERENCE_POPULATION)
    front_parser.add_argument("--generations", type=int, default=REFERENCE_GENERATIONS)
    front_parser.add_argument("--directory", type=Path, default=REFERENCE_DIRECTORY)
    front_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing front, making earlier measurements incomparable.",
    )
    front_parser.set_defaults(handler=reference_front)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns:
        A process exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    handler: Any = args.handler
    exit_status: int = handler(args)
    return exit_status
