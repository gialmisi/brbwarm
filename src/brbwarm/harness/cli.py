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
from pathlib import Path
from typing import Any

import polars as pl

from brbwarm import __version__
from brbwarm.config import ExperimentConfig, FactorCell
from brbwarm.harness import placeholders
from brbwarm.harness.artifacts import (
    load_initial_population,
    load_run_record,
    save_initial_population,
    save_metrics,
    save_run_record,
)
from brbwarm.harness.seeds import rng


def _add_cell_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the coordinates shared by every stage to *parser*."""
    parser.add_argument("--config", required=True, type=Path, help="Path to the configuration.")
    parser.add_argument("--arm", required=True, help="Experimental arm.")
    parser.add_argument("--cell", required=True, help="Factor cell identifier.")
    parser.add_argument("--seed", required=True, type=int, help="Repetition seed.")
    parser.add_argument("--out", required=True, type=Path, help="Artifact to write.")


def _coordinates(args: argparse.Namespace) -> tuple[ExperimentConfig, FactorCell, dict[str, Any]]:
    """Load the configuration and cell named by *args*, plus their provenance."""
    config = ExperimentConfig.from_yaml(args.config)
    cell = FactorCell.from_cell_id(args.cell)
    provenance = {
        "arm": args.arm,
        "cell": cell.cell_id,
        "seed": args.seed,
        "engine": config.emo.engine,
        "brbwarm_version": __version__,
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

    if config.emo.engine == "placeholder":
        population = placeholders.random_initial_population(
            config.emo.population_size, cell.n, generator
        )
        provenance["source"] = "placeholder:uniform"
    else:
        raise NotImplementedError(f"Engine {config.emo.engine!r} is not wired up yet.")

    save_initial_population(args.out, population, provenance)
    return 0


def run(args: argparse.Namespace) -> int:
    """Run a cell's search from its persisted initial population.

    Args:
        args: Parsed cell coordinates, the initial population, and output path.

    Returns:
        A process exit status.
    """
    config, cell, provenance = _coordinates(args)
    population, population_provenance = load_initial_population(args.initial_population)
    generator = rng(config.base_seed, args.arm, cell.cell_id, args.seed, "run")

    if config.emo.engine == "placeholder":
        record = placeholders.random_search(population, cell.budget, generator)
        provenance["algorithm"] = "placeholder:elitist-random-search"
    else:
        raise NotImplementedError(f"Engine {config.emo.engine!r} is not wired up yet.")

    if population_provenance.get("arm") != args.arm:
        raise ValueError(
            f"Initial population was built for arm {population_provenance.get('arm')!r}, "
            f"not {args.arm!r}."
        )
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

    if config.emo.engine == "placeholder":
        computed = placeholders.summarise(record)
    else:
        raise NotImplementedError(f"Engine {config.emo.engine!r} is not wired up yet.")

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


def dashboard(args: argparse.Namespace) -> int:
    """Serve the interactive view over a results tree.

    Args:
        args: The results tree to read and where to bind.

    Returns:
        A process exit status.
    """
    from brbwarm.dashboard.app import serve

    serve(args.results, host=args.host, port=args.port)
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
    population_parser.set_defaults(handler=initial_population)

    run_parser = subparsers.add_parser("run", help="Run a cell's search and persist its record.")
    _add_cell_arguments(run_parser)
    run_parser.add_argument(
        "--initial-population", required=True, type=Path, help="The population to start from."
    )
    run_parser.set_defaults(handler=run)

    metrics_parser = subparsers.add_parser("metrics", help="Reduce a run record to metrics.")
    _add_cell_arguments(metrics_parser)
    metrics_parser.add_argument(
        "--run-record", required=True, type=Path, help="The run record to reduce."
    )
    metrics_parser.set_defaults(handler=metrics)

    summarise_parser = subparsers.add_parser(
        "summarise", help="Collect every cell's metrics into one table."
    )
    summarise_parser.add_argument("--out", required=True, type=Path, help="Table to write.")
    summarise_parser.add_argument("--metrics", required=True, nargs="+", type=Path)
    summarise_parser.set_defaults(handler=summarise)

    dashboard_parser = subparsers.add_parser(
        "dashboard", help="Serve an interactive view over a results tree."
    )
    dashboard_parser.add_argument("--results", default=Path("results"), type=Path)
    dashboard_parser.add_argument("--host", default="127.0.0.1")
    dashboard_parser.add_argument("--port", default=8050, type=int)
    dashboard_parser.set_defaults(handler=dashboard)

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
