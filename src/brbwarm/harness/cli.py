"""The command line: build a front, run a sweep, report it.

Three stages, each reading and writing files, so that a sweep can be rerun
in part and its report regenerated from the stored results:

* ``reference-front`` approximates and stores a problem's front, once.
* ``sweep`` runs every arm and seed of the cells a configuration names, one
  problem at one optimizer and population size each, and writes one result
  file per cell; a workflow runs the cells as separate jobs.
* ``report`` turns the result files into a table of wins and losses and one
  figure per optimizer and population.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from brbwarm import __version__
from brbwarm.config import SweepConfig
from brbwarm.problem.reference import (
    DEFAULT_ALGORITHMS,
    DEFAULT_DIRECTORY,
    DEFAULT_GENERATIONS,
    DEFAULT_POPULATION,
    DEFAULT_SEEDS,
)
from brbwarm.problem.registry import available_problems, problem


def reference_front(args: argparse.Namespace) -> int:
    """Approximate a problem's front and keep it.

    Done once per problem, not per run: an approximated front is the reference
    every later measurement is taken against, and regenerating it with
    different settings makes results from either side incomparable.

    Args:
        args: Which problem to approximate, at what size, and how hard to look.

    Returns:
        A process exit status.

    Raises:
        ValueError: If a front already exists and ``--overwrite`` was not given.
    """
    from brbwarm.problem.reference import (
        front_path,
        generate_reference_front,
        save_reference_front,
    )

    target = problem(args.problem)
    path = front_path(args.problem, target.instance_key, args.directory)
    if path.exists() and not args.overwrite:
        raise ValueError(
            f"A reference front already exists at {path}. Measurements taken "
            f"against it would not be comparable with ones taken against a new "
            f"one; pass --overwrite only if that is understood."
        )
    front = generate_reference_front(
        target,
        algorithms=tuple(args.algorithms),
        population_size=args.population_size,
        generations=args.generations,
        seeds=tuple(args.seeds),
    )
    save_reference_front(path, front)
    print(f"{path} ({len(front)} points)")
    return 0


def sweep(args: argparse.Namespace) -> int:
    """Run a sweep from a configuration and write its result files.

    Args:
        args: The configuration, the output directory, and an optional
            subset of problems.

    Returns:
        A process exit status.
    """
    from brbwarm.harness.sweep import run_sweep

    config = SweepConfig.from_yaml(args.config)
    unknown = [name for name in config.problems if name not in available_problems()]
    if unknown:
        raise ValueError(f"Unknown problems {unknown}; expected some of {available_problems()}.")
    written = run_sweep(
        config,
        Path(args.out),
        algorithms=[args.algorithm] if args.algorithm else None,
        populations=[args.population] if args.population else None,
        problems=args.problems.split(",") if args.problems else None,
        front_directory=args.fronts,
        log=print,
    )
    for path in written:
        print(path)
    return 0


def report(args: argparse.Namespace) -> int:
    """Turn a sweep's result files into a table and figures.

    Args:
        args: The results directory, the output directory, and the arms.

    Returns:
        A process exit status.
    """
    from brbwarm.harness.report import load_results, plot_trajectories, write_tables

    results = load_results(Path(args.results))
    if not results:
        raise ValueError(f"No result files found in {args.results}.")
    arms = args.arms.split(",")
    pairs = [(arm, args.against) for arm in arms if arm != args.against]
    if len(arms) > 2:
        pairs.append((arms[1], arms[2]))
    out = Path(args.out)
    print(write_tables(results, pairs, out / "tables.md"))
    for path in plot_trajectories(results, out, arms):
        print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level argument parser.

    Returns:
        A parser with one subcommand per stage.
    """
    parser = argparse.ArgumentParser(prog="brbwarm", description=__doc__)
    parser.add_argument("--version", action="version", version=f"brbwarm {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    front_parser = subparsers.add_parser(
        "reference-front", help="Approximate and store a problem's front."
    )
    front_parser.add_argument("--problem", required=True, choices=available_problems())
    front_parser.add_argument("--algorithms", nargs="+", default=list(DEFAULT_ALGORITHMS))
    front_parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    front_parser.add_argument("--population-size", type=int, default=DEFAULT_POPULATION)
    front_parser.add_argument("--generations", type=int, default=DEFAULT_GENERATIONS)
    front_parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    front_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing front, making earlier measurements incomparable.",
    )
    front_parser.set_defaults(handler=reference_front)

    sweep_parser = subparsers.add_parser("sweep", help="Run a sweep from a configuration.")
    sweep_parser.add_argument("--config", required=True, type=Path, help="The sweep's settings.")
    sweep_parser.add_argument("--out", required=True, type=Path, help="Where results go.")
    sweep_parser.add_argument(
        "--problems", default=None, help="Comma-separated subset of the configured problems."
    )
    sweep_parser.add_argument("--algorithm", default=None, help="One of the configured optimizers.")
    sweep_parser.add_argument(
        "--population", type=int, default=None, help="One of the configured population sizes."
    )
    sweep_parser.add_argument(
        "--fronts", type=Path, default=None, help="Where the stored fronts are."
    )
    sweep_parser.set_defaults(handler=sweep)

    report_parser = subparsers.add_parser("report", help="Tabulate and plot a sweep's results.")
    report_parser.add_argument("--results", required=True, type=Path)
    report_parser.add_argument("--out", required=True, type=Path)
    report_parser.add_argument(
        "--arms", default="cold,interview,bluffing", help="Comma-separated arms, in legend order."
    )
    report_parser.add_argument(
        "--against", default="cold", help="The arm every other is compared to."
    )
    report_parser.set_defaults(handler=report)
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
