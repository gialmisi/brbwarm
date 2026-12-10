"""The command line: build a front, run a sweep, report it.

Three stages, each reading and writing files, so that a sweep can be rerun
in part and its report regenerated from the stored results:

* ``reference-front`` approximates and stores a problem's front, once.
* ``sweep`` runs every arm and seed of the cells a configuration names, one
  problem at one optimizer and population size each, and writes one result
  file per cell; a workflow runs the cells as separate jobs.
* ``report`` turns the result files into a table of wins and losses and one
  figure per optimizer and population.
* ``explain`` reruns one cell for the interview arm and reads its final
  population back to the engineer through their own rule base.
* ``transcript`` writes out one repetition's interview and the rules it
  became, as a table the paper includes.
* ``table`` and ``figure`` draw the paper's wins table and one trajectory
  figure from a sweep's results.
* ``supplement`` assembles the supplementary material as Markdown from the
  results, the report's figures and the configured exhibits.
* ``supplement-latex`` writes the tables and figures of the standalone
  supplement document as LaTeX fragments into one directory.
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


def table(args: argparse.Namespace) -> int:
    """Write the wins table as LaTeX.

    Args:
        args: The results directory, the file to write, the arms, the
            reference arm, the caption and the label.

    Returns:
        A process exit status.
    """
    from brbwarm.harness.exhibits import wins_table_latex
    from brbwarm.harness.report import load_results

    results = load_results(Path(args.results))
    if not results:
        raise ValueError(f"No result files found in {args.results}.")
    text = wins_table_latex(
        results,
        args.arms.split(","),
        against=args.against,
        caption=args.caption,
        label=args.label,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(out)
    return 0


def figure(args: argparse.Namespace) -> int:
    """Draw one indicator at one optimizer and population, one panel per problem.

    Args:
        args: The results directory, the file to write, the configuration
            and indicator, the arms and the reference arm.

    Returns:
        A process exit status.
    """
    from brbwarm.harness.exhibits import trajectory_figure
    from brbwarm.harness.report import load_results

    results = load_results(Path(args.results))
    algorithms = args.algorithm.split(",")
    for algorithm in algorithms:
        if (algorithm, args.population) not in results:
            raise ValueError(
                f"No results for {algorithm} at population {args.population} in {args.results}."
            )
    print(
        trajectory_figure(
            results,
            algorithms,
            args.population,
            args.indicator,
            args.arms.split(","),
            Path(args.out),
            against=args.against,
            columns=args.columns,
        )
    )
    return 0


def supplement(args: argparse.Namespace) -> int:
    """Assemble the supplementary material as Markdown.

    Args:
        args: The configuration, the exhibits file, the results directory,
            the file to write, and optionally the report directory, the
            environment file and the fronts directory.

    Returns:
        A process exit status.
    """
    import yaml

    from brbwarm.harness.supplement import build_supplement

    config = SweepConfig.from_yaml(args.config)
    exhibits = yaml.safe_load(Path(args.exhibits).read_text(encoding="utf-8")) or {}
    out = Path(args.out)
    text = build_supplement(
        config,
        exhibits,
        Path(args.results),
        out,
        report_dir=args.report,
        checks_dir=args.checks,
        env_path=args.env,
        front_directory=args.fronts,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(out)
    return 0


def supplement_latex(args: argparse.Namespace) -> int:
    """Write the supplement document's tables and figures as LaTeX fragments.

    Args:
        args: The configuration, the exhibits file, the results directory,
            the directory to write, and optionally the report directory, the
            checks directory and the fronts directory.

    Returns:
        A process exit status.
    """
    import yaml

    from brbwarm.harness.supplement_latex import build_supplement_latex

    config = SweepConfig.from_yaml(args.config)
    exhibits = yaml.safe_load(Path(args.exhibits).read_text(encoding="utf-8")) or {}
    for path in build_supplement_latex(
        config,
        exhibits,
        Path(args.results),
        Path(args.out),
        report_dir=args.report,
        checks_dir=args.checks,
        front_directory=args.fronts,
    ):
        print(path)
    return 0


def explain(args: argparse.Namespace) -> int:
    """Rerun one cell and write the engineer's reading of its final population.

    Args:
        args: The configuration, the problem, the seed, and how to name and
            scale the variables for display.

    Returns:
        A process exit status.
    """
    from brbwarm.explain import explain as read_back
    from brbwarm.explain import render

    config = SweepConfig.from_yaml(args.config)
    target = problem(args.problem)
    settings = {
        "algorithm": args.algorithm,
        "population": args.population,
        "evaluations": config.evaluations,
        "engineer": config.engineer,
        "population_seed_offset": config.population_seed_offset,
        "run_seed_offset": config.run_seed_offset,
        "base_seed": config.base_seed,
    }
    honest = read_back(target, args.seed, **settings)
    bluffer = read_back(target, args.seed, bluffing=True, **settings)
    text = render(
        honest,
        bluffer,
        target,
        variables=args.variables.split(",") if args.variables else None,
        outputs=args.outputs.split(",") if args.outputs else None,
        variable_scale=args.variable_scale,
        variable_unit=args.variable_unit,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(out)
    return 0


def transcript(args: argparse.Namespace) -> int:
    """Write one repetition's interview and rules as a table.

    Args:
        args: The configuration, the problem, the seed, the format, and how to
            name and scale the variables and objectives for display.

    Returns:
        A process exit status.
    """
    from brbwarm.transcript import interview, render
    from brbwarm.transcript import transcript as write_out

    config = SweepConfig.from_yaml(args.config)
    target = problem(args.problem)
    who, rule_base = interview(
        target,
        args.seed,
        engineer=config.engineer,
        bluffing=args.bluffing,
        population_seed_offset=config.population_seed_offset,
        base_seed=config.base_seed,
    )
    record = write_out(
        who,
        rule_base,
        target,
        variables=args.variables.split(",") if args.variables else None,
        outputs=args.outputs.split(",") if args.outputs else None,
        variable_scale=args.variable_scale,
        variable_unit=args.variable_unit,
        output_scale=[float(v) for v in args.output_scale.split(",")]
        if args.output_scale
        else None,
        output_unit=args.output_unit.split(",") if args.output_unit else None,
    )
    whose = "the same interview answered at random" if args.bluffing else "the interview"
    text = render(
        record,
        fmt=args.format,
        title=args.title
        or f"Seed {args.seed} of {args.problem}: {whose}, and the rules it became.",
        label=f"tab:transcript-{args.problem}-{args.seed}" + ("-bluffing" if args.bluffing else ""),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(out)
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

    table_parser = subparsers.add_parser("table", help="Write the wins table as LaTeX.")
    table_parser.add_argument("--results", required=True, type=Path)
    table_parser.add_argument("--out", required=True, type=Path, help="LaTeX file to write.")
    table_parser.add_argument(
        "--arms", default="cold,interview,bluffing", help="Comma-separated arms, reference first."
    )
    table_parser.add_argument("--against", default="cold", help="The reference arm.")
    table_parser.add_argument(
        "--caption", default="Significant wins and losses over the problems.", help="Caption."
    )
    table_parser.add_argument("--label", default="tab:wins", help="LaTeX label.")
    table_parser.set_defaults(handler=table)

    figure_parser = subparsers.add_parser(
        "figure", help="Draw one indicator at one optimizer and population, per problem."
    )
    figure_parser.add_argument("--results", required=True, type=Path)
    figure_parser.add_argument("--out", required=True, type=Path, help="Figure file to write.")
    figure_parser.add_argument(
        "--algorithm",
        required=True,
        help="The optimizer, or several comma-separated to share the panels with medians only.",
    )
    figure_parser.add_argument("--population", required=True, type=int, help="Population asked.")
    figure_parser.add_argument(
        "--indicator", default="hv", choices=("igd_plus", "igd", "hv", "epsilon")
    )
    figure_parser.add_argument(
        "--arms", default="cold,interview,bluffing", help="Comma-separated arms, in legend order."
    )
    figure_parser.add_argument("--against", default="cold", help="The reference arm.")
    figure_parser.add_argument("--columns", type=int, default=4, help="Panels per row.")
    figure_parser.set_defaults(handler=figure)

    supplement_parser = subparsers.add_parser(
        "supplement", help="Assemble the supplementary material as Markdown."
    )
    supplement_parser.add_argument(
        "--config", required=True, type=Path, help="The sweep's settings."
    )
    supplement_parser.add_argument(
        "--exhibits", required=True, type=Path, help="The exhibits configuration."
    )
    supplement_parser.add_argument("--results", required=True, type=Path)
    supplement_parser.add_argument("--out", required=True, type=Path, help="Markdown to write.")
    supplement_parser.add_argument(
        "--report", type=Path, default=None, help="Where the report's figures are."
    )
    supplement_parser.add_argument(
        "--checks", type=Path, default=None, help="Where the checks sweep's results are."
    )
    supplement_parser.add_argument(
        "--env", type=Path, default=None, help="The pinned environment file."
    )
    supplement_parser.add_argument(
        "--fronts", type=Path, default=None, help="Where the stored fronts are."
    )
    supplement_parser.set_defaults(handler=supplement)

    latex_parser = subparsers.add_parser(
        "supplement-latex",
        help="Write the supplement document's tables and figures as LaTeX fragments.",
    )
    latex_parser.add_argument("--config", required=True, type=Path, help="The sweep's settings.")
    latex_parser.add_argument(
        "--exhibits", required=True, type=Path, help="The exhibits configuration."
    )
    latex_parser.add_argument("--results", required=True, type=Path)
    latex_parser.add_argument("--out", required=True, type=Path, help="Directory to write.")
    latex_parser.add_argument(
        "--report", type=Path, default=None, help="Where the report's figures are."
    )
    latex_parser.add_argument(
        "--checks", type=Path, default=None, help="Where the checks sweep's results are."
    )
    latex_parser.add_argument(
        "--fronts", type=Path, default=None, help="Where the stored fronts are."
    )
    latex_parser.set_defaults(handler=supplement_latex)

    explain_parser = subparsers.add_parser(
        "explain", help="Read one cell's final population back to the engineer."
    )
    explain_parser.add_argument("--config", required=True, type=Path, help="The sweep's settings.")
    explain_parser.add_argument("--problem", required=True, choices=available_problems())
    explain_parser.add_argument("--seed", required=True, type=int, help="The repetition seed.")
    explain_parser.add_argument("--out", required=True, type=Path, help="Markdown file to write.")
    explain_parser.add_argument("--algorithm", default="nsga3")
    explain_parser.add_argument("--population", type=int, default=105)
    explain_parser.add_argument(
        "--variables", default=None, help="Comma-separated names for the variables, in order."
    )
    explain_parser.add_argument(
        "--outputs", default=None, help="Comma-separated names for the objectives, in order."
    )
    explain_parser.add_argument(
        "--variable-scale", type=float, default=1.0, help="Factor applied to variables for display."
    )
    explain_parser.add_argument(
        "--variable-unit", default="", help="Unit label after scaled variables."
    )
    explain_parser.set_defaults(handler=explain)

    transcript_parser = subparsers.add_parser(
        "transcript", help="Write one repetition's interview and rules as a table."
    )
    transcript_parser.add_argument(
        "--config", required=True, type=Path, help="The sweep's settings."
    )
    transcript_parser.add_argument("--problem", required=True, choices=available_problems())
    transcript_parser.add_argument("--seed", required=True, type=int, help="The repetition seed.")
    transcript_parser.add_argument("--out", required=True, type=Path, help="File to write.")
    transcript_parser.add_argument("--format", default="latex", choices=("latex", "markdown"))
    transcript_parser.add_argument(
        "--bluffing", action="store_true", help="The bluffer's answers instead of the engineer's."
    )
    transcript_parser.add_argument(
        "--variables", default=None, help="Comma-separated names for the variables, in order."
    )
    transcript_parser.add_argument(
        "--outputs", default=None, help="Comma-separated names for the objectives, in order."
    )
    transcript_parser.add_argument(
        "--variable-scale", type=float, default=1.0, help="Factor applied to variables for display."
    )
    transcript_parser.add_argument(
        "--variable-unit", default="", help="Unit label after scaled variables."
    )
    transcript_parser.add_argument(
        "--output-scale", default=None, help="Comma-separated factor per objective for display."
    )
    transcript_parser.add_argument(
        "--output-unit", default=None, help="Comma-separated unit label per objective."
    )
    transcript_parser.add_argument("--title", default=None, help="Caption or heading.")
    transcript_parser.set_defaults(handler=transcript)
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
