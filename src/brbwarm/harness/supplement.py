"""The supplementary material: everything the paper leaves out, as one Markdown document.

The document is assembled from the stored results and from the same
functions the paper's exhibits use, so its numbers are the paper's numbers.
It holds the run's settings and pinned environment, the reference fronts,
the full wins and per-problem tables, the report's trajectory figures, the
bluffer's fallbacks, the interview transcripts and the readings of the front
for the configured exhibits, and the thresholds the simulated engineer
answers with. The workflow converts it to PDF when a converter is installed;
the Markdown is the artefact.
"""

import inspect
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from brbwarm.config import SweepConfig
from brbwarm.harness.exhibits import ALGORITHM_LABELS, PROBLEM_LABELS, comparison_pairs
from brbwarm.harness.report import (
    INDICATORS,
    compare,
    head_start_generations,
    load_results,
    tables_markdown,
)
from brbwarm.metrics.convergence import DEFAULT_REFERENCE_POINT, hypervolume_at, normalise
from brbwarm.prior.history import design_history
from brbwarm.prior.interview import (
    FREQUENCY,
    REPAIR_DISCOUNT,
    SURPRISE_FAILED,
    SURPRISE_OFTEN,
    WORD_THRESHOLDS,
    InterviewEngineer,
    InterviewRuleBase,
)
from brbwarm.prior.walk import walk_population
from brbwarm.problem import reference
from brbwarm.problem.registry import problem as build_problem


def _label(mapping: dict[str, str], key: str) -> str:
    return mapping.get(key, key.replace("_", " "))


def _default(function: Callable[..., object], name: str) -> object:
    """Return the default value of a keyword argument, as the code has it."""
    return inspect.signature(function).parameters[name].default


def _listed(value: object) -> str:
    """Return a stored list as comma-separated text, or a question mark."""
    return ", ".join(str(v) for v in value) if isinstance(value, list | tuple) else "?"


def _split(value: str | None) -> list[str] | None:
    return value.split(",") if value else None


def _environment(env_path: Path | None) -> list[str]:
    """Return the pinned dependencies of the workflow's environment file."""
    if env_path is None or not Path(env_path).is_file():
        return ["The environment file was not given."]
    spec = yaml.safe_load(Path(env_path).read_text(encoding="utf-8"))
    lines = []
    for entry in spec.get("dependencies", []):
        if isinstance(entry, dict):
            lines += [f"- `{pip}`" for pip in entry.get("pip", [])]
        else:
            lines.append(f"- `{entry}`")
    return lines


def _settings(config: SweepConfig) -> list[str]:
    """Return the sweep's configuration as a bullet list."""
    engineer = config.engineer
    return [
        f"- Problems: {', '.join(config.problems)}",
        f"- Optimizers: {', '.join(config.algorithms)}",
        f"- Population sizes asked for: {', '.join(str(p) for p in config.populations)}",
        f"- Evaluation budget per run: {config.evaluations}",
        f"- Seeds: {config.seeds[0]} to {config.seeds[-1]} ({len(config.seeds)})",
        f"- Arms: {', '.join(config.arms)}",
        f"- Engineer's history: {engineer.history} designs; surprises asked for: "
        f"{engineer.surprises}; ballpark form: {engineer.ballpark}",
        f"- Walk: local reading half-width {engineer.delta}, weightings {engineer.weights}, "
        f"hedge {engineer.hedge}",
        f"- Rule base: membership width {_default(InterviewRuleBase.__init__, 'spread')} of the "
        f"level spacing; a two-condition rule weighs "
        f"{_default(InterviewRuleBase.__init__, 'specificity')} times a one-condition rule; belief "
        f"fades outside the explored ranges with a width of a quarter of the membership width; a "
        f"design is expected to fail when its predicted failure position exceeds "
        f"{_default(InterviewRuleBase.stop, 'threshold')}",
        f"- Walk: {_default(walk_population, 'steps')} points per line, up to "
        f"{_default(walk_population, 'attempts')} starts per member",
        f"- Hypervolume reference point: {config.hypervolume_reference} per normalized objective",
        f"- Seed derivation: population seed = {config.base_seed} + "
        f"{config.population_seed_offset} + repetition; run seed = {config.base_seed} + "
        f"{config.run_seed_offset} + repetition",
    ]


def _thresholds() -> list[str]:
    """Return how the simulated engineer reads answers off its history."""
    lines = [
        "- History: uniform draws kept while feasible, ranked by one random weighting of the "
        "objectives with the better half retained (keep share "
        f"{_default(design_history, 'keep_share')}); a share of "
        f"{_default(design_history, 'failed_share')} of the history is raw attempts drawn "
        "whether or not they were feasible.",
        f"- An effect is claimed at a Spearman rank correlation of at least "
        f"{_default(InterviewEngineer.__init__, 'noticeable')} in absolute value.",
        f"- Frequency words: always from {WORD_THRESHOLDS['always']}, usually from "
        f"{WORD_THRESHOLDS['usually']}, sometimes below; masses "
        f"{FREQUENCY['always']}, {FREQUENCY['usually']}, {FREQUENCY['sometimes']}.",
        "- Explored ranges: the history's range to the nearest tenth, widened outward.",
        "- Bands: tertiles of each output over the history; ballpark: the rounded mean band.",
        f"- Repair: variables with a claimed effect on failure ordered by that correlation, "
        f"the belief discounted by {REPAIR_DISCOUNT} per rank, never below the mass of sometimes.",
        f"- Surprises: a combination of two variables at one level each needs "
        f"{_default(InterviewEngineer.__init__, 'support')} attempts, of which "
        f"{_default(InterviewEngineer.__init__, 'share'):.0%} in the same band; it is a "
        "surprise when that band differs from the single-effect expectation by a full band, or "
        f"when {SURPRISE_FAILED:.0%} of the attempts failed. The best-supported ones are kept up "
        f"to the budget. A surprise seen {SURPRISE_OFTEN} times or more carries the mass of "
        "always, otherwise usually.",
        "- Bluffer: the same claims in the same places; directions, frequency words, ballpark "
        "bands, surprise bands and the repair order drawn at random; counts and explored ranges "
        "kept.",
    ]
    return lines


def _fronts(config: SweepConfig, front_directory: Path | None) -> list[str]:
    """Return one table row per problem: dimensions, front size and settings, front hypervolume."""
    lines = [
        "| problem | variables | objectives | constraints | front points | generated with | "
        "front hypervolume |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in config.problems:
        target = build_problem(name, front_directory=front_directory)
        front = target.front()
        constraints = target._original.constraints
        stored = reference.load_reference_front(
            reference.front_path(
                name, target.instance_key, front_directory or reference.DEFAULT_DIRECTORY
            )
        )
        provenance = stored.provenance
        settings = (
            f"{_listed(provenance.get('algorithms'))}; "
            f"population {provenance.get('population_size', '?')}, "
            f"{provenance.get('generations', '?')} generations, "
            f"seeds {_listed(provenance.get('seeds'))}"
        )
        ideal, nadir = target.bounds()
        volume = hypervolume_at(normalise(front, ideal, nadir), DEFAULT_REFERENCE_POINT)
        lines.append(
            f"| {_label(PROBLEM_LABELS, name)} | {target.n} | {target.n_objectives} | "
            f"{len(constraints) if constraints else 0} | {len(front)} | {settings} | "
            f"{volume:.3f} |"
        )
    return lines


def _head_starts(results: dict[tuple[str, int], dict[str, Any]], arm: str) -> list[str]:
    """Return the median head start and caught-up share of *arm* over cold, per indicator."""
    keys = ("igd_plus", "igd", "hv", "epsilon")
    lines = [
        "| optimizer, population | "
        + " | ".join(f"head start ({k})" for k in keys)
        + " | "
        + " | ".join(f"caught up ({k})" for k in keys)
        + " |",
        "|---|" + "---|" * (2 * len(keys)),
    ]
    for (algorithm, population), problems in results.items():
        heads, caught = [], []
        for key in keys:
            per_problem = [
                np.median(head_start_generations(record[arm][f"head_{key}"]) or [np.nan])
                for record in problems.values()
                if arm in record
            ]
            heads.append(float(np.nanmedian(per_problem)) if per_problem else float("nan"))
            shares = [
                np.mean([c is not None for c in record[arm][f"catch_{key}"]])
                for record in problems.values()
                if arm in record
            ]
            caught.append(float(np.mean(shares)) if shares else float("nan"))
        lines.append(
            f"| {_label(ALGORITHM_LABELS, algorithm)}, {population} | "
            + " | ".join(f"{h:.1f}" for h in heads)
            + " | "
            + " | ".join(f"{c:.0%}" for c in caught)
            + " |"
        )
    return lines


def _fallbacks(results: dict[tuple[str, int], dict[str, Any]], arms: list[str]) -> list[str]:
    """Return, per warm arm, how many repetitions fell back to a cold draw, per problem."""
    warm = [arm for arm in arms if arm != "cold"]
    lines = ["| optimizer, population | " + " | ".join(warm) + " |", "|---|" + "---|" * len(warm)]
    for (algorithm, population), problems in results.items():
        cells = []
        for arm in warm:
            fallen = {
                _label(PROBLEM_LABELS, name): sum(1 for v in record[arm]["walk_failed"] if v)
                for name, record in problems.items()
                if arm in record and any(record[arm]["walk_failed"])
            }
            cells.append(
                "; ".join(f"{name} {count}" for name, count in fallen.items()) if fallen else "none"
            )
        lines.append(
            f"| {_label(ALGORITHM_LABELS, algorithm)}, {population} | " + " | ".join(cells) + " |"
        )
    return lines


def _final_spread(
    results: dict[tuple[str, int], dict[str, Any]], arms: list[str], indicator: str = "igd_plus"
) -> list[str]:
    """Return the quartiles of the final indicator per problem, arm and configuration."""
    lines = [
        "| optimizer, population | problem | " + " | ".join(arms) + " |",
        "|---|---|" + "---|" * len(arms),
    ]
    for (algorithm, population), problems in results.items():
        for name, record in problems.items():
            cells = []
            for arm in arms:
                final = np.array([v[-1] for v in record[arm][indicator]], dtype=float)
                q = np.nanpercentile(final, [25, 50, 75])
                cells.append(f"{q[1]:.3f} ({q[0]:.3f} to {q[2]:.3f})")
            lines.append(
                f"| {_label(ALGORITHM_LABELS, algorithm)}, {population} | "
                f"{_label(PROBLEM_LABELS, name)} | " + " | ".join(cells) + " |"
            )
    return lines


def _transcripts(config: SweepConfig, entries: list[dict[str, Any]]) -> list[str]:
    """Return the configured interview transcripts as Markdown."""
    from brbwarm.transcript import interview, render, transcript

    lines: list[str] = []
    for entry in entries:
        target = build_problem(entry["problem"])
        seed = int(entry["seed"])
        for bluffing in (False, True):
            who, rule_base = interview(
                target,
                seed,
                engineer=config.engineer,
                bluffing=bluffing,
                population_seed_offset=config.population_seed_offset,
                base_seed=config.base_seed,
            )
            scales = entry.get("output_scale")
            units = entry.get("output_unit")
            record = transcript(
                who,
                rule_base,
                target,
                variables=_split(entry.get("variables")),
                outputs=_split(entry.get("outputs")),
                variable_scale=float(entry.get("variable_scale", 1.0)),
                variable_unit=str(entry.get("variable_unit", "")),
                output_scale=[float(v) for v in str(scales).split(",")] if scales else None,
                output_unit=str(units).split(",") if units is not None else None,
            )
            whose = "the same interview answered at random" if bluffing else "the interview"
            title = f"{_label(PROBLEM_LABELS, entry['problem'])}, seed {seed}: {whose}"
            lines += [render(record, fmt="markdown", title=title).replace("# ", "### ", 1), ""]
    return lines


def _explanations(config: SweepConfig, entries: list[dict[str, Any]]) -> list[str]:
    """Return the configured readings of the front, honest and bluffer, as Markdown."""
    from brbwarm.explain import explain, render

    lines: list[str] = []
    for entry in entries:
        target = build_problem(entry["problem"])
        settings = {
            "algorithm": entry.get("algorithm", "nsga3"),
            "population": int(entry.get("population", 105)),
            "evaluations": config.evaluations,
            "engineer": config.engineer,
            "population_seed_offset": config.population_seed_offset,
            "run_seed_offset": config.run_seed_offset,
            "base_seed": config.base_seed,
        }
        seed = int(entry["seed"])
        honest = explain(target, seed, **settings)
        bluffer = explain(target, seed, bluffing=True, **settings)
        text = render(
            honest,
            bluffer,
            target,
            variables=_split(entry.get("variables")),
            outputs=_split(entry.get("outputs")),
            variable_scale=float(entry.get("variable_scale", 1.0)),
            variable_unit=str(entry.get("variable_unit", "")),
        )
        heading = (
            f"### {_label(PROBLEM_LABELS, entry['problem'])}, seed {seed}, "
            f"{_label(ALGORITHM_LABELS, settings['algorithm'])} at population "
            f"{settings['population']}"
        )
        body = text.replace("# What the front tells the engineer", heading, 1).replace(
            "\n## ", "\n#### "
        )
        lines += [body, ""]
    return lines


def _seeded_check(checks: dict[tuple[str, int], dict[str, Any]], arms: list[str]) -> list[str]:
    """Return the seeded arm's standing: wins and losses, then per-problem feasibility and final IGD+."""
    pairs = [("interview", "cold"), ("seeded", "cold"), ("interview", "seeded")]
    lines = [
        "| optimizer, population | "
        + " | ".join(f"{a} vs {b} (IGD+, HV, eps)" for a, b in pairs)
        + " |",
        "|---|" + "---|" * len(pairs),
    ]
    for (algorithm, population), problems in checks.items():
        cells = []
        for a, b in pairs:
            signs = {k: [compare(rec, a, b, k) for rec in problems.values()] for k in INDICATORS}
            cells.append(
                ", ".join(
                    f"{sum(s == 1 for s in signs[k])}/{sum(s == -1 for s in signs[k])}"
                    for k in INDICATORS
                )
            )
        lines.append(
            f"| {_label(ALGORITHM_LABELS, algorithm)}, {population} | " + " | ".join(cells) + " |"
        )
    lines += [
        "",
        "Per problem, medians over seeds of the feasible share of the first generation and of "
        "the final IGD+, per arm (cold / interview / seeded).",
        "",
        "| optimizer, population | problem | feasible share, generation 1 | final IGD+ |",
        "|---|---|---|---|",
    ]
    shown = [a for a in ("cold", "interview", "seeded") if a in arms]
    for (algorithm, population), problems in checks.items():
        for name, record in problems.items():
            feasible = " / ".join(
                f"{np.nanmedian([v[0] for v in record[a]['feasible']]):.2f}" for a in shown
            )
            final = " / ".join(
                f"{np.nanmedian([v[-1] for v in record[a]['igd_plus']]):.3f}" for a in shown
            )
            lines.append(
                f"| {_label(ALGORITHM_LABELS, algorithm)}, {population} | "
                f"{_label(PROBLEM_LABELS, name)} | {feasible} | {final} |"
            )
    return lines


def build_supplement(
    config: SweepConfig,
    exhibits: dict[str, Any],
    results_dir: Path,
    out: Path,
    *,
    report_dir: Path | None = None,
    checks_dir: Path | None = None,
    env_path: Path | None = None,
    front_directory: Path | None = None,
) -> str:
    """Assemble the supplementary material as Markdown.

    Args:
        config: The sweep's resolved configuration.
        exhibits: The exhibits configuration, with optional ``transcripts``
            and ``explanations`` lists.
        results_dir: Where the cell files are.
        out: Where the Markdown will be written; figure links are relative to it.
        report_dir: Where the report's figures are; ``results_dir/report`` by default.
        checks_dir: Where the checks sweep's cell files are, with the seeded
            arm, or ``None`` to leave the check out.
        env_path: The workflow's pinned environment file, if any.
        front_directory: Where the stored fronts are, or the default.

    Returns:
        The Markdown text.
    """
    results = load_results(results_dir)
    if not results:
        raise ValueError(f"No result files found in {results_dir}.")
    report_dir = Path(report_dir) if report_dir else Path(results_dir) / "report"
    pairs = comparison_pairs(config.arms, config.arms[0])
    lines = [
        "# Supplementary material",
        "",
        "Generated by `brbwarm supplement` from the stored results; every number here comes "
        "from the same files and functions as the paper's tables and figures.",
        "",
        "## Settings",
        "",
        *_settings(config),
        "",
        "## Environment",
        "",
        *_environment(env_path),
        "",
        "## How the simulated engineer answers",
        "",
        *_thresholds(),
        "",
        "## Problems and reference fronts",
        "",
        "Hypervolume of each front under the paper's reference point, which is the largest "
        "value a run can attain on that problem.",
        "",
        *_fronts(config, front_directory),
        "",
        tables_markdown(results, pairs, level=2),
        "## Trajectories",
        "",
        "Median and interquartile band over seeds, per generation, for every indicator and "
        "the set coverage against the cold start.",
        "",
    ]
    for algorithm, population in results:
        figure = report_dir / f"{algorithm}_p{population}.png"
        relative = os.path.relpath(figure, Path(out).parent)
        lines += [
            f"### {_label(ALGORITHM_LABELS, algorithm)} at population {population}",
            "",
            # A trailing non-breaking space keeps the image inline, so a PDF
            # converter places it here rather than floating it away from its heading.
            f"![{algorithm} at population {population}]({relative})\\ ",
            "",
        ]
    lines += [
        "## Head start and catch-up per indicator",
        "",
        f"Median over problems of the median head start of the {config.arms[1]} arm over "
        "the cold start, in the generations the cold start trails (needs after its first), and the share of seeds in which the cold start "
        "caught up within the budget, read on each indicator.",
        "",
        *_head_starts(results, config.arms[1]),
        "",
        "## Final IGD+ per problem",
        "",
        "Median and interquartile range over seeds of the final IGD+, which shows the "
        "repetitions on which a warm arm stalled.",
        "",
        *_final_spread(results, config.arms),
        "",
        "## Fallbacks to a cold draw",
        "",
        "Repetitions on which the rule base expected every point the walk looked at to fail, "
        "so the arm started from the cold start's population.",
        "",
        *_fallbacks(results, config.arms),
        "",
    ]
    checks = load_results(checks_dir) if checks_dir else {}
    if checks:
        arms = list(next(iter(next(iter(checks.values())).values())).keys())
        lines += [
            "## Check: seeding with the history itself",
            "",
            "The paper's sweep with one more arm, which places the feasible designs of the "
            "history the engineer answered from directly in the initial population and fills "
            "the rest with a cold draw. Same seeds, optimizers, budget and tests as the paper. "
            "It reads off how much of its own data the interview keeps.",
            "",
            *_seeded_check(checks, arms),
            "",
        ]
    transcripts = exhibits.get("transcripts", [])
    if transcripts:
        lines += ["## Interview transcripts", "", *_transcripts(config, transcripts)]
    explanations = exhibits.get("explanations", [])
    if explanations:
        lines += ["## What the front tells the engineer", "", *_explanations(config, explanations)]
    return "\n".join(lines) + "\n"
