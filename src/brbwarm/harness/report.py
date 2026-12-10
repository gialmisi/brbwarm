"""Reading a sweep's results into tables and figures.

A comparison between two arms on one problem is a paired Wilcoxon signed-rank
test over seeds on the final value of an indicator, counted as a significant
win or loss at the five percent level. Tables count those over problems;
figures show the median trajectory per arm with its interquartile band.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import wilcoxon

if TYPE_CHECKING:
    from matplotlib.axes import Axes

if TYPE_CHECKING:
    pass

# The indicators a table reports, and whether lower is better.
INDICATORS = {"igd_plus": True, "hv": False, "epsilon": True}
# The indicator the head start and the catch-up are read on.
HEAD_INDICATOR = "igd_plus"


def head_start_generations(heads: list[int | None]) -> list[int]:
    """Return the head starts in generations the cold start trails, one per seed that has one.

    A sweep stores, per seed, the one-based generation at which the cold
    start first reaches what the warm arm had in its first generation (its
    initial population), or None when it never does within the budget. The
    head start is one less: the generations the cold start needs after its
    own first, zero when its initial population is already as good. Seeds
    without a value are left out, so a median over the rest is a lower bound.

    Args:
        heads: The stored generations, one per seed.

    Returns:
        The head starts of the seeds that have one.
    """
    return [h - 1 for h in heads if h is not None]


# Significance level of a win.
ALPHA = 0.05

# Colours the figures use per arm; anything else gets the fallback. Black,
# vermillion and sky blue from the Okabe-Ito palette: told apart by people
# with colour vision deficiency, and by luminance alone when printed in grey.
COLOURS = {"cold": "#000000", "interview": "#D55E00", "bluffing": "#56B4E9"}
FALLBACK_COLOUR = "#0072B2"


def load_results(directory: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Return every cell file under *directory*, grouped by optimizer and population asked.

    Args:
        directory: Where `brbwarm.harness.sweep.run_sweep` wrote, holding one
            ``{algorithm}_p{population}`` directory per configuration with
            one JSON file per problem.

    Returns:
        A mapping from ``(algorithm, population)`` to ``{problem: record}``,
        problems in file order, provenance left out.
    """
    found: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(Path(directory).glob("*_p*/*.json")):
        algorithm, _, population = path.parent.name.rpartition("_p")
        if not population.isdigit():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        found.setdefault((algorithm, int(population)), {})[path.stem] = {
            key: value for key, value in record.items() if not key.startswith("_")
        }
    return found


def _final(series: list[list[float]]) -> np.ndarray:
    return np.array([values[-1] for values in series], dtype=float)


def _first(series: list[list[float]]) -> np.ndarray:
    return np.array([values[0] for values in series], dtype=float)


def compare(record: dict[str, Any], arm: str, other: str, indicator: str) -> int:
    """Return 1 if *arm* beats *other* significantly on the final value, -1 if it loses, else 0.

    Args:
        record: One problem's record from a result file.
        arm: The arm compared.
        other: The arm compared against.
        indicator: One of `INDICATORS`.

    Returns:
        The sign of a significant difference, or zero.
    """
    lower = INDICATORS[indicator]
    x, y = _final(record[arm][indicator]), _final(record[other][indicator])
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or not np.any(x[ok] != y[ok]):
        return 0
    p = float(wilcoxon(x[ok], y[ok]).pvalue)
    if p >= ALPHA:
        return 0
    better = np.median(x[ok] - y[ok]) < 0 if lower else np.median(x[ok] - y[ok]) > 0
    return 1 if better else -1


def wins_table(
    results: dict[tuple[str, int], dict[str, Any]], pairs: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    """Count significant wins and losses over problems, per configuration and pair.

    Args:
        results: What `load_results` returned.
        pairs: Arm pairs to compare, each as ``(arm, other)``.

    Returns:
        One row per configuration and pair with wins and losses per
        indicator, the median head start in generations, and the share of
        seeds in which the cold arm caught up, both on `HEAD_INDICATOR`.
    """
    rows = []
    for (algorithm, population), problems in results.items():
        for arm, other in pairs:
            row: dict[str, Any] = {
                "algorithm": algorithm,
                "population": population,
                "arm": arm,
                "against": other,
                "problems": len(problems),
            }
            for indicator in INDICATORS:
                signs = [compare(record, arm, other, indicator) for record in problems.values()]
                row[f"{indicator}_wins"] = sum(s == 1 for s in signs)
                row[f"{indicator}_losses"] = sum(s == -1 for s in signs)
            heads = [
                np.median(head_start_generations(record[arm][f"head_{HEAD_INDICATOR}"]) or [np.nan])
                for record in problems.values()
            ]
            caught = [
                np.mean([c is not None for c in record[arm][f"catch_{HEAD_INDICATOR}"]])
                for record in problems.values()
            ]
            row["head_start"] = float(np.nanmedian(heads)) if heads else float("nan")
            row["cold_caught_up"] = float(np.mean(caught)) if caught else float("nan")
            rows.append(row)
    return rows


def signs_table(
    problems: dict[str, Any], pairs: list[tuple[str, str]]
) -> dict[str, dict[str, str]]:
    """Return, per problem and pair, the win signs on the three indicators as a short string.

    Args:
        problems: One configuration's problems from `load_results`.
        pairs: Arm pairs to compare.

    Returns:
        ``{problem: {"arm vs other": "+=-"}}`` with one character per
        indicator in `INDICATORS` order.
    """
    marks = {1: "+", -1: "-", 0: "="}
    table = {}
    for name, record in problems.items():
        table[name] = {
            f"{arm} vs {other}": "".join(
                marks[compare(record, arm, other, indicator)] for indicator in INDICATORS
            )
            for arm, other in pairs
        }
    return table


def tables_markdown(
    results: dict[tuple[str, int], dict[str, Any]], pairs: list[tuple[str, str]], *, level: int = 1
) -> str:
    """Return the wins table and the per-problem signs as Markdown.

    Args:
        results: What `load_results` returned.
        pairs: Arm pairs to compare.
        level: Heading level of the sections.

    Returns:
        Markdown text.
    """
    head = "#" * level
    lines = [f"{head} Wins and losses over problems", ""]
    lines.append(
        "| optimizer | population | comparison | IGD+ | HV | epsilon | head start | cold caught up |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in wins_table(results, pairs):
        lines.append(
            f"| {row['algorithm']} | {row['population']} | {row['arm']} vs {row['against']} "
            f"| {row['igd_plus_wins']}/{row['igd_plus_losses']} | {row['hv_wins']}/{row['hv_losses']} "
            f"| {row['epsilon_wins']}/{row['epsilon_losses']} | {row['head_start']:.1f} "
            f"| {row['cold_caught_up']:.2f} |"
        )
    for (algorithm, population), problems in results.items():
        lines += ["", f"{head} Per problem, {algorithm} at population {population}", ""]
        columns = [f"{arm} vs {other}" for arm, other in pairs]
        lines.append("| problem | " + " | ".join(columns) + " |")
        lines.append("|---|" + "---|" * len(columns))
        for name, signs in signs_table(problems, pairs).items():
            lines.append(f"| {name} | " + " | ".join(signs[c] for c in columns) + " |")
    lines += [
        "",
        "Wins and losses are significant at five percent by a paired Wilcoxon test over seeds "
        "on the final value; signs are IGD+, hypervolume and epsilon in that order; head start and catch-up are read on IGD+.",
    ]
    return "\n".join(lines) + "\n"


def write_tables(
    results: dict[tuple[str, int], dict[str, Any]], pairs: list[tuple[str, str]], path: Path
) -> Path:
    """Write the wins table and the per-problem signs as one Markdown file.

    Args:
        results: What `load_results` returned.
        pairs: Arm pairs to compare.
        path: The Markdown file to write.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tables_markdown(results, pairs), encoding="utf-8")
    return path


def plot_trajectories(
    results: dict[tuple[str, int], dict[str, Any]], directory: Path, arms: list[str]
) -> list[Path]:
    """Draw one figure per configuration: problems down, indicators across.

    Args:
        results: What `load_results` returned.
        directory: Where the figures go.
        arms: The arms to draw, in legend order.

    Returns:
        The paths written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("igd_plus", "IGD+ (lower is better)"),
        ("hv", "hypervolume (higher is better)"),
        ("epsilon", "additive epsilon (lower is better)"),
        ("cover", "C(arm, cold) solid, C(cold, arm) dashed"),
    ]

    def band(
        ax: "Axes", series: list[list[float]], colour: str, label: str | None, style: str
    ) -> None:
        length = min(len(values) for values in series)
        matrix = np.array([values[:length] for values in series], dtype=float)
        generations = np.arange(1, length + 1)
        ax.plot(generations, np.nanmedian(matrix, axis=0), style, color=colour, label=label, lw=1.6)
        ax.fill_between(
            generations,
            np.nanpercentile(matrix, 25, axis=0),
            np.nanpercentile(matrix, 75, axis=0),
            color=colour,
            alpha=0.15,
            lw=0,
        )

    written = []
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for (algorithm, population), problems in results.items():
        names = list(problems)
        fig, axes = plt.subplots(
            len(names), len(panels), figsize=(4.2 * len(panels), 2.6 * len(names)), squeeze=False
        )
        for i, name in enumerate(names):
            record = problems[name]
            for j, (key, label) in enumerate(panels):
                ax = axes[i, j]
                for arm in arms:
                    if arm not in record:
                        continue
                    colour = COLOURS.get(arm, FALLBACK_COLOUR)
                    if key == "cover":
                        if arm == "cold" or not any(record[arm]["cover"]):
                            continue
                        band(ax, record[arm]["cover"], colour, arm, "-")
                        band(ax, record[arm]["covered"], colour, None, "--")
                    else:
                        band(ax, record[arm][key], colour, arm, "-")
                if i == 0:
                    ax.set_title(label, fontsize=9)
                if j == 0:
                    ax.set_ylabel(
                        f"{name}\n(population {record.get('population', '?')})", fontsize=9
                    )
                if i == len(names) - 1:
                    ax.set_xlabel("generation")
                ax.grid(alpha=0.3)
                ax.tick_params(labelsize=8)
                if key == "cover":
                    ax.set_ylim(-0.02, 1.02)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(
            f"{algorithm} at population {population} (median and interquartile band over seeds)",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        path = directory / f"{algorithm}_p{population}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        written.append(path)
    return written
