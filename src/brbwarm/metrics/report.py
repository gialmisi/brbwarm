"""Rendering a calibration sweep as figures and a written summary.

Kept as code rather than done by hand so the shortlist can be regenerated from
the artifacts, and so the criterion that produced it is inspectable rather than
implied by a plot.
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from brbwarm.metrics.calibration import CANDIDATE, Criterion, assess, median_trajectories

# Figure written alongside the report.
TRAJECTORY_FIGURE = "igd_trajectories.png"
FINAL_IGD_FIGURE = "igd_final_vs_lambda.png"


def plot_trajectories(metrics: pl.DataFrame, path: Path) -> Path:
    """Plot median IGD against generation, faceted by problem size.

    Args:
        metrics: One row per run.
        path: File to write.

    Returns:
        The path written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trajectories = median_trajectories(metrics)
    budgets = sorted({key[3] for key in trajectories})
    sizes = sorted({(key[0], key[1]) for key in trajectories})
    lambdas = sorted({key[2] for key in trajectories})
    colours = plt.get_cmap("viridis")(np.linspace(0.15, 0.9, len(lambdas)))

    figure, axes = plt.subplots(
        len(budgets), len(sizes), figsize=(3.1 * len(sizes), 2.9 * len(budgets)), squeeze=False
    )
    for row, budget in enumerate(budgets):
        for column, (n, k) in enumerate(sizes):
            axis = axes[row][column]
            for colour, lam in zip(colours, lambdas, strict=True):
                trajectory = trajectories.get((n, k, lam, budget))
                if trajectory is None:
                    continue
                axis.plot(
                    range(1, len(trajectory) + 1),
                    trajectory,
                    color=colour,
                    label=f"$\\lambda$={lam:g}",
                    linewidth=1.4,
                )
            axis.set_yscale("log")
            axis.set_title(f"n={n}, k={k}, budget={budget}", fontsize=9)
            axis.grid(alpha=0.25, which="both")
            if column == 0:
                axis.set_ylabel("IGD (median over seeds)")
            if row == len(budgets) - 1:
                axis.set_xlabel("generation")

    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(lambdas), frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_final_igd(assessed: pl.DataFrame, path: Path) -> Path:
    """Plot final IGD against the coupling weight, one line per problem size.

    Args:
        assessed: The output of :func:`~brbwarm.metrics.calibration.assess`.
        path: File to write.

    Returns:
        The path written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = sorted(assessed["budget"].unique().to_list())
    figure, axes = plt.subplots(1, len(budgets), figsize=(4.4 * len(budgets), 3.6), squeeze=False)

    for column, budget in enumerate(budgets):
        axis = axes[0][column]
        block = assessed.filter(pl.col("budget") == budget)
        for (n, k), group in block.group_by(["n", "k"], maintain_order=True):
            group = group.sort("lambda")
            axis.plot(group["lambda"], group["igd_final_median"], marker="o", label=f"n={n}, k={k}")
        floor = float(assessed["igd_floor"][0])
        axis.axhline(floor, color="grey", linestyle=":", linewidth=1)
        axis.axhline(2 * floor, color="grey", linestyle="--", linewidth=1)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("$\\lambda$")
        axis.set_title(f"budget = {budget}", fontsize=10)
        axis.grid(alpha=0.25, which="both")
        if column == 0:
            axis.set_ylabel("final IGD (median over seeds)")
            axis.legend(fontsize=8, frameon=False)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _table(frame: pl.DataFrame, columns: list[str]) -> str:
    """Render *frame* as a Markdown table over *columns*."""
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for row in frame.select(columns).iter_rows(named=True):
        cells = []
        for column in columns:
            value = row[column]
            cells.append(f"{value:.4g}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def write_report(
    metrics: pl.DataFrame,
    out_dir: Path,
    criterion: Criterion | None = None,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Render a calibration sweep to a Markdown report with figures.

    Args:
        metrics: One row per run of the sweep.
        out_dir: Directory to write the report and its figures into.
        criterion: Thresholds to apply. Defaults to :class:`Criterion`.
        provenance: Extra facts to record, such as the algorithm that ran.

    Returns:
        The path of the written report.
    """
    criterion = criterion or Criterion()
    assessed = assess(metrics, criterion)
    out_dir = Path(out_dir)
    figures = out_dir / "figures"

    plot_trajectories(metrics, figures / TRAJECTORY_FIGURE)
    plot_final_igd(assessed, figures / FINAL_IGD_FIGURE)

    candidates = assessed.filter(pl.col("verdict") == CANDIDATE)
    floor = float(assessed["igd_floor"][0])
    summary_columns = [
        "n",
        "k",
        "lambda",
        "budget",
        "seeds",
        "igd_initial",
        "igd_final_median",
        "igd_final_spread",
        "headroom",
        "tail_improvement",
        "verdict",
    ]

    lines = [
        "# Calibration pilot",
        "",
        f"{metrics.height} runs over {assessed.height} factor cells, cold arm only.",
        "",
        "## Criterion",
        "",
        "A cell is usable when the cold baseline is clearly short of the front at",
        "the budget horizon: far enough from it that a warm start has something to",
        "improve on, and still descending, so what is being compared is convergence",
        "speed rather than a shared inability to make progress.",
        "",
        f"- **Converged** when median final IGD is within {criterion.converged_multiple:g}x the",
        f"  best final IGD seen anywhere in the sweep ({floor:.4g}). Nothing left to gain.",
        f"- **Stalled** when IGD improves by less than {criterion.stalled_improvement:.0%} across the",
        f"  final {criterion.tail_fraction:.0%} of the budget. Both arms would be equally stuck.",
        "- **Candidate** otherwise.",
        "",
        "The floor is measured from the sweep rather than assumed, since attainable",
        "IGD depends on how finely the reference front is sampled.",
        "",
        "## Figures",
        "",
        f"![IGD trajectories](figures/{TRAJECTORY_FIGURE})",
        "",
        f"![Final IGD against lambda](figures/{FINAL_IGD_FIGURE})",
        "",
        "## Candidates",
        "",
    ]

    if candidates.is_empty():
        lines += ["**No cell in the swept range met the criterion.**", ""]
    else:
        best = candidates.row(0, named=True)
        lines += [
            f"{candidates.height} of {assessed.height} cells qualify, ordered by comfort: how",
            "many times over the weaker of the two thresholds a cell sits, so the cell at the",
            "top is the one furthest from being disqualified in either direction.",
            "",
            _table(candidates, summary_columns),
            "",
            "### Recommendation",
            "",
            f"**n = {best['n']}, k = {best['k']}, lambda = {best['lambda']:g}, "
            f"budget = {best['budget']}.**",
            "",
            f"Cold start ends at IGD {best['igd_final_median']:.4g}, "
            f"{best['headroom']:.3g}x the best value reached anywhere in the sweep, so there is"
            " room for a warm start to show a difference. It is still improving by"
            f" {best['tail_improvement']:.1%} across the final quarter of its budget, so the two"
            " arms would be compared while the search is still making progress rather than after"
            " both have run out of it.",
            "",
            f"Spread across {best['seeds']} seeds is {best['igd_final_spread']:.3g}"
            f" ({best['igd_final_spread'] / best['igd_final_median']:.0%} of the median), which"
            " bounds how large an effect would be distinguishable from seed noise.",
        ]

    lines += ["", "## Every cell", "", _table(assessed, summary_columns), ""]

    if provenance:
        lines += ["## Provenance", ""]
        lines += [f"- **{key}**: {value}" for key, value in sorted(provenance.items())]
        lines += [""]

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibration_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
