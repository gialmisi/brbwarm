"""Deciding where on the difficulty surface an effect would be measurable.

The pilot looks for cells where the cold baseline is *clearly short of the
front at the budget horizon*: neither converged, which leaves nothing for a
warm start to improve on, nor stalled, where both arms would be equally bad and
any difference would say nothing about convergence speed.

Both halves of that criterion are made explicit here rather than eyeballed off a
plot, so the shortlist can be recomputed and argued with.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

# Verdicts a cell can receive.
CONVERGED = "converged"
STALLED = "stalled"
CANDIDATE = "candidate"


@dataclass(frozen=True)
class Criterion:
    """Thresholds separating a usable cell from an unusable one.

    Attributes:
        converged_multiple: A cell counts as converged once its final IGD is
            within this multiple of the best final IGD any cell achieved. The
            floor is measured from the sweep rather than assumed, since the
            attainable IGD depends on how finely the front is sampled.
        stalled_improvement: A cell counts as stalled when the relative
            improvement across the final quarter of its budget falls below this.
        tail_fraction: The fraction of the trajectory treated as the tail when
            measuring that improvement.
    """

    converged_multiple: float = 2.0
    stalled_improvement: float = 0.05
    tail_fraction: float = 0.25


def tail_improvement(trajectory: np.ndarray, tail_fraction: float = 0.25) -> float:
    """Return the relative IGD improvement across the tail of a trajectory.

    Args:
        trajectory: IGD per generation.
        tail_fraction: Fraction of the trajectory to treat as the tail.

    Returns:
        The improvement as a fraction of the IGD at the start of the tail;
        ``0.0`` for a trajectory too short to have a tail, and negative if the
        run got worse.
    """
    array = np.asarray(trajectory, dtype=float)
    if array.size < 2:
        return 0.0
    start = max(0, int(array.size * (1.0 - tail_fraction)) - 1)
    reference = array[start]
    if reference <= 0.0:
        return 0.0
    return float((reference - array[-1]) / reference)


def classify(final_igd: float, trajectory: np.ndarray, floor: float, criterion: Criterion) -> str:
    """Return the verdict for one cell.

    Args:
        final_igd: The cell's IGD at its budget horizon.
        trajectory: The cell's IGD per generation.
        floor: The best final IGD observed anywhere in the sweep.
        criterion: The thresholds to apply.

    Returns:
        One of :data:`CONVERGED`, :data:`STALLED`, or :data:`CANDIDATE`.
    """
    if final_igd <= criterion.converged_multiple * floor:
        return CONVERGED
    if tail_improvement(trajectory, criterion.tail_fraction) < criterion.stalled_improvement:
        return STALLED
    return CANDIDATE


def assess(metrics: pl.DataFrame, criterion: Criterion | None = None) -> pl.DataFrame:
    """Aggregate a sweep over seeds and give every cell a verdict.

    Args:
        metrics: One row per run, carrying the factor columns, ``igd_final``,
            ``igd_initial``, ``igd_auc``, and ``igd_trajectory``.
        criterion: Thresholds to apply. Defaults to :class:`Criterion`.

    Returns:
        One row per factor cell, with median statistics over seeds, the tail
        improvement, and the verdict. Sorted with candidates first.

    Raises:
        ValueError: If *metrics* is empty or lacks the columns needed.
    """
    criterion = criterion or Criterion()
    required = {"n", "k", "lambda", "budget", "igd_final", "igd_initial", "igd_trajectory"}
    if metrics.is_empty():
        raise ValueError("No runs to assess.")
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"Metrics are missing columns {sorted(missing)}.")

    factors = ["n", "k", "lambda", "budget"]
    grouped = (
        metrics.group_by(factors)
        .agg(
            seeds=pl.len(),
            igd_initial=pl.col("igd_initial").median(),
            igd_final_median=pl.col("igd_final").median(),
            igd_final_spread=pl.col("igd_final").std(),
            igd_auc=pl.col("igd_auc").median(),
        )
        .sort(factors)
    )

    minimum = grouped["igd_final_median"].min()
    assert isinstance(minimum, float)  # noqa: S101 - a schema guarantee, not a check
    floor = minimum
    trajectories = _median_trajectories(metrics, factors)

    verdicts, improvements = [], []
    for row in grouped.iter_rows(named=True):
        key = tuple(row[factor] for factor in factors)
        trajectory = trajectories[key]
        improvements.append(tail_improvement(trajectory, criterion.tail_fraction))
        verdicts.append(classify(row["igd_final_median"], trajectory, floor, criterion))

    return (
        grouped.with_columns(
            tail_improvement=pl.Series(improvements),
            verdict=pl.Series(verdicts),
            igd_floor=pl.lit(floor),
        )
        .with_columns(headroom=pl.col("igd_final_median") / floor)
        .with_columns(
            # How many times over each threshold the cell sits, taking the
            # weaker of the two. A cell scoring highly is far from being
            # disqualified in either direction, which is what "neither
            # converged nor stalled" is asking for; ranking on headroom alone
            # would favour cells sitting right on the edge of stalling.
            comfort=pl.min_horizontal(
                pl.col("headroom") / criterion.converged_multiple,
                pl.col("tail_improvement") / criterion.stalled_improvement,
            )
        )
        .sort(
            [pl.col("verdict") != CANDIDATE, "comfort"],
            descending=[False, True],
        )
    )


def _median_trajectories(metrics: pl.DataFrame, factors: list[str]) -> dict[tuple, np.ndarray]:
    """Return the per-generation median trajectory of each factor cell."""
    trajectories: dict[tuple, np.ndarray] = {}
    for key, block in metrics.group_by(factors):
        stacked = np.array(block["igd_trajectory"].to_list(), dtype=float)
        trajectories[tuple(key)] = np.median(stacked, axis=0)
    return trajectories


def median_trajectories(metrics: pl.DataFrame) -> dict[tuple, np.ndarray]:
    """Return each factor cell's median IGD trajectory over its seeds.

    Args:
        metrics: One row per run, carrying the factor columns and
            ``igd_trajectory``.

    Returns:
        Median trajectories keyed by ``(n, k, lambda, budget)``.
    """
    return _median_trajectories(metrics, ["n", "k", "lambda", "budget"])
