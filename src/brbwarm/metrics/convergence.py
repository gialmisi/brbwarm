"""Convergence metrics against the analytic front.

IGD and hypervolume come from ``desdeo.tools``; what this module adds are the
scalars that stay sensitive to a head start. Final IGD alone hides the effect
being studied: once both arms converge they agree, and the whole question is
which one got there first.
"""

from collections.abc import Callable

import numpy as np
import polars as pl

# Objective columns a run record carries.
OBJECTIVE_COLUMNS = ("f_1", "f_2", "f_3")

# Reference point for hypervolume, one component for every objective.
DEFAULT_REFERENCE_POINT = 1.1


def igd_at(objectives: np.ndarray, reference_front: np.ndarray) -> float:
    """Return the inverted generational distance of a set to the front.

    Args:
        objectives: Objective vectors of shape ``(n_individuals, 3)``.
        reference_front: The analytic front, shape ``(num_points, 3)``.

    Returns:
        The IGD value; smaller is closer.
    """
    # lazy import
    from desdeo.tools.indicators_unary import distance_indicators

    return float(distance_indicators(objectives, reference_front).igd)


def normalise(objectives: np.ndarray, ideal: np.ndarray, nadir: np.ndarray) -> np.ndarray:
    """Map objectives onto a common scale, where they vary from 0 to 1.

    Values outside the front's range are mapped outside ``[0, 1]``, which
    can happen during an evolutionary process.

    Args:
        objectives: Objective vectors of shape ``(n_points, n_objectives)``.
        ideal: The front's best value per objective.
        nadir: The front's worst value per objective.

    Returns:
        Normalised objective vectors of the same shape.

    Raises:
        ValueError: If any objective has no range to normalise by.
    """
    span = np.asarray(nadir, dtype=float) - np.asarray(ideal, dtype=float)
    if np.any(span <= 0):
        raise ValueError(f"Every objective needs a positive range; got nadir - ideal = {span}.")
    return (np.asarray(objectives, dtype=float) - np.asarray(ideal, dtype=float)) / span


def hypervolume_at(
    objectives: np.ndarray, reference_point: float = DEFAULT_REFERENCE_POINT
) -> float:
    """Return the hypervolume a set of solutions dominates.

    Args:
        objectives: Objective vectors of shape ``(n_individuals, 3)``.
        reference_point: The value of every reference point component.

    Returns:
        The dominated hypervolume.

    Raises:
        ValueError: If *reference_point* is below one.
    """
    from desdeo.tools.indicators_unary import hv

    if reference_point < 1.0:
        raise ValueError(f"reference_point must be at least 1, got {reference_point}.")
    if len(objectives) == 0:
        return 0.0
    return float(hv(np.asarray(objectives, dtype=float), reference_point))


def _per_generation(
    run_record: pl.DataFrame, measure: "Callable[[np.ndarray], float]"
) -> np.ndarray:
    """Apply *measure* to each generation's objective vectors, in order."""
    missing = [
        name for name in (*OBJECTIVE_COLUMNS, "generation") if name not in run_record.columns
    ]
    if missing:
        raise ValueError(f"Run record is missing columns {missing}.")

    generations = run_record["generation"].unique().sort()
    return np.array(
        [
            measure(
                run_record.filter(pl.col("generation") == generation)
                .select(*OBJECTIVE_COLUMNS)
                .to_numpy()
            )
            for generation in generations
        ]
    )


def hypervolume_trajectory(
    run_record: pl.DataFrame, reference_point: float = DEFAULT_REFERENCE_POINT
) -> np.ndarray:
    """Return hypervolume per generation, in generation order.

    Args:
        run_record: A record carrying the objective columns and ``generation``.
        reference_point: The value of every reference point component.

    Returns:
        Array of shape ``(n_generations,)``.

    Raises:
        ValueError: If the record lacks the columns this needs.
    """
    return _per_generation(run_record, lambda block: hypervolume_at(block, reference_point))


def igd_trajectory(run_record: pl.DataFrame, reference_front: np.ndarray) -> np.ndarray:
    """Return IGD per generation, in generation order.

    Args:
        run_record: A record carrying the objective columns and ``generation``.
        reference_front: The analytic front, shape ``(num_points, 3)``.

    Returns:
        Array of shape ``(n_generations,)``.

    Raises:
        ValueError: If the record lacks the columns this needs.
    """
    return _per_generation(run_record, lambda block: igd_at(block, reference_front))


def budget_to_target(trajectory: np.ndarray, target: float) -> int | None:
    """Return the first generation at which a trajectory reaches *target*.

    Args:
        trajectory: IGD per generation, generation 1 first.
        target: The IGD to reach.

    Returns:
        The one-based generation, or ``None`` if the target is never reached.
    """
    reached = np.flatnonzero(np.asarray(trajectory) <= target)
    return int(reached[0]) + 1 if reached.size else None


def area_under_curve(trajectory: np.ndarray) -> float:
    """Return the area under an IGD-versus-generation curve.

    Sensitive to the whole trajectory rather than its endpoint, so an arm that
    starts closer scores better even when both finish together.

    Args:
        trajectory: IGD per generation.

    Returns:
        The trapezoidal area. Zero for a single-generation trajectory.
    """
    array = np.asarray(trajectory, dtype=float)
    if array.size < 2:
        return 0.0
    return float(np.trapezoid(array))


def summarise_convergence(
    run_record: pl.DataFrame,
    reference_front: np.ndarray,
    targets: tuple[float, ...] = (0.1, 0.05, 0.02),
    reference_point: float = DEFAULT_REFERENCE_POINT,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Reduce a run record to the convergence metrics of one cell.

    Args:
        run_record: A record carrying the objective columns and ``generation``.
        reference_front: The analytic front.
        targets: IGD levels to report a budget-to-reach for.
        reference_point: The value of every hypervolume reference component.
        bounds: The front's ideal and nadir. When given, both the record and the
            front are put on that scale before either indicator is computed, so
            an objective measured in large units cannot dominate the result.

    Returns:
        Both trajectories and the head-start-sensitive scalars derived from them.
    """
    if bounds is not None:
        ideal, nadir = bounds
        columns = [
            pl.col(name).sub(low).truediv(high - low).alias(name)
            for name, low, high in zip(OBJECTIVE_COLUMNS, ideal, nadir, strict=True)
        ]
        run_record = run_record.with_columns(columns)
        reference_front = normalise(reference_front, ideal, nadir)

    trajectory = igd_trajectory(run_record, reference_front)
    hypervolume = hypervolume_trajectory(run_record, reference_point)
    return {
        "igd_trajectory": [float(value) for value in trajectory],
        "igd_initial": float(trajectory[0]),
        "igd_final": float(trajectory[-1]),
        "igd_auc": area_under_curve(trajectory),
        # Larger is better here, so a larger area is a better run -- the
        # opposite of the IGD area beside it.
        "hv_trajectory": [float(value) for value in hypervolume],
        "hv_initial": float(hypervolume[0]),
        "hv_final": float(hypervolume[-1]),
        "hv_auc": area_under_curve(hypervolume),
        "hv_reference_point": float(reference_point),
        "normalised": bounds is not None,
        "generations": int(trajectory.size),
        "budget_to_target": {
            str(target): budget_to_target(trajectory, target) for target in targets
        },
    }
