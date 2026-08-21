"""Convergence metrics against the analytic front.

IGD and hypervolume come from ``desdeo.tools``; what this module adds are the
scalars that stay sensitive to a head start. Final IGD alone hides the effect
being studied: once both arms converge they agree, and the whole question is
which one got there first.
"""

import numpy as np
import polars as pl

# Objective columns a run record carries.
OBJECTIVE_COLUMNS = ("f_1", "f_2", "f_3")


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
    missing = [
        name for name in (*OBJECTIVE_COLUMNS, "generation") if name not in run_record.columns
    ]
    if missing:
        raise ValueError(f"Run record is missing columns {missing}.")

    generations = run_record["generation"].unique().sort()
    return np.array(
        [
            igd_at(
                run_record.filter(pl.col("generation") == generation)
                .select(*OBJECTIVE_COLUMNS)
                .to_numpy(),
                reference_front,
            )
            for generation in generations
        ]
    )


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
) -> dict[str, object]:
    """Reduce a run record to the convergence metrics of one cell.

    Args:
        run_record: A record carrying the objective columns and ``generation``.
        reference_front: The analytic front.
        targets: IGD levels to report a budget-to-reach for.

    Returns:
        The trajectory and the head-start-sensitive scalars derived from it.
    """
    trajectory = igd_trajectory(run_record, reference_front)
    return {
        "igd_trajectory": [float(value) for value in trajectory],
        "igd_initial": float(trajectory[0]),
        "igd_final": float(trajectory[-1]),
        "igd_auc": area_under_curve(trajectory),
        "generations": int(trajectory.size),
        "budget_to_target": {
            str(target): budget_to_target(trajectory, target) for target in targets
        },
    }
