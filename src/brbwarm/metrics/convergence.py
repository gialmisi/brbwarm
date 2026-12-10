"""Convergence metrics against the analytic front.

IGD and hypervolume come from ``desdeo.tools``; the additive epsilon indicator
and the feasible share are computed here, as are the per-generation
trajectories and the scalars that stay sensitive to a head start. Final IGD
alone hides the effect being studied: once both arms converge they agree, and
the whole question is which one got there first.
"""

import re
from collections.abc import Callable

import numpy as np
import polars as pl

# Objective columns a run record carries.
OBJECTIVE_COLUMNS = ("f_1", "f_2", "f_3")


def objective_columns(run_record: pl.DataFrame) -> list[str]:
    """Return the objective columns a run record carries, in numeric order.

    A record names its objectives ``f_1`` upward. Reading them off the record
    rather than assuming three lets the same metrics serve a two-objective
    problem.
    """
    found = [name for name in run_record.columns if re.fullmatch(r"f_\d+", name)]
    return sorted(found, key=lambda name: int(name[2:]))


# Reference point for hypervolume, one component for every objective.
DEFAULT_REFERENCE_POINT = 1.1


def constraint_columns(run_record: pl.DataFrame) -> list[str]:
    """Return the constraint columns a run record carries, if any.

    DESDEO names a constraint ``g_1`` upward, the same way objectives are
    ``f_1`` upward by the time a record is built. A record from a problem
    stated without constraints has none, and everything downstream then treats
    every solution as feasible.

    Args:
        run_record: A record from a run.

    Returns:
        The constraint column names, in order.
    """
    found = [name for name in run_record.columns if name.startswith("g_")]
    return sorted(found, key=lambda name: int(name.split("_")[1]))


def feasible_only(run_record: pl.DataFrame) -> pl.DataFrame:
    """Drop the solutions that break a constraint.

    An infeasible solution can dominate every feasible one, so measuring a
    population without dropping them reports a hypervolume no admissible design
    achieves. DESDEO's convention is that a positive constraint value means the
    constraint is broken.

    Args:
        run_record: A record from a run.

    Returns:
        The record with infeasible rows removed. Unchanged where the problem
        has no constraints.
    """
    columns = constraint_columns(run_record)
    if not columns:
        return run_record
    keep = pl.all_horizontal([pl.col(name) <= 0.0 for name in columns])
    return run_record.filter(keep)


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

    if len(objectives) == 0:
        # A generation with no feasible member has no distance to the front.
        # It is not a zero, which would read as perfect; it is missing.
        return float("nan")
    return float(distance_indicators(objectives, reference_front).igd)


def igd_plus_at(objectives: np.ndarray, reference_front: np.ndarray) -> float:
    """Return the modified inverted generational distance (IGD+) of a set to the front.

    Unlike IGD, IGD+ counts only the amounts by which a solution is worse
    than a front point, which makes it weakly Pareto compliant
    (Ishibuchi et al. 2015).

    Args:
        objectives: Objective vectors of shape ``(n_individuals, n_objectives)``.
        reference_front: The front, shape ``(num_points, n_objectives)``.

    Returns:
        The IGD+ value; smaller is closer.

    Note:
        Computed by moocore (all objectives minimised). DESDEO's
        ``igd_plus_indicator`` gives the same value but loops over every pair
        of front point and solution in Python, which is too slow for a front
        of thousands of points read every generation.
    """
    # lazy import
    import moocore

    if len(objectives) == 0:
        # As for IGD: missing, not zero.
        return float("nan")
    solutions = np.asarray(objectives, dtype=float)
    front = np.asarray(reference_front, dtype=float)
    return float(moocore.igd_plus(solutions, ref=front))


def epsilon_at(objectives: np.ndarray, reference_front: np.ndarray) -> float:
    """Return the additive epsilon indicator of a set against the front.

    The smallest amount by which every objective of every set member would
    have to improve for the set to weakly dominate every front point. Unlike
    IGD it is a worst case: one part of the front the set has not reached sets
    the value on its own, however well the rest is covered.

    Args:
        objectives: Objective vectors of shape ``(n_individuals, m)``.
        reference_front: The analytic front, shape ``(num_points, m)``.

    Returns:
        The epsilon value; smaller is closer, zero when every front point is
        weakly dominated. ``nan`` for an empty set.
    """
    objectives = np.atleast_2d(np.asarray(objectives, dtype=float))
    reference_front = np.atleast_2d(np.asarray(reference_front, dtype=float))
    if len(objectives) == 0:
        return float("nan")
    # For every front point, the member that needs the smallest uniform shift
    # to cover it; then the front point that needs the most.
    shift = (objectives[:, None, :] - reference_front[None, :, :]).max(axis=2)
    return float(shift.min(axis=0).max())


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
    # Fewer than two objective columns is a defective record, and the three the
    # study began with are what it is then held against.
    found = objective_columns(run_record)
    expected = found if len(found) >= 2 else list(OBJECTIVE_COLUMNS)
    missing = [name for name in (*expected, "generation") if name not in run_record.columns]
    if missing:
        raise ValueError(f"Run record is missing columns {missing}.")

    # Generations come from the whole record, not from the feasible part: a
    # generation in which nothing is feasible still happened, and has to appear
    # in the trajectory as the empty measurement it was.
    generations = run_record["generation"].unique().sort()
    feasible = feasible_only(run_record)
    return np.array(
        [
            measure(
                feasible.filter(pl.col("generation") == generation)
                .select(*objective_columns(run_record))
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


def igd_plus_trajectory(run_record: pl.DataFrame, reference_front: np.ndarray) -> np.ndarray:
    """Return IGD+ per generation, in generation order.

    Args:
        run_record: A record carrying the objective columns and ``generation``.
        reference_front: The front, shape ``(num_points, n_objectives)``.

    Returns:
        Array of shape ``(n_generations,)``.

    Raises:
        ValueError: If the record lacks the columns this needs.
    """
    return _per_generation(run_record, lambda block: igd_plus_at(block, reference_front))


def epsilon_trajectory(run_record: pl.DataFrame, reference_front: np.ndarray) -> np.ndarray:
    """Return the additive epsilon indicator per generation, in generation order.

    Args:
        run_record: A record carrying the objective columns and ``generation``.
        reference_front: The analytic front, shape ``(num_points, m)``.

    Returns:
        Array of shape ``(n_generations,)``.

    Raises:
        ValueError: If the record lacks the columns this needs.
    """
    return _per_generation(run_record, lambda block: epsilon_at(block, reference_front))


def feasible_share_trajectory(run_record: pl.DataFrame) -> np.ndarray:
    """Return the share of each generation that breaks no constraint.

    A diagnostic beside the indicators rather than one of them: a warm start
    that seats its population inside the feasible region shows here first,
    and a generation the indicators report as missing shows here as zero.

    Args:
        run_record: A record carrying ``generation`` and any constraint columns.

    Returns:
        Array of shape ``(n_generations,)``, all ones for an unconstrained
        problem.

    Raises:
        ValueError: If the record has no ``generation`` column.
    """
    if "generation" not in run_record.columns:
        raise ValueError("Run record is missing columns ['generation'].")
    generations = run_record["generation"].unique().sort()
    columns = constraint_columns(run_record)
    if not columns:
        return np.ones(len(generations))
    feasible = pl.all_horizontal([pl.col(name) <= 0.0 for name in columns])
    shares = (
        run_record.with_columns(feasible.alias("_feasible"))
        .group_by("generation")
        .agg(pl.col("_feasible").mean())
        .sort("generation")
    )
    return shares["_feasible"].to_numpy().astype(float)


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
            for name, low, high in zip(objective_columns(run_record), ideal, nadir, strict=True)
        ]
        run_record = run_record.with_columns(columns)
        reference_front = normalise(reference_front, ideal, nadir)

    trajectory = igd_trajectory(run_record, reference_front)
    igd_plus = igd_plus_trajectory(run_record, reference_front)
    hypervolume = hypervolume_trajectory(run_record, reference_point)
    epsilon = epsilon_trajectory(run_record, reference_front)
    feasible_share = feasible_share_trajectory(run_record)
    return {
        "igd_trajectory": [float(value) for value in trajectory],
        "igd_initial": float(trajectory[0]),
        "igd_final": float(trajectory[-1]),
        "igd_auc": area_under_curve(trajectory),
        "igd_plus_trajectory": [float(value) for value in igd_plus],
        "igd_plus_initial": float(igd_plus[0]),
        "igd_plus_final": float(igd_plus[-1]),
        "igd_plus_auc": area_under_curve(igd_plus),
        # Larger is better here, so a larger area is a better run -- the
        # opposite of the IGD area beside it.
        "hv_trajectory": [float(value) for value in hypervolume],
        "hv_initial": float(hypervolume[0]),
        "hv_final": float(hypervolume[-1]),
        "hv_auc": area_under_curve(hypervolume),
        "hv_reference_point": float(reference_point),
        "epsilon_trajectory": [float(value) for value in epsilon],
        "epsilon_initial": float(epsilon[0]),
        "epsilon_final": float(epsilon[-1]),
        "epsilon_auc": area_under_curve(epsilon),
        "feasible_share_trajectory": [float(value) for value in feasible_share],
        "normalised": bounds is not None,
        "generations": int(trajectory.size),
        "budget_to_target": {
            str(target): budget_to_target(trajectory, target) for target in targets
        },
    }
