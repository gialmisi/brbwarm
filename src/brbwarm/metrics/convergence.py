"""Convergence metrics against the analytic front.

IGD and hypervolume come from ``desdeo.tools.indicators_unary``; what this module
adds are the head-start-sensitive scalars, without which the effect disappears
once both arms converge.
"""

import numpy as np


def igd_trajectory(run_record: object, reference_front: np.ndarray) -> np.ndarray:
    """Return IGD per generation.

    Args:
        run_record: The per-generation run record.
        reference_front: The analytic front, shape ``(num_points, 3)``.

    Returns:
        Array of shape ``(n_generations,)``.
    """
    raise NotImplementedError("Not implemented.")


def budget_to_target(trajectory: np.ndarray, target: float) -> int | None:
    """Return the first generation at which a trajectory reaches the target.

    Args:
        trajectory: IGD per generation.
        target: The target IGD.

    Returns:
        The generation index, or ``None`` if the target is never reached.
    """
    raise NotImplementedError("Not implemented.")


def area_under_curve(trajectory: np.ndarray) -> float:
    """Return the area under an IGD-vs-generation curve.

    Args:
        trajectory: IGD per generation.

    Returns:
        The (trapezoidal) area.
    """
    raise NotImplementedError("Not implemented.")
