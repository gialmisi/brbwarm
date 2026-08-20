"""A tunable three-objective family of problems.

``f_i(x) = h_i(x_1) + lambda * D(x) + epsilon * Q(x)`` over ``x in [0, 1]^n``,
with the exact front ``{(t, 1 - t, (2t - 1)^2)}`` as the IGD reference and an
analytically derived oracle over referential cells.
"""

import numpy as np


class ProblemFamily:
    """An instance of the tunable three-objective family.

    Args:
        n: Number of decision variables.
        k: Number of jointly-constrained key variables.
        lam: Weight of the coupling term ``D(x)``.
        epsilon: Weight of the filler term ``Q(x)``.
    """

    def __init__(self, n: int, k: int, lam: float, epsilon: float) -> None:
        """Build an instance of the family; see the class docstring for the arguments."""
        raise NotImplementedError("Not implemented.")

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the three objectives.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Objective vectors of shape ``(n_points, 3)``.
        """
        raise NotImplementedError("Not implemented.")

    def analytic_front(self, num_points: int) -> np.ndarray:
        """Return the exact Pareto front, the IGD reference set.

        Args:
            num_points: Number of points to sample along the front.

        Returns:
            Objective vectors of shape ``(num_points, 3)``.
        """
        raise NotImplementedError("Not implemented.")

    def analytic_pareto_set(self, num_points: int) -> np.ndarray:
        """Return the exact Pareto set for diagnostics.

        Args:
            num_points: Number of points to sample along the Pareto set.

        Returns:
            Decision vectors of shape ``(num_points, n)``.
        """
        raise NotImplementedError("Not implemented.")
