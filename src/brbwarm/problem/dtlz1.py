"""DTLZ1, taken from DESDEO rather than restated here.

DTLZ1 shares DTLZ2's structure: the same position variables place a solution
along the front, the same distance variables must all sit at
:data:`~brbwarm.problem.dtlz2.DISTANCE_OPTIMUM` to reach it, and so the Pareto
set, the efficient cells and the referential reading are the same. Only the
objectives differ, and they differ in the way that matters here.

Where DTLZ2's distance term is a single bowl, DTLZ1's is multimodal, carrying
``11 ** (n - M + 1)`` local fronts. An optimizer does not simply solve it in a
couple of hundred generations the way it solves DTLZ2 and the two engineering
problems, which is the point of including it: it is the case where a starting
population still has something to be better or worse about at the horizon.
"""

from typing import TYPE_CHECKING

import numpy as np

from brbwarm.problem.dtlz2 import N_OBJECTIVES, DTLZ2Family

if TYPE_CHECKING:  # pragma: no cover - import cost only paid by type checkers
    from desdeo.problem import Problem


class DTLZ1Family(DTLZ2Family):
    """An instance of DTLZ1, read referentially.

    Args:
        n: Number of decision variables, at least ``N_OBJECTIVES``.
        k: Number of key variables a prior may comment on.

    Raises:
        ValueError: If the dimensions are inconsistent.
    """

    def desdeo_problem(self) -> "Problem":
        """Return DESDEO's DTLZ1, built once and reused."""
        if self._problem is None:
            from desdeo.problem.testproblems import dtlz1

            self._problem = dtlz1(n_variables=self.n, n_objectives=N_OBJECTIVES)
        return self._problem

    def bounds(self, num_points: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Return the front's exact ideal and nadir.

        DTLZ1's front is the simplex ``sum(f) = 0.5`` in the positive orthant,
        so each objective runs from zero to a half whatever the sampling.

        Args:
            num_points: Ignored; the values do not depend on sampling.

        Returns:
            The ideal ``(0, 0, 0)`` and the nadir ``(0.5, 0.5, 0.5)``.
        """
        return np.zeros(N_OBJECTIVES), np.full(N_OBJECTIVES, 0.5)
