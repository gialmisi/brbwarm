"""DTLZ2, taken from DESDEO rather than restated here.

The problem itself, its evaluation, and its ``g`` term all come from
``desdeo.problem.testproblems.dtlz2``; what this module adds is the referential
reading a prior needs  (which variables are worth commenting on, and which
referential cells are efficient).
"""

from typing import TYPE_CHECKING

import numpy as np

from brbwarm.prior.rules import Referential
from brbwarm.problem.base import Difficulty, ReferentialProblem
from brbwarm.problem.oracle import Cell

if TYPE_CHECKING:  # pragma: no cover - import cost only paid by type checkers
    import polars as pl
    from desdeo.problem import Problem
    from desdeo.problem.evaluator import PolarsEvaluator

# Number of objectives. Fixed, as the rest of the study is three-objective.
N_OBJECTIVES = 3

# Variables that place a solution along the front, rather than moving it toward
# or away from the front. DTLZ2 has ``M - 1`` of them, and they come first.
N_POSITION_VARIABLES = N_OBJECTIVES - 1

# Value every distance variable takes on the Pareto set.
DISTANCE_OPTIMUM = 0.5


class DTLZ2Family(ReferentialProblem):
    """An instance of DTLZ2, read referentially.

    Args:
        n: Number of decision variables, at least ``N_OBJECTIVES``.
        k: Number of key variables a prior may comment on, from
            ``N_POSITION_VARIABLES`` up to *n*.

    Raises:
        ValueError: If the dimensions are inconsistent.
    """

    def __init__(self, n: int, k: int) -> None:
        """Build an instance; see the class docstring for the arguments."""
        if n < N_OBJECTIVES:
            raise ValueError(f"n must be at least {N_OBJECTIVES}, got {n}.")
        if not N_POSITION_VARIABLES <= k <= n:
            raise ValueError(f"k must be in [{N_POSITION_VARIABLES}, {n}], got {k}.")
        self.n = n
        self.k = k
        self._problem: Problem | None = None
        self._evaluator: PolarsEvaluator | None = None

    @classmethod
    def from_cell(cls, cell: Difficulty) -> "DTLZ2Family":
        """Build the instance a factor cell describes.

        DTLZ2 has no coupling or filler weight, so a cell's ``lambda`` and
        ``epsilon`` are read past. They stay in the cell so that every artifact
        path has the same shape whatever problem produced it.

        Args:
            cell: Anything carrying ``n`` and ``k``.

        Returns:
            The corresponding instance.
        """
        return cls(n=cell.n, k=cell.k)

    @property
    def free_variables(self) -> tuple[int, ...]:
        """Return the position variables, which trace the front."""
        return tuple(range(min(N_POSITION_VARIABLES, self.k)))

    def desdeo_problem(self) -> "Problem":
        """Return DESDEO's DTLZ2, built once and reused."""
        if self._problem is None:
            from desdeo.problem.testproblems import dtlz2

            self._problem = dtlz2(n_variables=self.n, n_objectives=N_OBJECTIVES)
        return self._problem

    def _evaluate_frame(self, x: np.ndarray) -> "pl.DataFrame":
        """Evaluate through DESDEO, so the problem is defined in exactly one place."""
        import polars as pl
        from desdeo.problem.evaluator import PolarsEvaluator

        array = np.atleast_2d(np.asarray(x, dtype=float))
        if array.shape[1] != self.n:
            raise ValueError(f"Expected {self.n} variables, got {array.shape[1]}.")
        if self._evaluator is None:
            self._evaluator = PolarsEvaluator(self.desdeo_problem())
        symbols = [f"x_{index + 1}" for index in range(self.n)]
        return self._evaluator.evaluate(pl.DataFrame(array, schema=symbols, orient="row"))

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the three objectives.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Objective vectors of shape ``(n_points, 3)``.
        """
        frame = self._evaluate_frame(x)
        columns = [f"f_{index + 1}" for index in range(N_OBJECTIVES)]
        return np.asarray(frame.select(columns).to_numpy(), dtype=float)

    def distance_to_efficient_set(self, x: np.ndarray) -> np.ndarray:
        """Return DTLZ2's ``g``, which is zero exactly on the Pareto set.

        Read off the problem rather than restated, so it cannot drift from the
        objectives it appears in.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Non-negative values of shape ``(n_points,)``.
        """
        return np.asarray(self._evaluate_frame(x).select("g").to_numpy(), dtype=float).ravel()

    def bounds(self, num_points: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Return the front's exact ideal and nadir.

        The front is the positive octant of the unit sphere, so each objective
        runs from zero to one whatever the sampling.

        Args:
            num_points: Ignored; the values do not depend on sampling.

        Returns:
            The ideal ``(0, 0, 0)`` and the nadir ``(1, 1, 1)``.
        """
        return np.zeros(N_OBJECTIVES), np.ones(N_OBJECTIVES)

    def analytic_pareto_set(self, num_points: int) -> np.ndarray:
        """Return points of the exact Pareto set.

        Every distance variable at `DISTANCE_OPTIMUM`, with the position
        variables swept over a grid.

        Args:
            num_points: Roughly how many points to place; the grid is squared up
                to it, so the count returned is the nearest square at or above.

        Returns:
            Decision vectors of shape ``(side ** 2, n)``.

        Raises:
            ValueError: If *num_points* is not positive.
        """
        if num_points <= 0:
            raise ValueError(f"num_points must be positive, got {num_points}.")
        side = int(np.ceil(np.sqrt(num_points)))
        first, second = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
        points = np.full((side * side, self.n), DISTANCE_OPTIMUM)
        points[:, 0] = first.ravel()
        points[:, 1] = second.ravel()
        return points

    def analytic_front(self, num_points: int) -> np.ndarray:
        """Return the exact Pareto front.

        The image of the Pareto set under the problem's own objectives, so the
        front cannot disagree with what the optimizer is being scored on.

        Args:
            num_points: Roughly how many points to place along the front.

        Returns:
            Objective vectors, all on the unit sphere's positive octant.
        """
        return self.evaluate(self.analytic_pareto_set(num_points))

    def efficient_cells(self) -> tuple[Cell, ...]:
        """Return the truly efficient referential cells.

        Derived rather than searched. A cell is efficient exactly when every
        distance variable it names is medium, since ``0.5`` is that band's
        midpoint and ``g`` vanishes there; the position variables may take any
        band, each choice selecting a different point on the front.

        Returns:
            The efficient cells, in enumeration order.
        """
        free = set(self.free_variables)
        return tuple(
            cell
            for cell in self.all_cells()
            if all(
                value is Referential.MEDIUM for index, value in enumerate(cell) if index not in free
            )
        )
