"""What every problem must provide for a prior to be written about it.

A prior speaks in referential cells (patterns like "these key variables are
all low") and is scored against the cells that are truly efficient. Any
problem the study runs on therefore has to answer three questions beyond
being just evaluable: which variables a decision maker could usefully comment on,
which referential cells are efficient, and where the front is.

The parts that follow from those answers are implemented once here.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Protocol

import numpy as np

from brbwarm.prior.rules import Referential
from brbwarm.problem.oracle import Cell, classify, enumerate_cells

if TYPE_CHECKING:
    from desdeo.problem import Problem

# Value a variable takes when a cell says nothing about it. The midpoint of the
# unit interval, and of the middle referential band.
NEUTRAL_VALUE = 0.5


class Difficulty(Protocol):
    """The attributes a problem constructor reads off a factor cell.

    Declared as properties rather than plain attributes so that frozen carriers
    satisfy it: a bare annotation demands a settable attribute. A problem is
    free to read past the ones that do not apply to it (e.g., DTLZ2 has no coupling
    or filler weight) since the cell keeps a single shape whatever produced it.
    """

    @property
    def n(self) -> int:
        """Number of decision variables."""

    @property
    def k(self) -> int:
        """Number of key variables."""

    @property
    def lam(self) -> float:
        """Weight of the coupling term, where the problem has one."""

    @property
    def epsilon(self) -> float:
        """Weight of the filler term, where the problem has one."""


class ReferentialProblem(ABC):
    """A problem a referential prior can be written about and scored against."""

    n: int
    """Number of decision variables."""

    k: int
    """Number of key variables, the ones a prior may comment on."""

    @property
    def free_variables(self) -> tuple[int, ...]:
        """Return the key variables that place a solution along the front.

        Fixing them selects a trade-off rather than moving toward or away from
        the front, so a prior silent about them says only that a region is near
        the efficient set, not where on it. Because they carry that much, a prior
        is always made to comment on them first.
        """
        return ()

    @property
    def key_variables(self) -> tuple[int, ...]:
        """Return the indices of the key variables."""
        return tuple(range(self.k))

    @property
    def slaved_variables(self) -> tuple[int, ...]:
        """Return the key variables that are not free."""
        free = set(self.free_variables)
        return tuple(index for index in self.key_variables if index not in free)

    @abstractmethod
    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the objectives.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Objective vectors of shape ``(n_points, 3)``, to be minimised.
        """

    @abstractmethod
    def analytic_front(self, num_points: int) -> np.ndarray:
        """Return the exact Pareto front, the reference set for IGD.

        Args:
            num_points: Roughly how many points to place along the front.

        Returns:
            Objective vectors.
        """

    @abstractmethod
    def analytic_pareto_set(self, num_points: int) -> np.ndarray:
        """Return the exact Pareto set.

        Args:
            num_points: Roughly how many points to place along it.

        Returns:
            Decision vectors.
        """

    @abstractmethod
    def efficient_cells(self) -> tuple[Cell, ...]:
        """Return the referential cells that are truly efficient.

        Derived from the problem rather than searched for, since this is the
        ground truth every prior is scored against.
        """

    @abstractmethod
    def distance_to_efficient_set(self, x: np.ndarray) -> np.ndarray:
        """Return how far each point sits from the efficient set.

        Zero exactly on it. This is what a prior is trying to help the optimizer
        satisfy, and what makes an initial population's quality visible before
        anything has evolved.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Non-negative values of shape ``(n_points,)``.
        """

    @abstractmethod
    def desdeo_problem(self) -> "Problem":
        """Return this problem as a DESDEO ``Problem``."""

    @property
    def instance_key(self) -> str:
        """Return what distinguishes this instance from others of the problem.

        Used to name a cached reference front, which is only valid for the
        instance it was built from. The default names the dimension, which is
        all that varies for a problem whose objectives are fixed. One whose
        objectives depend on more (the needle's coupling weight changes what
        the front is reached from, though not where it is) should say so.
        """
        return f"n{self.n}"

    def bounds(self, num_points: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Return the ideal and nadir of the front, one component per objective.

        Args:
            num_points: How many points to place along the front when deriving
                them.

        Returns:
            The ideal and the nadir.
        """
        front = self.analytic_front(num_points)
        return front.min(axis=0), front.max(axis=0)

    def all_cells(self) -> tuple[Cell, ...]:
        """Return every referential cell over the key variables."""
        return enumerate_cells(self.k)

    def cell_representative(self, cell: Cell) -> np.ndarray:
        """Return the decision vector standing for a referential cell.

        Each key variable sits at the midpoint of its band; everything else at
        :data:`NEUTRAL_VALUE`, so a cell is judged on its key variables alone.

        Args:
            cell: A referential pattern over the ``k`` key variables.

        Returns:
            A decision vector of shape ``(n,)``.

        Raises:
            ValueError: If *cell* does not cover exactly the key variables.
        """
        if len(cell) != self.k:
            raise ValueError(f"Expected a pattern over {self.k} key variables, got {len(cell)}.")
        point = np.full(self.n, NEUTRAL_VALUE)
        point[: self.k] = [value.midpoint for value in cell]
        return point

    def cell_to_true_objectives(self, cell: Cell) -> np.ndarray:
        """Return the objective vector a referential cell truly maps to.

        Args:
            cell: A referential pattern over the ``k`` key variables.

        Returns:
            An objective vector of shape ``(3,)``.
        """
        return self.evaluate(self.cell_representative(cell))[0]

    def cell_to_true_tuple(self, cell: Cell) -> tuple[Referential, ...]:
        """Return the referential objective tuple a cell truly maps to.

        The ground truth a prior's consequents are scored against, expressed in
        the same vocabulary a belief rule uses.

        A cell representative need not lie on the front, so a value can fall
        outside the range. Those clamp to the nearest band, which reads as being
        at least as bad as anything the front holds.

        Args:
            cell: A referential pattern over the ``k`` key variables.

        Returns:
            One referential value per objective.
        """
        lower, upper = self.bounds()
        span = np.where(upper > lower, upper - lower, 1.0)
        normalised = (self.cell_to_true_objectives(cell) - lower) / span
        return tuple(classify(normalised))
