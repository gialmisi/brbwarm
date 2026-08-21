r"""A tunable three-objective family with an analytically known front.

.. math::

    f_i(x) = h_i(x_1) + \lambda D(x) + \varepsilon Q(x),
    \qquad x \in [0, 1]^n

with :math:`h_1 = x_1`, :math:`h_2 = 1 - x_1`, :math:`h_3 = (2x_1 - 1)^2`.

The variables split into ``k`` *key* variables and ``n - k`` *filler* ones.
Among the key variables ``x_1`` is free and traces the front; ``x_2 ... x_k``
are slaved to it through the coupling term ``D``. The filler variables enter
only through ``Q``, weighted by a small ``epsilon``.

Because ``lambda * D`` and ``epsilon * Q`` are added to *every* objective, a
point with ``D > 0`` is strictly worse in all three than the point sharing its
``x_1`` with ``D = 0``. Both terms are non-negative and vanish together on a
single curve, so the Pareto set is exactly that curve -- the needle -- and the
front is exactly :math:`\{(t, 1-t, (2t-1)^2)\}`, independently of ``lambda``
and ``epsilon``. Those two parameters set how hard the needle is to find, not
where it is.

The coupling is *joint*: each slaved variable must agree with ``x_1`` and
therefore with the others, so the constraint cannot be satisfied one variable
at a time without knowing ``x_1``.
"""

from typing import Protocol, Self

import numpy as np

from brbwarm.prior.rules import Referential
from brbwarm.problem.oracle import Cell, classify, enumerate_cells

# Number of objectives.
N_OBJECTIVES = 3
# Value the filler variables take on the Pareto set.
FILLER_OPTIMUM = 0.5
# Largest value ``Q`` can take, at a filler variable pinned to a bound.
MAX_FILLER_PENALTY = 0.25


class Difficulty(Protocol):
    """The attributes :meth:`ProblemFamily.from_cell` reads off a factor cell.

    Declared as properties rather than plain attributes so that frozen carriers
    satisfy it: a bare annotation demands a settable attribute.
    """

    @property
    def n(self) -> int:
        """Number of decision variables."""

    @property
    def k(self) -> int:
        """Number of key variables."""

    @property
    def lam(self) -> float:
        """Weight of the coupling term."""

    @property
    def epsilon(self) -> float:
        """Weight of the filler term."""


class ProblemFamily:
    """One instance of the family.

    Args:
        n: Number of decision variables.
        k: Number of key variables, at least two and at most *n*. The first is
            free; the remaining ``k - 1`` are slaved to it.
        lam: Weight of the coupling term. Larger values steepen the valley
            around the needle.
        epsilon: Weight of the filler term.

    Raises:
        ValueError: If the dimensions are inconsistent or the weights negative.
    """

    def __init__(self, n: int, k: int, lam: float, epsilon: float) -> None:
        """Build an instance; see the class docstring for the arguments."""
        if k < 2:
            raise ValueError(f"k must be at least 2 for a joint coupling, got {k}.")
        if n < k:
            raise ValueError(f"n must be at least k, got n={n} and k={k}.")
        if lam < 0 or epsilon < 0:
            raise ValueError(f"lam and epsilon must be non-negative, got {lam} and {epsilon}.")
        self.n = n
        self.k = k
        self.lam = lam
        self.epsilon = epsilon

    @classmethod
    def from_cell(cls, cell: Difficulty) -> Self:
        """Build the instance a factor cell describes.

        Args:
            cell: Anything carrying ``n``, ``k``, ``lam``, and ``epsilon``.

        Returns:
            The corresponding instance.
        """
        return cls(n=cell.n, k=cell.k, lam=cell.lam, epsilon=cell.epsilon)

    @property
    def n_filler(self) -> int:
        """Return how many filler variables the instance has."""
        return self.n - self.k

    @property
    def key_variables(self) -> tuple[int, ...]:
        """Return the indices of the key variables."""
        return tuple(range(self.k))

    @property
    def slaved_variables(self) -> tuple[int, ...]:
        """Return the indices of the key variables slaved to ``x_1``."""
        return tuple(range(1, self.k))

    def _as_matrix(self, x: np.ndarray) -> np.ndarray:
        """Return *x* as a ``(n_points, n)`` array, validating its width."""
        array = np.atleast_2d(np.asarray(x, dtype=float))
        if array.shape[1] != self.n:
            raise ValueError(f"Expected {self.n} variables, got {array.shape[1]}.")
        return array

    def coupling(self, x: np.ndarray) -> np.ndarray:
        """Return ``D(x)``, the joint coupling of the slaved variables to ``x_1``.

        Mean squared deviation from ``x_1``, so the weight ``lam`` means the
        same thing at any ``k``.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Non-negative values of shape ``(n_points,)``, zero exactly on the
            diagonal ``x_2 = ... = x_k = x_1``.
        """
        array = self._as_matrix(x)
        deviations = array[:, 1 : self.k] - array[:, [0]]
        return np.mean(deviations**2, axis=1)

    def filler(self, x: np.ndarray) -> np.ndarray:
        """Return ``Q(x)``, the penalty on the filler variables.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Non-negative values of shape ``(n_points,)``, zero when every
            filler variable sits at :data:`FILLER_OPTIMUM`, and identically
            zero when the instance has no filler variables.
        """
        array = self._as_matrix(x)
        if self.n_filler == 0:
            return np.zeros(array.shape[0])
        return np.mean((array[:, self.k :] - FILLER_OPTIMUM) ** 2, axis=1)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the three objectives.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Objective vectors of shape ``(n_points, 3)``, to be minimised.
        """
        array = self._as_matrix(x)
        first = array[:, 0]
        shared = self.lam * self.coupling(array) + self.epsilon * self.filler(array)
        return np.stack(
            [first + shared, 1.0 - first + shared, (2.0 * first - 1.0) ** 2 + shared], axis=1
        )

    def analytic_front(self, num_points: int) -> np.ndarray:
        """Return the exact Pareto front, the reference set for IGD.

        Args:
            num_points: How many points to place along the front.

        Returns:
            Objective vectors of shape ``(num_points, 3)``.

        Raises:
            ValueError: If *num_points* is not positive.
        """
        if num_points <= 0:
            raise ValueError(f"num_points must be positive, got {num_points}.")
        t = np.linspace(0.0, 1.0, num_points)
        return np.stack([t, 1.0 - t, (2.0 * t - 1.0) ** 2], axis=1)

    def analytic_pareto_set(self, num_points: int) -> np.ndarray:
        """Return the exact Pareto set -- the needle.

        The diagonal ``x_2 = ... = x_k = x_1`` with every filler variable at
        :data:`FILLER_OPTIMUM`.

        Args:
            num_points: How many points to place along the needle.

        Returns:
            Decision vectors of shape ``(num_points, n)``.

        Raises:
            ValueError: If *num_points* is not positive.
        """
        if num_points <= 0:
            raise ValueError(f"num_points must be positive, got {num_points}.")
        t = np.linspace(0.0, 1.0, num_points)
        points = np.full((num_points, self.n), FILLER_OPTIMUM)
        points[:, : self.k] = t[:, None]
        return points

    def cell_representative(self, cell: Cell) -> np.ndarray:
        """Return the decision vector standing for a referential cell.

        Each key variable sits at the midpoint of its band; filler variables sit
        at their optimum, so a cell is judged on its key variables alone.

        Args:
            cell: A referential pattern over the ``k`` key variables.

        Returns:
            A decision vector of shape ``(n,)``.

        Raises:
            ValueError: If *cell* does not cover exactly the key variables.
        """
        if len(cell) != self.k:
            raise ValueError(f"Expected a pattern over {self.k} key variables, got {len(cell)}.")
        point = np.full(self.n, FILLER_OPTIMUM)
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

        The ground truth any prior's consequents are scored against, expressed
        in the same vocabulary a belief rule uses.

        Args:
            cell: A referential pattern over the ``k`` key variables.

        Returns:
            One referential value per objective.
        """
        return tuple(classify(self.cell_to_true_objectives(cell)))

    def efficient_cells(self) -> tuple[Cell, ...]:
        """Return the truly efficient referential cells.

        Derived rather than searched. A cell whose key variables do not all
        share a band has ``D > 0`` at its representative point, so it is
        strictly dominated by the diagonal cell of the same band, which shares
        its ``x_1`` and has ``D = 0``. Only the three diagonal cells survive,
        whatever ``k``, ``lambda``, and ``epsilon`` are.

        Returns:
            The diagonal cells, one per referential value.
        """
        return tuple((value,) * self.k for value in Referential)

    def all_cells(self) -> tuple[Cell, ...]:
        """Return every referential cell over the key variables."""
        return enumerate_cells(self.k)
