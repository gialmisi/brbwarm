"""Real engineering problems, read on the unit cube.

The referential vocabulary is defined on ``[0, 1]``: a band is low, medium or
high between zero and one, and a cell's representative sits at band midpoints.
An engineering problem states its variables in their own units instead, five
thicknesses in millimetres between one and three, say. This module maps between
the two so that a prior written in the shared vocabulary means the same thing
whatever the problem measures.

The map is affine and per variable. It is expressed to DESDEO as extra
functions, one per variable, so the objective expressions are used exactly as
DESDEO states them. Rewriting those expressions to fold the map in would work
too, but it would mean editing strings that belong to another repository, and a
silent slip there would look like a modelling result rather than a bug.

Unlike the needle, a real problem has no analytic front and no analytic Pareto
set. Its front comes from :mod:`brbwarm.problem.reference`, approximated once
and stored, and everything downstream reads that file.

The stored front is named by the inherited instance key, which records the
dimension and not ``k``. That is deliberate. A real problem's objectives are
fixed, so its front is what it is however many variables a prior is permitted
to comment on. Naming ``k`` in the key would ask for the same front to be
approximated once per value of it, at hours each, and would invite the copies
to drift apart.
"""

from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from brbwarm.problem.base import NEUTRAL_VALUE, Difficulty, ReferentialProblem
from brbwarm.problem.oracle import Cell

if TYPE_CHECKING:
    from desdeo.problem import Problem
    from desdeo.problem.evaluator import PolarsEvaluator

# The objective count the analytic families use, and the default elsewhere. A
# boxed problem carries its own count and needs at least two.
N_OBJECTIVES = 3
MIN_OBJECTIVES = 2


class BoxedProblem(ReferentialProblem):
    """A DESDEO problem with box-bounded real variables, read referentially.

    Args:
        name: The problem's registered name, used to find its stored front.
        builder: Callable returning the DESDEO problem in its own units.
        k: Number of key variables a prior may comment on, at most *n*.
        front_directory: Where stored fronts are kept. Defaults to the one
            `brbwarm.problem.reference` names, read when the front is
            asked for rather than now.

    Raises:
        ValueError: If the problem is not three-objective, if any variable is
            unbounded, or if *k* exceeds the number of variables.
    """

    def __init__(
        self,
        name: str,
        builder: Callable[[], "Problem"],
        k: int,
        front_directory: "Path | None" = None,
    ) -> None:
        """Build an instance; see the class docstring for the arguments."""
        self.name = name
        self._builder = builder
        original = builder()

        if len(original.objectives) < MIN_OBJECTIVES:
            raise ValueError(
                f"{name} has {len(original.objectives)} objectives, expected at least {MIN_OBJECTIVES}."
            )
        self.n_objectives = len(original.objectives)
        for variable in original.variables:
            if variable.lowerbound is None or variable.upperbound is None:
                raise ValueError(f"{name} variable {variable.symbol!r} is unbounded.")

        self._original = original
        self.n = len(original.variables)
        if not 1 <= k <= self.n:
            raise ValueError(f"k must be in [1, {self.n}], got {k}.")
        self.k = k

        self._lower = np.array([v.lowerbound for v in original.variables], dtype=float)
        self._upper = np.array([v.upperbound for v in original.variables], dtype=float)
        if np.any(self._upper <= self._lower):
            raise ValueError(f"{name} has a variable whose bounds do not increase.")

        self._front_directory = front_directory
        self._problem: Problem | None = None
        self._evaluator: PolarsEvaluator | None = None

    @classmethod
    def from_cell(
        cls, name: str, builder: Callable[[], "Problem"], cell: Difficulty
    ) -> "BoxedProblem":
        """Build the instance a factor cell describes.

        A real problem fixes its own dimension, so a cell's ``n`` is checked
        rather than obeyed: a sweep that asks for a width the problem does not
        have is a configuration mistake, not something to silently reinterpret.
        Coupling and filler weight are read past, as they describe the needle.

        Args:
            name: The problem's registered name.
            builder: Callable returning the DESDEO problem.
            cell: Anything carrying ``n`` and ``k``.

        Returns:
            The corresponding instance.

        Raises:
            ValueError: If the cell's ``n`` is not the problem's own.
        """
        instance = cls(name=name, builder=builder, k=cell.k)
        if cell.n != instance.n:
            raise ValueError(f"{name} has {instance.n} variables, but the cell asks for {cell.n}.")
        return instance

    def to_units(self, x: np.ndarray) -> np.ndarray:
        """Map decision vectors from the unit cube into the problem's own units.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``, each
                component in ``[0, 1]``.

        Returns:
            The same points in the problem's units, shape ``(n_points, n)``.
        """
        array = np.atleast_2d(np.asarray(x, dtype=float))
        return self._lower + array * (self._upper - self._lower)

    def from_units(self, x: np.ndarray) -> np.ndarray:
        """Map decision vectors from the problem's units onto the unit cube.

        The inverse of :meth:`to_units`.

        Args:
            x: Decision vectors in the problem's units.

        Returns:
            The same points on the unit cube.
        """
        array = np.atleast_2d(np.asarray(x, dtype=float))
        return (array - self._lower) / (self._upper - self._lower)

    def desdeo_problem(self) -> "Problem":
        """Return the problem restated on the unit cube, built once and reused.

        The objectives are DESDEO's own, untouched. Each original variable
        becomes an extra function of a unit-cube variable, so the expressions
        find the symbols they already refer to.
        """
        if self._problem is None:
            from desdeo.problem import (
                ExtraFunction,
                Problem,
                Variable,
                VariableTypeEnum,
            )

            variables = [
                Variable(
                    name=f"u_{index + 1}",
                    symbol=f"u_{index + 1}",
                    variable_type=VariableTypeEnum.real,
                    lowerbound=0.0,
                    upperbound=1.0,
                    initial_value=NEUTRAL_VALUE,
                )
                for index in range(self.n)
            ]
            extras = [
                ExtraFunction(
                    name=variable.symbol,
                    symbol=variable.symbol,
                    func=f"{self._lower[index]} + {self._upper[index] - self._lower[index]}"
                    f" * u_{index + 1}",
                )
                for index, variable in enumerate(self._original.variables)
            ]
            self._problem = Problem(
                name=f"{self._original.name} (unit cube)",
                description=(
                    f"{self._original.description} Restated on the unit cube so that the "
                    "referential vocabulary means the same thing here as elsewhere."
                ),
                variables=variables,
                # The unit-cube definitions come first: a problem's own extra
                # functions may refer to its variables, and the evaluator reads
                # these in order, so a definition placed after its use is not
                # found at all.
                constants=self._original.constants,
                extra_funcs=extras + list(self._original.extra_funcs or []),
                objectives=self._original.objectives,
                # Constraints come across untouched, for the same reason the
                # objectives do: they refer to the original variable symbols,
                # and those exist here as extra functions of the unit cube.
                constraints=self._original.constraints,
            )
        return self._problem

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the three objectives at unit-cube points.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Objective vectors of shape ``(n_points, 3)``, to be minimised.

        Raises:
            ValueError: If the points do not have ``n`` components.
        """
        import polars as pl
        from desdeo.problem.evaluator import PolarsEvaluator

        array = np.atleast_2d(np.asarray(x, dtype=float))
        if array.shape[1] != self.n:
            raise ValueError(f"Expected {self.n} variables, got {array.shape[1]}.")
        if self._evaluator is None:
            self._evaluator = PolarsEvaluator(self.desdeo_problem())

        symbols = [f"u_{index + 1}" for index in range(self.n)]
        frame = self._evaluator.evaluate(pl.DataFrame(array, schema=symbols, orient="row"))
        columns = [objective.symbol for objective in self._original.objectives]
        objectives = np.asarray(frame.select(columns).to_numpy(), dtype=float)

        # DESDEO states a maximised objective as its negation under `_min`, so
        # ask for that where it exists rather than assuming every objective is
        # already stated the way the study minimises.
        for index, objective in enumerate(self._original.objectives):
            if objective.maximize:
                objectives[:, index] = -objectives[:, index]
        return objectives

    def violations(self, x: np.ndarray) -> np.ndarray:
        """Return each point's total constraint violation, zero where feasible.

        Follows DESDEO's convention that a positive constraint value means the
        constraint is broken, so the violation is the positive part summed over
        constraints.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Violations of shape ``(n_points,)``. All zero for a problem stated
            without constraints, which keeps callers free of a special case.
        """
        import polars as pl
        from desdeo.problem.evaluator import PolarsEvaluator

        array = np.atleast_2d(np.asarray(x, dtype=float))
        if array.shape[1] != self.n:
            raise ValueError(f"Expected {self.n} variables, got {array.shape[1]}.")
        if not self._original.constraints:
            return np.zeros(len(array))
        if self._evaluator is None:
            self._evaluator = PolarsEvaluator(self.desdeo_problem())

        symbols = [f"u_{index + 1}" for index in range(self.n)]
        frame = self._evaluator.evaluate(pl.DataFrame(array, schema=symbols, orient="row"))
        columns = [constraint.symbol for constraint in self._original.constraints]
        values = np.asarray(frame.select(columns).to_numpy(), dtype=float)
        return np.maximum(0.0, values).sum(axis=1)

    def feasible(self, x: np.ndarray) -> np.ndarray:
        """Return which points break no constraint.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            A boolean array of shape ``(n_points,)``.
        """
        return self.violations(x) == 0.0

    @cached_property
    def _cell_objectives(self) -> np.ndarray:
        """Return the objective vector of every cell's representative."""
        cells = self.all_cells()
        points = np.vstack([self.cell_representative(cell) for cell in cells])
        return self.evaluate(points)

    def efficient_cells(self) -> tuple[Cell, ...]:
        """Return the cells whose representatives are mutually non-dominated.

        A real problem has no analytic efficient set, so a cell is judged the
        same way the study judges any candidate: by whether the point standing
        for it is dominated by the point standing for another cell.

        Returns:
            The non-dominated cells, in enumeration order.
        """
        objectives = self._cell_objectives
        cells = self.all_cells()

        efficient = []
        for index in range(len(cells)):
            others = np.delete(objectives, index, axis=0)
            dominated = np.any(
                np.all(others <= objectives[index], axis=1)
                & np.any(others < objectives[index], axis=1)
            )
            if not dominated:
                efficient.append(cells[index])
        return tuple(efficient)

    def _stored_front(self) -> np.ndarray:
        """Return every point of the stored reference front.

        Returns:
            Objective vectors of shape ``(n_points, 3)``.

        Raises:
            FileNotFoundError: If the front has not been generated yet.
        """
        from brbwarm.problem import reference

        # Read the module attribute now rather than binding the default when
        # this module was imported, so the directory can be pointed elsewhere.
        directory = self._front_directory or reference.DEFAULT_DIRECTORY
        path = reference.front_path(self.name, self.instance_key, directory)
        if not path.exists():
            raise FileNotFoundError(
                f"No reference front for {self.name} at {path}. Generate it first; "
                "see brbwarm.problem.reference."
            )
        return reference.load_reference_front(path).objectives

    def bounds(self, num_points: int = 500) -> tuple[np.ndarray, np.ndarray]:
        """Return the ideal and nadir of the whole stored front.

        Args:
            num_points: Ignored. The extremes are a property of the front, not
                of how much of it a measurement looks at.

        Returns:
            The ideal and the nadir.
        """
        front = self._stored_front()
        return front.min(axis=0), front.max(axis=0)

    def analytic_front(self, num_points: int) -> np.ndarray:
        """Return the stored reference front, which stands in for an exact one.

        Args:
            num_points: How many points are wanted. The stored front is
                returned whole when it holds no more than this, and evenly
                subsampled when it holds more, so that asking for fewer points
                narrows the reference set rather than resampling it.

        Returns:
            Objective vectors of shape ``(n_points, 3)``. The extremes may be
            absent when narrowed; use :meth:`bounds` for those.

        Raises:
            FileNotFoundError: If the front has not been generated yet.
        """
        objectives = self._stored_front()
        if len(objectives) <= num_points:
            return objectives
        picks = np.linspace(0, len(objectives) - 1, num_points).round().astype(int)
        return objectives[np.unique(picks)]

    def analytic_pareto_set(self, num_points: int) -> np.ndarray:
        """Not available: a real problem has no analytic Pareto set.

        The stored front holds objective vectors, not the decision vectors that
        produced them, so there is nothing here to return. Anything needing
        points near the efficient set should use the efficient cells instead.

        Args:
            num_points: Ignored.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            f"{self.name} has no analytic Pareto set; use efficient_cells() instead."
        )

    def distance_to_efficient_set(self, x: np.ndarray) -> np.ndarray:
        """Return how far each point lies from the nearest efficient cell.

        A real problem has no closed form for this. The efficient cells are the
        only description of the efficient set available, so distance is measured
        to the nearest of their representatives, in the unit cube where every
        variable counts the same.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Non-negative values of shape ``(n_points,)``.
        """
        array = np.atleast_2d(np.asarray(x, dtype=float))
        representatives = np.vstack(
            [self.cell_representative(cell) for cell in self.efficient_cells()]
        )
        gaps = array[:, None, :] - representatives[None, :, :]
        return np.sqrt((gaps**2).sum(axis=2)).min(axis=1)
