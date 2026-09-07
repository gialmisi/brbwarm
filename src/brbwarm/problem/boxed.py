"""Real engineering problems, read on the unit cube.

Everything in the study speaks about designs on ``[0, 1]^n``: the engineer's
levels are thirds of the unit interval, and the walk moves on the cube. An
engineering problem states its variables in its own units instead, five
thicknesses in millimetres between one and three, say. This module maps
between the two so that a level means the same thing whatever the problem
measures.

The map is affine and per variable. It is expressed to DESDEO as extra
functions, one per variable, so the objective and constraint expressions are
used exactly as DESDEO states them. Rewriting those expressions to fold the
map in would work too, but it would mean editing strings that belong to
another repository, and a silent slip there would look like a modelling
result rather than a bug.

A real problem has no analytic front. Its front comes from
:mod:`brbwarm.problem.reference`, approximated once and stored, and everything
downstream reads that file.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import polars as pl
    from desdeo.problem import Problem
    from desdeo.problem.evaluator import PolarsEvaluator

# A boxed problem carries its own objective count and needs at least two.
MIN_OBJECTIVES = 2

# Where a unit-cube variable starts when DESDEO asks for an initial value.
NEUTRAL_VALUE = 0.5


class BoxedProblem:
    """A DESDEO problem with box-bounded real variables, read on the unit cube.

    Args:
        name: The problem's registered name, used to find its stored front.
        builder: Callable returning the DESDEO problem in its own units.
        front_directory: Where stored fronts are kept. Defaults to the one
            `brbwarm.problem.reference` names, read when the front is
            asked for rather than now.

    Attributes:
        n: Number of decision variables.
        n_objectives: Number of objectives, every one minimised here.

    Raises:
        ValueError: If the problem has fewer than two objectives, or any
            variable is unbounded.
    """

    def __init__(
        self,
        name: str,
        builder: Callable[[], "Problem"],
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
        self._lower = np.array([v.lowerbound for v in original.variables], dtype=float)
        self._upper = np.array([v.upperbound for v in original.variables], dtype=float)
        if np.any(self._upper <= self._lower):
            raise ValueError(f"{name} has a variable whose bounds do not increase.")

        self._front_directory = front_directory
        self._problem: Problem | None = None
        self._evaluator: PolarsEvaluator | None = None

    @property
    def instance_key(self) -> str:
        """Return what names this instance's stored front: the dimension."""
        return f"n{self.n}"

    @property
    def constrained(self) -> bool:
        """Return whether the problem states any constraint."""
        return bool(self._original.constraints)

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

        The objectives and constraints are DESDEO's own, untouched. Each
        original variable becomes an extra function of a unit-cube variable,
        so the expressions find the symbols they already refer to.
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
                    "engineer's levels mean the same thing here as elsewhere."
                ),
                variables=variables,
                # The unit-cube definitions come first: a problem's own extra
                # functions may refer to its variables, and the evaluator reads
                # these in order, so a definition placed after its use is not
                # found at all.
                constants=self._original.constants,
                extra_funcs=extras + list(self._original.extra_funcs or []),
                objectives=self._original.objectives,
                constraints=self._original.constraints,
            )
        return self._problem

    def _evaluated(self, x: np.ndarray) -> tuple[np.ndarray, "pl.DataFrame"]:
        """Return *x* as a 2-D array and DESDEO's evaluation of it."""
        import polars as pl
        from desdeo.problem.evaluator import PolarsEvaluator

        array = np.atleast_2d(np.asarray(x, dtype=float))
        if array.shape[1] != self.n:
            raise ValueError(f"Expected {self.n} variables, got {array.shape[1]}.")
        if self._evaluator is None:
            self._evaluator = PolarsEvaluator(self.desdeo_problem())
        symbols = [f"u_{index + 1}" for index in range(self.n)]
        return array, self._evaluator.evaluate(pl.DataFrame(array, schema=symbols, orient="row"))

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the objectives at unit-cube points, every one to be minimised.

        Args:
            x: Decision vectors of shape ``(n_points, n)`` or ``(n,)``.

        Returns:
            Objective vectors of shape ``(n_points, n_objectives)``.

        Raises:
            ValueError: If the points do not have ``n`` components.
        """
        _, frame = self._evaluated(x)
        columns = [objective.symbol for objective in self._original.objectives]
        objectives = np.asarray(frame.select(columns).to_numpy(), dtype=float)
        # DESDEO states an objective as given and minimises its negation when
        # it is to be maximised; the study minimises everything.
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
        array = np.atleast_2d(np.asarray(x, dtype=float))
        if array.shape[1] != self.n:
            raise ValueError(f"Expected {self.n} variables, got {array.shape[1]}.")
        if not self.constrained:
            return np.zeros(len(array))
        _, frame = self._evaluated(array)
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

    def _stored_front(self) -> np.ndarray:
        """Return every point of the stored reference front.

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
                f"No reference front for {self.name} at {path}. Generate it first "
                "with `brbwarm reference-front`."
            )
        return reference.load_reference_front(path).objectives

    def front(self, num_points: int | None = None) -> np.ndarray:
        """Return the stored reference front, which stands in for an exact one.

        Args:
            num_points: How many points are wanted, or ``None`` for all. The
                stored front is returned whole when it holds no more than
                this, and evenly subsampled when it holds more, so that asking
                for fewer points narrows the reference set rather than
                resampling it.

        Returns:
            Objective vectors of shape ``(n_points, n_objectives)``. The
            extremes may be absent when narrowed; use :meth:`bounds` for those.

        Raises:
            FileNotFoundError: If the front has not been generated yet.
        """
        objectives = self._stored_front()
        if num_points is None or len(objectives) <= num_points:
            return objectives
        picks = np.linspace(0, len(objectives) - 1, num_points).round().astype(int)
        return objectives[np.unique(picks)]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the ideal and nadir of the whole stored front.

        The extremes are a property of the front, not of how much of it a
        measurement looks at, so they come from every stored point.

        Returns:
            The ideal and the nadir, one component per objective.
        """
        front = self._stored_front()
        return front.min(axis=0), front.max(axis=0)
