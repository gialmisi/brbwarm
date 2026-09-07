"""Handing a problem to DESDEO.

A boxed problem knows how to state itself as a DESDEO ``Problem`` on the unit
cube; this is the one entry point the optimizer side uses for it.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from desdeo.problem import Problem

    from brbwarm.problem.boxed import BoxedProblem


def as_desdeo_problem(problem: "BoxedProblem") -> "Problem":
    """Return *problem* as a DESDEO ``Problem``.

    Args:
        problem: The problem to hand over.

    Returns:
        The DESDEO representation of it.
    """
    return problem.desdeo_problem()
