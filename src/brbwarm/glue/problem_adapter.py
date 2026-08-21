"""Handing a problem to DESDEO.

Each problem knows how to state itself as a DESDEO ``Problem``, the needle by
building expressions, DTLZ2 by asking DESDEO for its own implementation, so
this is the one entry point rather than for problems.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from desdeo.problem import Problem

    from brbwarm.problem.base import ReferentialProblem


def as_desdeo_problem(family: "ReferentialProblem") -> "Problem":
    """Return *family* as a DESDEO ``Problem``.

    Args:
        family: The problem to hand over.

    Returns:
        The DESDEO representation of it.
    """
    return family.desdeo_problem()
