"""Wrapping the problem family as a DESDEO ``Problem``."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from desdeo.problem import Problem

    from brbwarm.problem.family import ProblemFamily


def as_desdeo_problem(family: ProblemFamily) -> Problem:
    """Wrap a problem family as a DESDEO ``Problem``.

    Args:
        family: The family instance to wrap.

    Returns:
        An equivalent DESDEO problem with variables ``x_1 ... x_n`` bounded to
        ``[0, 1]`` and objectives ``f_1, f_2, f_3``.
    """
    raise NotImplementedError("Not implemented.")
