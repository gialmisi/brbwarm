"""The problems a sweep can run against, by name.

A single family today. The registry exists so that adding a second one is a new
entry rather than a change to the workflow, the command line, or the artifact
layout, and so that results carry the name of the problem that produced them,
which a stored path otherwise cannot say.
"""

from collections.abc import Callable
from functools import partial

from brbwarm.problem.base import Difficulty, ReferentialProblem
from brbwarm.problem.boxed import BoxedProblem
from brbwarm.problem.dtlz2 import DTLZ2Family
from brbwarm.problem.family import ProblemFamily

# Name of the tunable three-objective family with an analytically known front.
NEEDLE = "needle"

# Name of DESDEO's DTLZ2, read referentially.
DTLZ2 = "dtlz2"

# Name of DESDEO's vehicle crashworthiness problem, read referentially. Five
# member thicknesses in millimetres against mass, acceleration and intrusion.
CRASHWORTHINESS = "crashworthiness"


def _crashworthiness() -> "Problem":  # noqa: F821
    """Return DESDEO's vehicle crashworthiness problem, imported on demand."""
    from desdeo.problem.testproblems import vehicle_crashworthiness

    return vehicle_crashworthiness()


# Name of DESDEO's rocket injector design problem, read referentially. Four
# design parameters against three maximum temperatures.
ROCKET = "rocket"


def _rocket() -> "Problem":  # noqa: F821
    """Return DESDEO's rocket injector design problem, imported on demand."""
    from desdeo.problem.testproblems import rocket_injector_design

    return rocket_injector_design()


PROBLEMS: dict[str, Callable[[Difficulty], ReferentialProblem]] = {
    NEEDLE: ProblemFamily.from_cell,
    DTLZ2: DTLZ2Family.from_cell,
    CRASHWORTHINESS: partial(BoxedProblem.from_cell, CRASHWORTHINESS, _crashworthiness),
    ROCKET: partial(BoxedProblem.from_cell, ROCKET, _rocket),
}


def available_problems() -> tuple[str, ...]:
    """Return every problem name a sweep may ask for, sorted."""
    return tuple(sorted(PROBLEMS))


def family_for(problem: str, cell: Difficulty) -> ReferentialProblem:
    """Build the problem *name* describes at the difficulty *cell* fixes.

    Args:
        problem: A name from :func:`available_problems`.
        cell: The factor cell fixing the difficulty parameters.

    Returns:
        The problem instance.

    Raises:
        ValueError: If no problem goes by that name.
    """
    if problem not in PROBLEMS:
        raise ValueError(f"Unknown problem {problem!r}; expected one of {available_problems()}.")
    return PROBLEMS[problem](cell)
