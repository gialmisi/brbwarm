"""The problems a sweep can run against, by name.

A single family today. The registry exists so that adding a second one is a new
entry rather than a change to the workflow, the command line, or the artifact
layout, and so that results carry the name of the problem that produced them,
which a stored path otherwise cannot say.
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from brbwarm.problem.base import Difficulty, ReferentialProblem
from brbwarm.problem.boxed import BoxedProblem
from brbwarm.problem.dtlz1 import DTLZ1Family
from brbwarm.problem.dtlz2 import DTLZ2Family
from brbwarm.problem.family import ProblemFamily

if TYPE_CHECKING:
    from desdeo.problem import Problem

# Name of the tunable three-objective family with an analytically known front.
NEEDLE = "needle"

# Name of DESDEO's DTLZ2, read referentially.
DTLZ2 = "dtlz2"

# Name of DESDEO's DTLZ1, which shares DTLZ2's structure but is multimodal, so
# an optimizer does not simply solve it within the budget.
DTLZ1 = "dtlz1"

# Name of DESDEO's vehicle crashworthiness problem, read referentially. Five
# member thicknesses in millimetres against mass, acceleration and intrusion.
CRASHWORTHINESS = "crashworthiness"


def _crashworthiness() -> "Problem":
    """Return DESDEO's vehicle crashworthiness problem, imported on demand."""
    from desdeo.problem.testproblems import vehicle_crashworthiness

    return vehicle_crashworthiness()


# Name of DESDEO's rocket injector design problem, read referentially. Four
# design parameters against three maximum temperatures.
ROCKET = "rocket"


def _rocket() -> "Problem":
    """Return DESDEO's rocket injector design problem, imported on demand."""
    from desdeo.problem.testproblems import rocket_injector_design

    return rocket_injector_design()


# Name of DESDEO's car side impact problem, read referentially. Seven member
# thicknesses and dimensions against weight and two occupant safety measures.
# The widest real problem available, which is why it is here: the two others
# have four and five variables, and how a prior fares as the decision space
# grows is otherwise unmeasurable.
CARSIDE = "carside"


def _carside() -> "Problem":
    """Return DESDEO's car side impact problem at three objectives.

    Its ten constraints are dropped. That is what the RE suite's own ``re41``
    does with this same problem, so the unconstrained reading is the
    conventional one rather than a convenience taken here; the referential
    machinery has nowhere to put a constraint in any case.
    """
    from desdeo.problem.testproblems import car_side_impact

    return car_side_impact(three_obj=True).model_copy(update={"constraints": None})


# The same car side impact problem with its constraints kept. A separate entry
# rather than a flag: it has a different front and different measurements, so it
# must file them under a different name. Keeping both is the point, since the
# pair is what shows how much the constraints change.
CARSIDE_CONSTRAINED = "carsidec"


def _carside_constrained() -> "Problem":
    """Return DESDEO's car side impact problem with its ten constraints."""
    from desdeo.problem.testproblems import car_side_impact

    return car_side_impact(three_obj=True)


# The three-objective members of the RE suite that DESDEO gained, beyond the
# two already registered as crashworthiness and rocket. Small, closed form, and
# every variable a real engineering quantity, which is what the referential
# vocabulary needs and what the synthetic families cannot offer.
TWO_BAR_TRUSS = "truss"
WELDED_BEAM = "weldedbeam"
DISC_BRAKE = "discbrake"
FOUR_BAR_TRUSS = "fourbar"
PRESSURE_VESSEL = "vessel"
HATCH_COVER = "hatch"
MCWB_SOLID = "mcwb_solid"
MCWB_HOLLOW = "mcwb_hollow"
MCWB_TBEAM = "mcwb_tbeam"
MCWB_CHANNEL = "mcwb_channel"
MCWB_TAPERED = "mcwb_tapered"
MCWB_RAGSDELL = "mcwb_ragsdell"


def _truss() -> "Problem":
    """Return the two bar truss design problem, RE31."""
    from desdeo.problem.testproblems.re_problem import re31

    return re31()


def _welded_beam() -> "Problem":
    """Return the welded beam design problem, RE32."""
    from desdeo.problem.testproblems.re_problem import re32

    return re32()


def _disc_brake() -> "Problem":
    """Return the disc brake design problem, RE33."""
    from desdeo.problem.testproblems.re_problem import re33

    return re33()


def _four_bar_truss() -> "Problem":
    """Return the four bar truss, RE21, two objectives."""
    from desdeo.problem.testproblems.re_problem import re21

    return re21()


def _pressure_vessel() -> "Problem":
    """Return the pressure vessel, RE23, two objectives with three constraints."""
    from desdeo.problem.testproblems.re_problem import re23

    return re23()


def _hatch_cover() -> "Problem":
    """Return the hatch cover, RE24, two objectives with four constraints."""
    from desdeo.problem.testproblems.re_problem import re24

    return re24()


# A water resources planning model: three variables, five objectives, seven
# constraints. The one problem here with more than three objectives, and a
# real model rather than a beam.
WATER = "water"


def _water() -> "Problem":
    """Return DESDEO's water management problem."""
    from desdeo.problem.testproblems import water_management

    return water_management()


def _mcwb(which: str) -> "Callable[[], Problem]":
    """Return a builder for one of the welded beam variants, two objectives, constrained."""
    from desdeo.problem.testproblems import mcwb_problem

    return getattr(mcwb_problem, f"mcwb_{which}_problem")


PROBLEMS: dict[str, Callable[[Difficulty], ReferentialProblem]] = {
    NEEDLE: ProblemFamily.from_cell,
    DTLZ2: DTLZ2Family.from_cell,
    DTLZ1: DTLZ1Family.from_cell,
    CRASHWORTHINESS: partial(BoxedProblem.from_cell, CRASHWORTHINESS, _crashworthiness),
    ROCKET: partial(BoxedProblem.from_cell, ROCKET, _rocket),
    CARSIDE: partial(BoxedProblem.from_cell, CARSIDE, _carside),
    CARSIDE_CONSTRAINED: partial(BoxedProblem.from_cell, CARSIDE_CONSTRAINED, _carside_constrained),
    TWO_BAR_TRUSS: partial(BoxedProblem.from_cell, TWO_BAR_TRUSS, _truss),
    WELDED_BEAM: partial(BoxedProblem.from_cell, WELDED_BEAM, _welded_beam),
    DISC_BRAKE: partial(BoxedProblem.from_cell, DISC_BRAKE, _disc_brake),
    FOUR_BAR_TRUSS: partial(BoxedProblem.from_cell, FOUR_BAR_TRUSS, _four_bar_truss),
    PRESSURE_VESSEL: partial(BoxedProblem.from_cell, PRESSURE_VESSEL, _pressure_vessel),
    HATCH_COVER: partial(BoxedProblem.from_cell, HATCH_COVER, _hatch_cover),
    MCWB_SOLID: partial(BoxedProblem.from_cell, MCWB_SOLID, _mcwb("solid_rectangular")),
    MCWB_HOLLOW: partial(BoxedProblem.from_cell, MCWB_HOLLOW, _mcwb("hollow_rectangular")),
    MCWB_TBEAM: partial(BoxedProblem.from_cell, MCWB_TBEAM, _mcwb("equilateral_tbeam")),
    MCWB_CHANNEL: partial(BoxedProblem.from_cell, MCWB_CHANNEL, _mcwb("square_channel")),
    MCWB_TAPERED: partial(BoxedProblem.from_cell, MCWB_TAPERED, _mcwb("tapered_channel")),
    MCWB_RAGSDELL: partial(BoxedProblem.from_cell, MCWB_RAGSDELL, _mcwb("ragsdell1976")),
    WATER: partial(BoxedProblem.from_cell, WATER, _water),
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
