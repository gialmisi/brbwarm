"""The problems a sweep can run against, by name.

Every problem is one of DESDEO's engineering test problems, read on the unit
cube by `brbwarm.problem.boxed.BoxedProblem`. The registry exists so that
adding a problem is a new entry rather than a change to the command line or
the result layout, and so that results carry the name of the problem that
produced them.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from brbwarm.problem.boxed import BoxedProblem

if TYPE_CHECKING:
    from desdeo.problem import Problem


# Three objectives.

# DESDEO's vehicle crashworthiness problem. Five member thicknesses in
# millimetres against mass, acceleration and intrusion. Unconstrained.
CRASHWORTHINESS = "crashworthiness"

# DESDEO's rocket injector design problem. Four variables, unconstrained.
ROCKET = "rocket"

# DESDEO's car side impact problem at three objectives, with its ten
# constraints dropped, as the RE suite's re41 does.
CARSIDE = "carside"

# The same car side impact problem with its constraints kept. A separate
# entry rather than a flag: it has a different front and different
# measurements, so it must file them under a different name. The pair shows
# how much the constraints change.
CARSIDE_CONSTRAINED = "carsidec"

# The two bar truss, RE31, unconstrained.
TWO_BAR_TRUSS = "truss"

# The welded beam, RE32, and the disc brake, RE33.
WELDED_BEAM = "weldedbeam"
DISC_BRAKE = "discbrake"

# Two objectives.

# The four bar truss, RE21, unconstrained.
FOUR_BAR_TRUSS = "fourbar"

# The pressure vessel, RE23, and the hatch cover, RE24, both constrained.
PRESSURE_VESSEL = "vessel"
HATCH_COVER = "hatch"

# The welded beam variants of the multiple-cross-section problem, all
# constrained: cost against deflection.
MCWB_SOLID = "mcwb_solid"
MCWB_HOLLOW = "mcwb_hollow"
MCWB_TBEAM = "mcwb_tbeam"
MCWB_CHANNEL = "mcwb_channel"
MCWB_TAPERED = "mcwb_tapered"
MCWB_RAGSDELL = "mcwb_ragsdell"

# Five objectives.

# A water resources planning model: three variables, five objectives, seven
# constraints. A real model rather than a beam, and the one problem with more
# than three objectives.
WATER = "water"


def _crashworthiness() -> "Problem":
    from desdeo.problem.testproblems import vehicle_crashworthiness

    return vehicle_crashworthiness()


def _rocket() -> "Problem":
    from desdeo.problem.testproblems import rocket_injector_design

    return rocket_injector_design()


def _carside() -> "Problem":
    from desdeo.problem.testproblems import car_side_impact

    return car_side_impact(three_obj=True).model_copy(update={"constraints": None})


def _carside_constrained() -> "Problem":
    from desdeo.problem.testproblems import car_side_impact

    return car_side_impact(three_obj=True)


def _re(which: str) -> Callable[[], "Problem"]:
    """Return a builder for one problem of DESDEO's RE suite."""

    def build() -> "Problem":
        from desdeo.problem.testproblems import re_problem

        return getattr(re_problem, which)()

    return build


def _mcwb(which: str) -> Callable[[], "Problem"]:
    """Return a builder for one of the welded beam variants."""

    def build() -> "Problem":
        from desdeo.problem.testproblems import mcwb_problem

        return getattr(mcwb_problem, f"mcwb_{which}_problem")()

    return build


def _water() -> "Problem":
    from desdeo.problem.testproblems import water_management

    return water_management()


BUILDERS: dict[str, Callable[[], "Problem"]] = {
    CRASHWORTHINESS: _crashworthiness,
    ROCKET: _rocket,
    CARSIDE: _carside,
    CARSIDE_CONSTRAINED: _carside_constrained,
    TWO_BAR_TRUSS: _re("re31"),
    WELDED_BEAM: _re("re32"),
    DISC_BRAKE: _re("re33"),
    FOUR_BAR_TRUSS: _re("re21"),
    PRESSURE_VESSEL: _re("re23"),
    HATCH_COVER: _re("re24"),
    MCWB_SOLID: _mcwb("solid_rectangular"),
    MCWB_HOLLOW: _mcwb("hollow_rectangular"),
    MCWB_TBEAM: _mcwb("equilateral_tbeam"),
    MCWB_CHANNEL: _mcwb("square_channel"),
    MCWB_TAPERED: _mcwb("tapered_channel"),
    MCWB_RAGSDELL: _mcwb("ragsdell1976"),
    WATER: _water,
}


def available_problems() -> tuple[str, ...]:
    """Return every problem name a sweep may ask for, sorted."""
    return tuple(sorted(BUILDERS))


def problem(name: str, front_directory: Path | None = None) -> BoxedProblem:
    """Build the problem *name* describes, on the unit cube.

    Args:
        name: A name from :func:`available_problems`.
        front_directory: Where its stored front is kept, or ``None`` for the
            default directory.

    Returns:
        The problem instance.

    Raises:
        ValueError: If no problem goes by that name.
    """
    if name not in BUILDERS:
        raise ValueError(f"Unknown problem {name!r}; expected one of {available_problems()}.")
    return BoxedProblem(name, BUILDERS[name], front_directory=front_directory)
