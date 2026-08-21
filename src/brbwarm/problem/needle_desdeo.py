"""Building the needle family as a DESDEO ``Problem``.

The family itself stays a plain callable over numpy arrays. Here it becomes a
DESDEO object, with the objectives declared as infix expression strings so
evaluation stays on DESDEO's own fast path rather than round-tripping through
Python for every individual.

The coupling and filler terms are declared once as extra functions and shared by
all three objectives, which is both cheaper and closer to how the family is
written down.
"""

from typing import TYPE_CHECKING

from brbwarm.glue.population import variable_symbols
from brbwarm.problem.family import FILLER_OPTIMUM, ProblemFamily

if TYPE_CHECKING:
    from desdeo.problem import Problem

# Symbols of the shared terms inside the generated problem.
COUPLING_SYMBOL = "D"
FILLER_SYMBOL = "Q"


def _coupling_expression(family: ProblemFamily, symbols: list[str]) -> str:
    """Return the infix expression for ``D``, the joint coupling term."""
    slaved = symbols[1 : family.k]
    squares = " + ".join(f"({symbol} - {symbols[0]})**2" for symbol in slaved)
    return f"({squares}) / {len(slaved)}"


def _filler_expression(family: ProblemFamily, symbols: list[str]) -> str:
    """Return the infix expression for ``Q``, the filler term."""
    if family.n_filler == 0:
        # Multiplied by a variable rather than written as a bare "0": a literal
        # constant evaluates to a height-1 column that will not broadcast over
        # the population.
        return f"0 * {symbols[0]}"
    squares = " + ".join(f"({symbol} - {FILLER_OPTIMUM})**2" for symbol in symbols[family.k :])
    return f"({squares}) / {family.n_filler}"


def build_desdeo_problem(family: ProblemFamily, name: str = "brbwarm-needle") -> "Problem":
    """Wrap a problem family as a DESDEO ``Problem``.

    Args:
        family: The instance to wrap.
        name: Name recorded on the problem.

    Returns:
        A problem with variables ``x_1 ... x_n`` bounded to ``[0, 1]`` and
        objectives ``f_1, f_2, f_3``, numerically identical to
        :meth:`~brbwarm.problem.family.ProblemFamily.evaluate`.
    """
    # Lazy import
    from desdeo.problem import ExtraFunction, Objective, Problem, Variable

    symbols = variable_symbols(family.n)
    shared = f"{family.lam} * {COUPLING_SYMBOL} + {family.epsilon} * {FILLER_SYMBOL}"
    objective_expressions = [
        f"{symbols[0]} + {shared}",
        f"1 - {symbols[0]} + {shared}",
        f"(2 * {symbols[0]} - 1)**2 + {shared}",
    ]

    variables = [
        Variable(
            name=symbol,
            symbol=symbol,
            variable_type="real",
            lowerbound=0.0,
            upperbound=1.0,
            initial_value=FILLER_OPTIMUM,
        )
        for symbol in symbols
    ]

    extras = [
        ExtraFunction(
            name="coupling",
            symbol=COUPLING_SYMBOL,
            func=_coupling_expression(family, symbols),
            is_convex=True,
            is_linear=False,
            is_twice_differentiable=True,
        ),
        ExtraFunction(
            name="filler",
            symbol=FILLER_SYMBOL,
            func=_filler_expression(family, symbols),
            is_convex=True,
            is_linear=False,
            is_twice_differentiable=True,
        ),
    ]

    objectives = [
        Objective(
            name=f"f_{index + 1}",
            symbol=f"f_{index + 1}",
            func=expression,
            maximize=False,
            ideal=0.0,
            # The shared terms are bounded by lam/4 + epsilon/4 over the cube,
            # so this bounds every objective from above.
            nadir=1.0 + 0.25 * (family.lam + family.epsilon),
            is_convex=False,
            is_linear=False,
            is_twice_differentiable=True,
        )
        for index, expression in enumerate(objective_expressions)
    ]

    return Problem(
        name=name,
        description=(
            f"Tunable three-objective needle problem with n={family.n}, k={family.k}, "
            f"lambda={family.lam}, epsilon={family.epsilon}."
        ),
        variables=variables,
        objectives=objectives,
        extra_funcs=extras,
    )
