"""One initial population per arm, and nothing else differing between them.

The cold arm draws a Latin hypercube. The interview arm simulates an engineer
from a design history drawn without reference to any optimum, turns what the
engineer answers into a belief rule base, and walks the population off the
rule base's own predictions. The bluffing arm answers the same interview at
random. The history is the engineer's past, not part of the run's budget, and
no design from it is placed in the population by the warm arms. The seeded
arm is the data baseline: it places the history's feasible designs in the
population directly, with no interview between, and fills the rest cold.
"""

from typing import Any

import numpy as np

from brbwarm.prior.history import design_history
from brbwarm.prior.initialization import cold_latin_hypercube
from brbwarm.prior.interview import InterviewEngineer, InterviewRuleBase
from brbwarm.prior.walk import warm_start
from brbwarm.problem.boxed import BoxedProblem

COLD = "cold"
INTERVIEW = "interview"
BLUFFING = "bluffing"
SEEDED = "seeded"

# Every arm, and the ones that need an engineer.
ARMS = (COLD, INTERVIEW, BLUFFING, SEEDED)
WARM_ARMS = (INTERVIEW, BLUFFING)

# Fewer remembered attempts than this and no engineer can be interviewed.
MINIMUM_HISTORY = 10


def initial_population(
    arm: str,
    family: BoxedProblem,
    count: int,
    seed: int,
    *,
    history: int = 100,
    surprises: int = 5,
    ballpark: str = "centre",
    delta: float = 0.15,
    hedge: float = 0.0,
    weights: str = "lattice",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the population an arm starts from, and what it recorded about itself.

    Args:
        arm: One of `ARMS`.
        family: The problem on the unit cube.
        count: Population size.
        seed: One seed for everything the arm draws.
        history: How many attempts the engineer remembers.
        surprises: How many two-condition statements the interview asks for.
        ballpark: Which ballpark form the interview uses.
        delta: Half-width of the walk's local reading of directions.
        hedge: Share of a warm population drawn cold instead of walked, in
            ``[0, 1)``. A walked population sits where the rule base expects
            the boundary, all of it; when that picture is partial the search
            can settle on one stretch of the front. The hedge keeps some of
            the spread a cold start has.
        weights: ``"lattice"`` or ``"random"``, how the walk weighs the
            objectives' directions; see `brbwarm.prior.walk.warm_start`.

    Returns:
        Array of shape ``(count, n)`` and the provenance to persist beside it.

    Raises:
        ValueError: If the arm is unknown, the hedge is out of range, or the
            history is too short to interview.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}.")
    if not 0.0 <= hedge < 1.0:
        raise ValueError(f"hedge must be in [0, 1), got {hedge}.")
    generator = np.random.default_rng(seed)
    history_seed, engineer_seed, walk_seed, cold_seed = (
        int(value) for value in generator.integers(2**32, size=4)
    )
    if arm == COLD:
        population = cold_latin_hypercube(count, family.n, seed=cold_seed)
        return population, {"source": "cold:latin-hypercube"}
    past = design_history(family, history, history_seed)
    if len(past) < MINIMUM_HISTORY:
        raise ValueError(
            f"Only {len(past)} attempts could be drawn for the engineer; "
            f"at least {MINIMUM_HISTORY} are needed."
        )
    if arm == SEEDED:
        # The feasible part of the history, which is its better half by the
        # engineer's own ranking, seeds the population; a cold draw fills the
        # rest, or an evenly spaced subset is taken when the population is
        # smaller than the history.
        feasible = past[np.asarray(family.violations(past)) <= 0.0]
        if len(feasible) >= count:
            picked = feasible[np.linspace(0, len(feasible) - 1, count).round().astype(int)]
            return picked, {"source": "seeded:history", "history": int(len(past)), "seeded": count}
        filler = cold_latin_hypercube(count - len(feasible), family.n, seed=cold_seed)
        return (
            np.vstack([feasible, filler]),
            {"source": "seeded:history", "history": int(len(past)), "seeded": int(len(feasible))},
        )
    measured = np.column_stack(
        [np.asarray(family.evaluate(past)), np.asarray(family.violations(past))]
    )
    # The bluffer answers the same interview at random: the control for the
    # form of the knowledge against its content.
    who = InterviewEngineer(
        past,
        measured,
        budget=surprises,
        ballpark=ballpark,
        bluffing=arm == BLUFFING,
        seed=engineer_seed,
    )
    rule_base = InterviewRuleBase(who)
    # The walk uses the rule base's own feasibility prediction, so no
    # evaluation is spent before the run begins.
    hedged = int(round(count * hedge))
    population = warm_start(rule_base, count - hedged, walk_seed, delta=delta, weights=weights)
    provenance: dict[str, Any] = {
        "source": f"warm:{arm}",
        "history": int(len(past)),
        "claimed": int(who.claimed),
        "rules": int(rule_base.n_rules),
        "hedge": float(hedge),
        "weights": weights,
        "walk_failed": False,
    }
    if len(population) == 0:
        # The rule base predicted no feasible seat anywhere it looked. The
        # arm still runs, from a cold draw, and says so.
        population = cold_latin_hypercube(count, family.n, seed=cold_seed)
        provenance["walk_failed"] = True
    elif hedged:
        # The cold part comes from the same draw the cold arm would make, so
        # the two arms differ only in the walked members.
        population = np.vstack([population, cold_latin_hypercube(hedged, family.n, seed=cold_seed)])
    return population, provenance
