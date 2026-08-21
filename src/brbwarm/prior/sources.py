"""Generating rule sets of controlled scope.

Produces the same `brbwarm.prior.rules.RuleSet` a person would, so everything
downstream is identical whether the prior came from a generator or an
elicitation session.

The decision maker is taken to be a trustworthy domain expert: what they say is
considered true. What varies is how much of the decision space they can comment on.
Intuition about the objectives is strong, so a consequent is always supplied and
always correct; the antecedent is where knowledge can be incomplete, naming only the few
decision variables the expert has a view on. Everything unnamed is ignorance,
which the sampler resolves as a space-filling draw over the full range.

So the lever is ignorance. Quality is considered only for the ``wrong``
arm, the control that explores whether bad information actively hurts; the ``warm``
arm is truthful by construction and assumption.

The free variable is always addressed, since it is what indexes position along
the front, and the count varies over the variables slaved to it.
"""

import numpy as np

from brbwarm.prior.rules import Referential, Rule, RuleSet
from brbwarm.problem.base import ReferentialProblem
from brbwarm.problem.family import N_OBJECTIVES

# The experimental arms. ``cold`` supplies no rule set at all.
ARMS: tuple[str, ...] = ("cold", "warm", "oracle", "wrong", "uninformative")

# Arms whose initial population comes from a prior.
PRIOR_ARMS: tuple[str, ...] = ("warm", "oracle", "wrong", "uninformative")


def addressed_variables(
    family: ReferentialProblem, addressed: int, rng: np.random.Generator
) -> tuple[int, ...]:
    """Choose which key variables a prior speaks about.

    Args:
        family: The problem the prior refers to.
        addressed: How many key variables to comment on, from one up to ``k``.
        rng: Seeded generator.

    Returns:
        Variable indices, ascending. Any free variables are always included,
        since they are what place a region along the front. A problem with none,
        which is the ordinary case for one that was not constructed, leaves
        every key variable equally eligible, and the subset is drawn at random.

    Raises:
        ValueError: If *addressed* is outside ``[1, k]``.
    """
    if not 1 <= addressed <= family.k:
        raise ValueError(f"addressed must be in [1, {family.k}], got {addressed}.")

    # Any free variables come first. They place a region along the front, so a
    # prior silent about them says only that a region is near the efficient set.
    # With none, the loop below simply draws from every key variable.
    free = list(family.free_variables)
    if addressed <= len(free):
        return tuple(sorted(free[:addressed]))

    slaved = list(family.slaved_variables)
    wanted = addressed - len(free)
    chosen: np.ndarray = rng.choice(slaved, size=wanted, replace=False)
    return tuple(sorted([*free, *(int(index) for index in chosen)]))


def _consequents(tuple_: tuple[Referential, ...]) -> list[dict[Referential, float]]:
    """Return consequents asserting *tuple_* with full belief."""
    return [{value: 1.0} for value in tuple_]


def _ignorant_consequents(n_objectives: int) -> list[dict[Referential, float]]:
    """Return consequents that assert nothing at all."""
    return [dict.fromkeys(Referential, 0.0) for _ in range(n_objectives)]


def _flat_prior(family: ReferentialProblem) -> RuleSet:
    """Return a prior that carries no information at all.

    The control that separates the benefit of the sampling machinery from the
    benefit of what a prior says. It runs the same path as every other arm
    (rules, dominance, belief-weighted cell choice, a draw inside a band) while
    being equivalent to sampling uniformly.

    That equivalence is what makes it a control, and it is why the rules cover
    the three bands of a single variable rather than naming cells at random.
    Random cells would still concentrate the population, into arbitrary corners
    instead of useful ones, which measures bad information rather than none.
    With one variable named across all three of its bands, and every other
    variable left to ignorance, choosing a rule uniformly and drawing inside its
    band reproduces the uniform distribution exactly.

    Args:
        family: The problem the prior refers to.

    Returns:
        A rule set asserting nothing, over one variable.
    """
    return RuleSet(
        n_variables=family.n,
        n_objectives=N_OBJECTIVES,
        rules=[
            Rule(antecedent={0: value}, consequents=_ignorant_consequents(N_OBJECTIVES))
            for value in Referential
        ],
        provenance="simulated:uninformative",
    )


def simulated_prior(
    family: ReferentialProblem,
    arm: str,
    addressed: int,
    seed: int,
    quality: float = 1.0,
) -> RuleSet:
    """Generate a rule set of controlled scope.

    Args:
        family: The problem the prior refers to, supplying the ground truth the
            prior is built to agree or disagree with.
        arm: One of `PRIOR_ARMS`.
        addressed: How many key variables to comment on. Ignored by the
            ``oracle`` arm, which comments on all of them.
        seed: Seed for the generator.
        quality: Fraction of the prior's cells that are truly efficient. Left at
            one for every arm but ``wrong``, which fixes it at zero: the expert
            is trusted, so error is a control and not an axis.

    Returns:
        The generated rule set.

    Raises:
        ValueError: If *arm* is not an arm that uses a prior, or *quality* is
            outside ``[0, 1]``.
    """
    if arm not in PRIOR_ARMS:
        raise ValueError(f"Arm {arm!r} does not use a prior; expected one of {PRIOR_ARMS}.")
    if not 0.0 <= quality <= 1.0:
        raise ValueError(f"quality must be in [0, 1], got {quality}.")

    if arm == "oracle":
        quality, addressed = 1.0, family.k
    elif arm == "wrong":
        quality = 0.0
    elif arm == "warm":
        # The expert is trustworthy; anything a warm prior says is true.
        quality = 1.0

    rng = np.random.default_rng(seed)
    variables = addressed_variables(family, addressed, rng)

    truly_efficient = list(family.efficient_cells())
    all_cells = list(family.all_cells())
    inefficient = [cell for cell in all_cells if cell not in set(truly_efficient)]
    n_rules = len(truly_efficient)

    if arm == "uninformative":
        return _flat_prior(family)

    n_correct = int(round(quality * n_rules))
    named = [truly_efficient[i] for i in rng.permutation(len(truly_efficient))[:n_correct]]
    named += [inefficient[i] for i in rng.permutation(len(inefficient))[: n_rules - n_correct]]

    # A cell the prior gets right is also described correctly. A cell it gets
    # wrong is asserted to map onto one of the attractive tuples instead: a
    # prior that named a poor region and then described it accurately would be
    # filtered out by dominance and would score as a good prior, which is the
    # opposite of what a deliberately poor prior is for.
    attractive = [family.cell_to_true_tuple(cell) for cell in truly_efficient]
    efficient = set(truly_efficient)

    rules = []
    borrowed = 0
    for cell in named:
        if cell in efficient:
            consequents = _consequents(family.cell_to_true_tuple(cell))
        else:
            consequents = _consequents(attractive[borrowed % len(attractive)])
            borrowed += 1
        rules.append(
            Rule(
                antecedent={variable: cell[variable] for variable in variables},
                consequents=consequents,
            )
        )

    unique: dict[tuple, Rule] = {}
    for rule in rules:
        # Dropping a slaved variable can collapse two cells onto one pattern.
        unique.setdefault(rule.cell, rule)

    return RuleSet(
        n_variables=family.n,
        n_objectives=N_OBJECTIVES,
        rules=list(unique.values()),
        provenance=f"simulated:{arm}:addressed={len(variables)}:quality={quality:g}",
    )
