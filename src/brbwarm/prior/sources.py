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
from brbwarm.problem.oracle import Cell

# The experimental arms. ``cold`` supplies no rule set at all.
ARMS: tuple[str, ...] = ("cold", "warm", "oracle", "wrong", "uninformative")

# How a prior decides which variables each rule names. Shared draws one subset
# and uses it throughout, modelling an expert who describes every region in the
# same terms. Per rule draws afresh for each, modelling one who reaches for
# whatever is salient about the region in front of them.
SHARED = "shared"
PER_RULE = "per-rule"
ADDRESSING: tuple[str, ...] = (SHARED, PER_RULE)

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


def voiced_objectives(n_objectives: int, voiced: int, rng: np.random.Generator) -> tuple[int, ...]:
    """Choose which objectives one rule speaks about.

    Drawn per rule rather than fixed across the prior: an expert who knows a
    region tends to know some things about it, not the same things about every
    region.

    Args:
        n_objectives: How many objectives the problem has.
        voiced: How many of them this rule comments on, from one up.
        rng: Seeded generator.

    Returns:
        Objective indices, ascending.

    Raises:
        ValueError: If *voiced* is outside ``[1, n_objectives]``.
    """
    if not 1 <= voiced <= n_objectives:
        raise ValueError(f"voiced must be in [1, {n_objectives}], got {voiced}.")
    chosen = rng.choice(n_objectives, size=voiced, replace=False)
    return tuple(sorted(int(index) for index in chosen))


def _partial_consequents(
    tuple_: tuple[Referential, ...], voiced: tuple[int, ...]
) -> list[dict[Referential, float]]:
    """Return consequents asserting *tuple_* only where *voiced* says so.

    An objective left out is given no belief at all rather than a guess. That
    is what the prior reads as silence, and silence is excluded from the
    dominance comparison rather than counted as a claim of "medium".

    Args:
        tuple_: The referential objective tuple the rule is about.
        voiced: Which objectives the rule speaks about.

    Returns:
        One consequent per objective, in order.
    """
    return [
        {value: 1.0} if index in set(voiced) else dict.fromkeys(Referential, 0.0)
        for index, value in enumerate(tuple_)
    ]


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
    regions: int | None = None,
    voiced: int | None = None,
    addressing: str = SHARED,
) -> RuleSet:
    """Generate a rule set of controlled scope.

    Args:
        family: The problem the prior refers to, supplying the ground truth the
            prior is built to agree or disagree with.
        arm: One of `PRIOR_ARMS`.
        addressed: How many key variables each rule's antecedent names, from one
            up to ``k``. Ignored by the ``oracle`` arm, which names all of them.
        seed: Seed for the generator.
        quality: Fraction of the prior's cells that are truly efficient. Left at
            one for every arm but ``wrong``, which fixes it at zero: the expert
            is trusted, so error is a control and not an axis.
        regions: How many regions the prior describes, from one up to the
            number of efficient cells. A request for a given number is a
            guarantee: naming fewer variables projects several cells onto one
            antecedent, and the generator draws on past those collisions rather
            than returning short. ``None`` instead describes every efficient
            cell, accepting whatever collisions follow, which is what the
            ``oracle`` arm always does.
        voiced: How many objectives each rule's consequent speaks about, from
            one up to the number of objectives. ``None`` speaks about all of
            them, which is what the ``oracle`` arm always does. An objective a
            rule leaves out is given no belief rather than a guess.
        addressing: `SHARED` to draw one set of variables and name it in every
            rule, modelling an expert who describes every region in the same
            terms. `PER_RULE` to draw afresh for each rule, modelling one who
            reaches for whatever is salient about the region in front of them.

    Returns:
        The generated rule set.

    Raises:
        ValueError: If *arm* is not an arm that uses a prior, if *quality* is
            outside ``[0, 1]``, if *regions* or *voiced* is out of range, if
            *addressing* is unknown, or if the requested number of regions
            cannot be met with the number of variables named.
    """
    if arm not in PRIOR_ARMS:
        raise ValueError(f"Arm {arm!r} does not use a prior; expected one of {PRIOR_ARMS}.")
    if not 0.0 <= quality <= 1.0:
        raise ValueError(f"quality must be in [0, 1], got {quality}.")
    if addressing not in ADDRESSING:
        raise ValueError(f"addressing must be one of {ADDRESSING}, got {addressing!r}.")

    if arm == "oracle":
        # The ceiling: everything knowable, said in full.
        # The ceiling: everything knowable, said in full, in one vocabulary.
        quality, addressed, regions, voiced = 1.0, family.k, None, None
        addressing = SHARED
    elif arm == "wrong":
        quality = 0.0
    elif arm == "warm":
        # The expert is trustworthy; anything a warm prior says is true.
        quality = 1.0

    rng = np.random.default_rng(seed)

    truly_efficient = list(family.efficient_cells())
    all_cells = list(family.all_cells())
    inefficient = [cell for cell in all_cells if cell not in set(truly_efficient)]

    if arm == "uninformative":
        return _flat_prior(family)

    n_rules = len(truly_efficient) if regions is None else regions
    if not 1 <= n_rules <= len(truly_efficient):
        raise ValueError(f"regions must be in [1, {len(truly_efficient)}], got {n_rules}.")
    n_voiced = N_OBJECTIVES if voiced is None else voiced
    if not 1 <= n_voiced <= N_OBJECTIVES:
        raise ValueError(f"voiced must be in [1, {N_OBJECTIVES}], got {n_voiced}.")

    # Drawn once and reused when the expert keeps one vocabulary, and freshly
    # per rule otherwise. Drawing here rather than inside the loop keeps the
    # two modes drawing from the same generator in the same order.
    shared = addressed_variables(family, addressed, rng) if addressing == SHARED else None

    # A cell the prior gets right is also described correctly. A cell it gets
    # wrong is asserted to map onto one of the attractive tuples instead: a
    # prior that named a poor region and then described it accurately would be
    # filtered out by dominance and would score as a good prior, which is the
    # opposite of what a deliberately poor prior is for.
    attractive = [family.cell_to_true_tuple(cell) for cell in truly_efficient]
    borrowed = 0

    def build(cell: Cell, correct: bool) -> Rule:
        """Return the rule describing *cell*, truthfully or not."""
        nonlocal borrowed
        if correct:
            tuple_ = family.cell_to_true_tuple(cell)
        else:
            tuple_ = attractive[borrowed % len(attractive)]
            borrowed += 1
        variables = shared if shared is not None else addressed_variables(family, addressed, rng)
        return Rule(
            antecedent={variable: cell[variable] for variable in variables},
            consequents=_partial_consequents(
                tuple_, voiced_objectives(N_OBJECTIVES, n_voiced, rng)
            ),
        )

    def collect(cells: list[Cell], correct: bool, wanted: int, into: dict) -> None:
        """Add rules from *cells* until *into* holds *wanted* distinct patterns.

        Dropping a variable can project two cells onto the same pattern, so a
        cell is only worth as much as the rule it produces is new. Drawing on
        past the collisions is what makes the requested count a guarantee.
        """
        for index in rng.permutation(len(cells)):
            if len(into) >= wanted:
                return
            rule = build(cells[int(index)], correct)
            into.setdefault(rule.cell, rule)

    n_correct = int(round(quality * n_rules))
    unique: dict[tuple, Rule] = {}
    collect(truly_efficient, True, n_correct, unique)
    collect(inefficient, False, n_rules, unique)

    if regions is not None and len(unique) < n_rules:
        raise ValueError(
            f"Asked for {n_rules} rules, but naming {addressed} of {family.k} variables "
            f"admits only {len(unique)} distinct antecedents on this problem. "
            "Ask for fewer rules, or name more variables."
        )

    return RuleSet(
        n_variables=family.n,
        n_objectives=N_OBJECTIVES,
        rules=list(unique.values()),
        provenance=(
            f"simulated:{arm}:regions={len(unique)}:addressed={addressed}"
            f":addressing={addressing}:voiced={n_voiced}:quality={quality:g}"
        ),
    )
