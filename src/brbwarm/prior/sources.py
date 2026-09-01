"""Generating rule sets of controlled scope.

Produces the same `brbwarm.prior.rules.RuleSet` a person would, so everything
downstream is identical whether the prior came from a generator or an
elicitation session.

A decision maker here describes designs. Each rule records one: which band each
key variable of it falls in, and which band each objective it reached falls in.
Nothing numeric survives into the rule, so a design's own values never reach the
population; only the bands it names do.

What separates the two arms is where the designs come from. The ``informed``
expert describes designs known to be good, taken from the problem's front. The
``clueless`` one guesses both halves of every rule outright. Both are compared
against a cold Latin hypercube, and both say the same amount, so the difference
between them is the worth of what is said rather than of saying anything.

The lever is how many designs the expert can describe. Twelve is about the limit
of what a person would plausibly offer, and the interesting behaviour sits below
it: describing one design is worse than describing none, since the whole
population lands in one band and coverage is lost.

Rules are kept until the requested number of distinct ones is reached, distinct
meaning a region not already described. Two designs in the same region are one
statement about it, so the drawing continues rather than returning short, and a
count of rules is a count of places rather than of things said. That also
follows from `brbwarm.prior.rules.RuleSet`, which admits one rule per antecedent
so that a cell has a single weight to be sampled in proportion to.
"""

import numpy as np

from brbwarm.prior.rules import Referential, Rule, RuleSet
from brbwarm.problem.base import ReferentialProblem
from brbwarm.problem.family import N_OBJECTIVES
from brbwarm.problem.oracle import classify

# The experimental arms. ``cold`` supplies no rule set at all.
ARMS: tuple[str, ...] = ("cold", "informed", "clueless")

# Arms whose initial population comes from a prior.
PRIOR_ARMS: tuple[str, ...] = ("informed", "clueless")

# How many designs to take from a problem with an analytic Pareto set. Enough
# that the statements they produce cover what the front has to say, which is far
# fewer than this: a front occupies only a handful of referential cells.
KNOWN_DESIGNS = 2000

# How many draws to make before concluding that a rule base of the requested
# size does not exist. A referential vocabulary admits finitely many statements,
# and a front may occupy very few of them, so asking for more rules than a
# problem can express has to fail rather than spin.
DRAW_LIMIT = 20000


def _consequents(values: tuple[Referential, ...]) -> list[dict[Referential, float]]:
    """Return consequents asserting *values* with full belief."""
    return [{value: 1.0} for value in values]


def _name_of(family: ReferentialProblem) -> str:
    """Return a problem's registered name, or its type when it has none.

    Only a problem read from a stored front carries a name, since that is what
    the front is filed under. The others are named here for messages alone.
    """
    return getattr(family, "name", type(family).__name__)


def known_designs(family: ReferentialProblem) -> np.ndarray:
    """Return decision vectors of designs known to be good.

    A problem with an analytic Pareto set supplies them exactly. One without has
    only its stored reference front, which is why a front keeps the decision
    vectors that produced it and not merely the objectives they reached.

    Args:
        family: The problem to take designs from.

    Returns:
        Decision vectors of shape ``(n_designs, n)``.

    Raises:
        FileNotFoundError: If the problem has neither an analytic Pareto set nor
            a stored front carrying decision vectors.
    """
    try:
        return family.analytic_pareto_set(KNOWN_DESIGNS)
    except NotImplementedError:
        from brbwarm.problem.reference import front_path, load_reference_front

        stored = load_reference_front(front_path(_name_of(family), family.instance_key))
        if stored.variables is None:
            raise FileNotFoundError(
                f"The stored front for {_name_of(family)} holds no decision vectors, so "
                "there is nothing to describe. Regenerate it."
            ) from None
        return stored.variables


def _statement(
    family: ReferentialProblem,
    x: np.ndarray,
    lower: np.ndarray,
    span: np.ndarray,
) -> tuple[tuple[Referential, ...], tuple[Referential, ...]]:
    """Describe one design in the referential vocabulary and nothing else.

    Args:
        family: The problem the design belongs to.
        x: One decision vector.
        lower: The ideal, one component per objective.
        span: The distance from ideal to nadir, per objective.

    Returns:
        The antecedent and consequent band tuples.
    """
    objectives = (np.asarray(family.evaluate(x))[0] - lower) / span
    return tuple(classify(np.asarray(x)[: family.k])), tuple(classify(objectives))


def _rule(antecedent: tuple[Referential, ...], consequent: tuple[Referential, ...]) -> Rule:
    """Return the rule a statement stands for, naming every key variable."""
    return Rule(
        antecedent=dict(enumerate(antecedent)),
        consequents=_consequents(consequent),
    )


def simulated_prior(
    family: ReferentialProblem,
    arm: str,
    rules: int,
    seed: int,
) -> RuleSet:
    """Generate a rule set of *rules* distinct statements.

    Args:
        family: The problem the prior refers to.
        arm: One of `PRIOR_ARMS`. ``informed`` describes designs from the
            problem's front; ``clueless`` guesses every statement outright.
        rules: How many distinct statements the expert makes, from one up.
        seed: Seed for the generator.

    Returns:
        The generated rule set, holding exactly *rules* rules.

    Raises:
        ValueError: If *arm* is not an arm that uses a prior, if *rules* is not
            positive, or if the problem admits fewer distinct statements than
            were asked for.
    """
    if arm not in PRIOR_ARMS:
        raise ValueError(f"Arm {arm!r} does not use a prior; expected one of {PRIOR_ARMS}.")
    if rules < 1:
        raise ValueError(f"rules must be at least 1, got {rules}.")

    generator = np.random.default_rng(seed)
    lower, upper = family.bounds()
    span = np.where(upper > lower, upper - lower, 1.0)
    members = list(Referential)

    if arm == "informed":
        designs = known_designs(family)

        def statement() -> tuple[tuple[Referential, ...], tuple[Referential, ...]]:
            return _statement(family, designs[generator.integers(len(designs))], lower, span)

    else:

        def statement() -> tuple[tuple[Referential, ...], tuple[Referential, ...]]:
            # Guessed outright, with no design behind it. The consequent is not
            # checked against the antecedent: a clueless expert has no way to
            # know what the region they named actually reaches.
            return (
                tuple(members[index] for index in generator.integers(len(members), size=family.k)),
                tuple(
                    members[index] for index in generator.integers(len(members), size=N_OBJECTIVES)
                ),
            )

    seen: dict[tuple[Referential, ...], Rule] = {}
    for _ in range(DRAW_LIMIT):
        if len(seen) == rules:
            break
        antecedent, consequent = statement()
        # Keyed on the antecedent alone: a second design in a region already
        # described says nothing new about where to look, and two rules sharing
        # an antecedent would give that region twice the population.
        seen.setdefault(antecedent, _rule(antecedent, consequent))

    if len(seen) < rules:
        raise ValueError(
            f"Asked for {rules} rules, but {family.k} variables in "
            f"{len(members)} bands admit only {len(seen)} distinct statements about "
            f"{_name_of(family)} within {DRAW_LIMIT} draws. Ask for fewer."
        )

    return RuleSet(
        n_variables=family.n,
        n_objectives=N_OBJECTIVES,
        rules=list(seen.values()),
        provenance=f"simulated:{arm}:rules={len(seen)}",
    )
