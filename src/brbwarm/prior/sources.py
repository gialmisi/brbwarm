"""Prior sources: simulated generators and the human elicitation format.

Produces a class `brbwarm.prior.rules.RuleSet` of controlled quality and
coverage relative to the oracle, so the rest of the pipeline is identical
whether the prior came from a generator or a human (decision maker).
"""

from brbwarm.prior.rules import RuleSet

# The experimental arms.
ARMS: tuple[str, ...] = ("cold", "warm", "oracle", "wrong", "uninformative")


def simulated_prior(arm: str, quality: float, coverage: float, seed: int) -> RuleSet:
    """Generate a rule set of controlled quality and coverage.

    Args:
        arm: One of `ARMS` other than `cold`.
        quality: Intended overlap with the oracle's efficient cells, in ``[0, 1]``.
        coverage: Fraction of key variables to address, in ``[0, 1]``.
        seed: Seed for the generator.

    Returns:
        The generated rule set.
    """
    raise NotImplementedError("Not implemented.")
