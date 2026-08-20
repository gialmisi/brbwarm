"""The BRB link.

Wraps ``desdeo_brb`` into the persistent, parameterised object, carrying RIMER
parameters ``(beta, theta, delta, A)``.

Two adaptations
are needed for the time being: ``desdeo_brb.BRBModel`` is
single-consequent, so one instance per objective is needed; and its default
rule base is the full Cartesian product, so sparse rule bases are
constructed directly rather than through ``BRBModel.__init__``.
"""

import numpy as np

from brbwarm.prior.rules import RuleSet


class BRBPrior:
    """A trainable belief rule base over a decision space in ``[0, 1]^n``."""

    @classmethod
    def construct_from_rules(cls, rule_set: RuleSet) -> "BRBPrior":
        """Seed RIMER parameters from a rule set.

        Args:
            rule_set: The rules.

        Returns:
            A prior whose parameters encode *rule_set*.
        """
        raise NotImplementedError("Not implemented.")

    def believed_efficient_cells(self) -> tuple[tuple[tuple[int, str], ...], ...]:
        """Return the cells believed efficient, by dominance on predicted tuples."""
        raise NotImplementedError("Not implemented.")

    def sample(self, count: int, seed: int) -> np.ndarray:
        """Sample decision vectors from the believed-efficient region.

        Addressed variables are drawn within believed-efficient referential
        bands weighted by belief; unaddressed or uncovered space represents
        ignorance and falls back to uniform. This operation is shared between
        building the initial population (and instantiating learning-mode
        individuals.

        Args:
            count: Number of decision vectors to generate.
            seed: Seed for the sampler.

        Returns:
            Array of shape ``(count, n_variables)`` with entries in ``[0, 1]``.
        """
        raise NotImplementedError("Not implemented.")

    def train(self, observed_data: np.ndarray) -> "BRBPrior":
        """Fine-tune parameters against observed data.

        Args:
            observed_data: Past generations as decision and objective vectors.

        Returns:
            Self, with updated parameters.
        """
        raise NotImplementedError("Not implemented.")

    def render_rules(self) -> str:
        """Return a human-readable view of the rule base."""
        raise NotImplementedError("Not implemented.")
