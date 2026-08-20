"""The rule-set data contract.

A rule set is the single structure consumed by the rest of the pipeline, so a
simulated prior and a human-authored one are interchangeable later. It is
deliberately independent of ``desdeo_brb``: seeding RIMER parameters from a rule
set is the BRB module's task.

Rules are sparse: a rule addresses only some variables, and a rule set covers
only some referential patterns. Everything unaddressed represents ignorance,
which the BRB's sampler resolves as a uniform fallback.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Belief mass below which a consequent distribution counts as fully ignorant.
_IGNORANCE_TOLERANCE = 1e-9


class Referential(StrEnum):
    """The qualitative referential values shared by decision and objective space.

    The unit interval is split into equal thirds, the same anchoring in both
    spaces: ``LOW = [0, 1/3]``, ``MEDIUM = [1/3, 2/3]``, ``HIGH = [2/3, 1]``.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def band(self) -> tuple[float, float]:
        """Return the ``[lower, upper]`` interval this referential denotes."""
        index = list(Referential).index(self)
        return (index / 3.0, (index + 1) / 3.0)

    @property
    def midpoint(self) -> float:
        """Return the centre of `band`, the referential point itself."""
        lower, upper = self.band
        return 0.5 * (lower + upper)


# A joint antecedent: which variable index takes which referential value.
Antecedent = dict[int, Referential]

# A belief distribution over referential values. Mass summing to less than one
# represents ignorance, deliberately left unassigned.
BeliefDistribution = dict[Referential, float]


class Rule(BaseModel):
    """One belief rule: a joint antecedent and one consequent per objective.

    Attributes:
        antecedent: Referential value per addressed variable index. Variables
            absent from this mapping are not addressed by the rule.
        consequents: One belief distribution per objective, in objective order.
        weight: Relative rule weight, normalized across the rule set.
    """

    model_config = ConfigDict(frozen=True)

    antecedent: Antecedent = Field(min_length=1)
    consequents: list[BeliefDistribution] = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if any(index < 0 for index in self.antecedent):
            raise ValueError("Antecedent variable indices must be non-negative.")
        for objective, distribution in enumerate(self.consequents):
            if any(mass < 0.0 for mass in distribution.values()):
                raise ValueError(f"Belief masses must be non-negative (objective {objective}).")
            total = sum(distribution.values())
            if total > 1.0 + _IGNORANCE_TOLERANCE:
                raise ValueError(
                    f"Belief masses for objective {objective} sum to {total}, exceeding 1."
                )
        return self

    @property
    def addressed_variables(self) -> tuple[int, ...]:
        """Return the addressed variable indices, in ascending order."""
        return tuple(sorted(self.antecedent))

    @property
    def cell(self) -> tuple[tuple[int, Referential], ...]:
        """Return a hashable, canonical form of the joint antecedent."""
        return tuple((index, self.antecedent[index]) for index in self.addressed_variables)

    def ignorance(self, objective: int) -> float:
        """Return the unassigned belief mass for objective.

        Args:
            objective: Index of the objective.

        Returns:
            The mass in ``[0, 1]`` left unassigned by the consequent.
        """
        return max(0.0, 1.0 - sum(self.consequents[objective].values()))


class RuleSet(BaseModel):
    """A small set of rules over a shared decision and objective space.

    Attributes:
        n_variables: Dimension of the decision space the rules refer to.
        n_objectives: Number of objectives every rule must give a consequent for.
        rules: The rules.
        provenance: Free-form label recording where the rule set came from, e.g.
            the simulated arm name or a participant identifier.
    """

    model_config = ConfigDict(frozen=True)

    n_variables: int = Field(gt=0)
    n_objectives: int = Field(gt=0)
    rules: list[Rule] = Field(min_length=1)
    provenance: str = "unspecified"

    @model_validator(mode="after")
    def _validate(self) -> Self:
        for position, rule in enumerate(self.rules):
            if len(rule.consequents) != self.n_objectives:
                raise ValueError(
                    f"Rule {position} has {len(rule.consequents)} consequents, "
                    f"expected {self.n_objectives}."
                )
            out_of_range = [i for i in rule.antecedent if i >= self.n_variables]
            if out_of_range:
                raise ValueError(
                    f"Rule {position} addresses variable indices {out_of_range}, "
                    f"outside a {self.n_variables}-dimensional decision space."
                )
        cells = [rule.cell for rule in self.rules]
        if len(set(cells)) != len(cells):
            raise ValueError("Rule set contains duplicate antecedent patterns.")
        return self

    @property
    def addressed_variables(self) -> tuple[int, ...]:
        """Return every variable index addressed by at least one rule, ascending."""
        addressed: set[int] = set()
        for rule in self.rules:
            addressed.update(rule.antecedent)
        return tuple(sorted(addressed))

    def coverage(self, key_variables: tuple[int, ...]) -> float:
        """Return the fraction of the key variables this rule set addresses.

        This is the measured coverage, as opposed to the coverage requested from
        the generator by a `brbwarm.config.FactorCell`.

        Args:
            key_variables: Indices of the jointly-constrained key variables.

        Returns:
            A fraction in ``[0, 1]``; ``0.0`` when key_variables is empty.
        """
        if not key_variables:
            return 0.0
        addressed = set(self.addressed_variables)
        return len(addressed & set(key_variables)) / len(key_variables)

    def normalised_weights(self) -> list[float]:
        """Return the rule weights normalized to sum to one."""
        total = sum(rule.weight for rule in self.rules)
        return [rule.weight / total for rule in self.rules]
