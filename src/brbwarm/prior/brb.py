"""A belief rule base used as a generative prior over decision space.

Wraps ``desdeo_brb``: rule storage, the RIMER inference pipeline, training, and
rule rendering all come from the library. Four things it does not provide are
added here.

* Authored rule bases are **sparse**. The library's only constructor builds the
  full Cartesian product of referential values, which is ``3 ** k`` rules; an
  authored prior is a handful. A rule that says nothing about a variable encodes
  that as a zero attribute weight, which makes the rule indifferent to it: the
  representation already allows this, nothing constructs it.
* The library is **single-consequent**. Three objectives are carried by three
  models over one shared antecedent structure.
* Dominance over predicted objective tuples.
* Sampling. The library is discriminative; drawing decision vectors from what a
  rule base believes is the operation this module is basically implemented for.

Unassigned belief mass is ignorance. The library requires each rule's beliefs to
sum to one, so beliefs are stored normalised and the ignorance is kept alongside
them, where the sampler can use it.
"""

from typing import Self

import numpy as np
from desdeo_brb import BRBModel, RuleBase
from scipy.stats import qmc

from brbwarm.prior.rules import Referential, RuleSet

# A referential pattern, keyed by the variable it constrains.
Cell = tuple[tuple[int, Referential], ...]

# Belief mass unassigned above which a rule counts as making no claim at all
# about an objective, as opposed to a claim held with less confidence.
TOTAL_IGNORANCE = 1.0 - 1e-9

# How a variable is drawn inside its referential band.
UNIFORM = "uniform"
PEAKED = "peaked"

# Which cells a draw comes from, and in what proportion.
#
# `DOMINANT` keeps only the cells the rule base believes efficient, in
# proportion to their rule weights: the prior second-guesses what it was told,
# and a rule describing a region another rule beats contributes nothing.
#
# `EVERY` uses every cell a rule names, in equal share. It suits a prior whose
# rules already describe designs known to be good, where a second filter over
# the coarse referential vocabulary can only discard regions it cannot tell
# apart rather than regions that are actually worse.
DOMINANT = "dominant"
EVERY = "every"


def _latin_hypercube(count: int, dimensions: int, generator: np.random.Generator) -> np.ndarray:
    """Return a stratified sample over the unit cube.

    One point per stratum in every dimension, which plain uniform sampling does
    not give and which measurably changes how a run converges.
    """
    sampler = qmc.LatinHypercube(d=dimensions, seed=generator)
    return np.asarray(sampler.random(n=count), dtype=float)


def _triangular(unit: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Map stratified unit values onto a symmetric triangular distribution.

    Applied by inverse transform rather than drawn directly, so concentrating on
    the referential point does not cost the stratification.
    """
    width = upper - lower
    return np.where(
        unit <= 0.5,
        lower + width * np.sqrt(unit / 2.0),
        upper - width * np.sqrt((1.0 - unit) / 2.0),
    )


def _referential_points() -> np.ndarray:
    """Return the referential values, one representative point per band."""
    return np.array([value.midpoint for value in Referential])


class BRBPrior:
    """A belief rule base over a decision space in ``[0, 1]^n``.

    Args:
        rule_set: The authored rules this prior encodes.
        models: One trained-or-authored model per objective, sharing antecedents.
        attributes: Decision variable indices the rules address, ascending.
        ignorance: Unassigned belief mass, shaped ``(n_rules, n_objectives)``.
    """

    def __init__(
        self,
        rule_set: RuleSet,
        models: list[BRBModel],
        attributes: tuple[int, ...],
        ignorance: np.ndarray,
    ) -> None:
        """Build a prior; prefer `construct_from_rules`."""
        self.rule_set = rule_set
        self.models = models
        self.attributes = attributes
        self.ignorance = ignorance

    @property
    def n_variables(self) -> int:
        """Return the dimension of the decision space."""
        return self.rule_set.n_variables

    @property
    def n_objectives(self) -> int:
        """Return the number of objectives."""
        return self.rule_set.n_objectives

    @classmethod
    def construct_from_rules(cls, rule_set: RuleSet) -> Self:
        """Seed the rule base from an authored rule set.

        Args:
            rule_set: The authored rules.

        Returns:
            A prior whose parameters encode *rule_set*.
        """
        # Every decision variable becomes an attribute, not only the ones some
        # rule names. A variable nobody mentions carries zero weight in every
        # rule, so it changes nothing about what the prior currently believes.
        # It is there because training will consume run records covering all of
        # them, and a variable absent from the rule base could never become
        # relevant however clearly the data spoke about it.
        attributes = tuple(range(rule_set.n_variables))
        points = _referential_points()
        members = list(Referential)
        n_rules = len(rule_set.rules)
        n_attributes = len(attributes)

        antecedent_indices = np.zeros((n_rules, n_attributes), dtype=int)
        attribute_weights = np.zeros((n_rules, n_attributes))
        for k, rule in enumerate(rule_set.rules):
            for column, variable in enumerate(attributes):
                referential = rule.antecedent.get(variable)
                if referential is None:
                    # Silent about this variable: a zero weight makes the rule
                    # indifferent to it rather than demanding a value.
                    continue
                antecedent_indices[k, column] = members.index(referential)
                attribute_weights[k, column] = 1.0

        rule_weights = np.array(rule_set.normalised_weights())
        beliefs = np.zeros((n_rules, rule_set.n_objectives, len(members)))
        ignorance = np.zeros((n_rules, rule_set.n_objectives))
        for k, rule in enumerate(rule_set.rules):
            for objective in range(rule_set.n_objectives):
                raw = np.array([rule.consequents[objective].get(value, 0.0) for value in members])
                ignorance[k, objective] = rule.ignorance(objective)
                total = raw.sum()
                # Total ignorance carries no preference between consequents, so
                # it is stored as the flat distribution rather than left unnormalisable.
                beliefs[k, objective] = (
                    raw / total if total > 0 else np.full(len(members), 1.0 / len(members))
                )

        models = [
            BRBModel(
                precedent_referential_values=[points.copy() for _ in range(n_attributes)],
                consequent_referential_values=points.copy(),
                rule_base=RuleBase(
                    precedent_referential_values=[points.copy() for _ in range(n_attributes)],
                    consequent_referential_values=points.copy(),
                    belief_degrees=beliefs[:, objective, :],
                    rule_weights=rule_weights,
                    attribute_weights=attribute_weights,
                    rule_antecedent_indices=antecedent_indices,
                ),
            )
            for objective in range(rule_set.n_objectives)
        ]
        return cls(rule_set, models, attributes, ignorance)

    def cells(self) -> tuple[Cell, ...]:
        """Return the antecedent pattern of every authored rule."""
        return tuple(rule.cell for rule in self.rule_set.rules)

    def _representative_inputs(self) -> np.ndarray:
        """Return one input vector per authored rule, at its referential points.

        A variable the rule says nothing about takes the middle band. The rule's
        zero weight there means the choice cannot affect its activation.
        """
        points = _referential_points()
        members = list(Referential)
        inputs = np.full(
            (len(self.rule_set.rules), len(self.attributes)), Referential.MEDIUM.midpoint
        )
        for k, rule in enumerate(self.rule_set.rules):
            for column, variable in enumerate(self.attributes):
                referential = rule.antecedent.get(variable)
                if referential is not None:
                    inputs[k, column] = points[members.index(referential)]
        return inputs

    def predicted_objectives(self) -> np.ndarray:
        """Return the objective vector the rule base predicts for each cell.

        Returns:
            Array of shape ``(n_cells, n_objectives)``.
        """
        inputs = self._representative_inputs()
        return np.stack([model.predict_values(inputs) for model in self.models], axis=1)

    def silent_objectives(self) -> np.ndarray:
        """Return which cells make no claim at all about which objectives.

        Returns:
            Boolean array of shape ``(n_cells, n_objectives)``, true where a rule
            left an objective's belief entirely unassigned.
        """
        return np.asarray(self.ignorance >= TOTAL_IGNORANCE)

    def believed_efficient_cells(self) -> tuple[Cell, ...]:
        """Return the cells the rule base believes efficient.

        Dominance is taken over the objective tuples the rule base predicts, not
        over the authored consequents directly, so what is scored is what the
        rule base as a whole says rather than what any one rule asserts.

        Two cells are compared only on the objectives **both** speak about. An
        expert who says "when x_1 is low, f_1 is low and f_2 is medium" has said
        nothing about f_3, and a prediction there would be an artefact of
        normalising an empty belief distribution rather than a claim: it reads as
        "medium" while meaning "unknown". Condemning a region on a number nobody
        supplied, or using such a number to condemn another region, would put
        weight on silence. A cell that speaks about nothing is therefore never
        dominated, with no grounds given, there are none to exclude it on,
        which is also what makes a wholly ignorant prior sample uniformly.

        Returns:
            The non-dominated cells, in authored order.
        """
        predicted = self.predicted_objectives()
        silent = self.silent_objectives()
        cells = self.cells()

        efficient = []
        for index, cell in enumerate(cells):
            if not self._is_dominated(index, predicted, silent):
                efficient.append(cell)
        return tuple(efficient)

    @staticmethod
    def _is_dominated(index: int, predicted: np.ndarray, silent: np.ndarray) -> bool:
        """Return whether some other cell dominates the one at *index*."""
        for other in range(len(predicted)):
            if other == index:
                continue
            shared = ~silent[index] & ~silent[other]
            if not shared.any():
                # Nothing the two both speak about, so neither can outrank the other.
                continue
            here = predicted[index][shared]
            there = predicted[other][shared]
            if np.all(there <= here + 1e-12) and np.any(there < here - 1e-12):
                return True
        return False

    def sample(
        self,
        count: int,
        seed: int,
        within_cell: str = UNIFORM,
        cells: str = DOMINANT,
    ) -> np.ndarray:
        """Draw decision vectors from the believed-efficient region.

        Addressed variables are drawn inside the referential bands of a cell
        chosen in proportion to its rule weight. Everything the prior is silent
        about (variables no rule addresses, and the whole space when no cell is
        believed efficient) is ignorance, and falls back to a space-filling
        draw over the full range.

        The fallback is stratified rather than plain uniform, and so is the draw
        inside a band. The cold baseline initializes by Latin hypercube.

        Args:
            count: Number of decision vectors to draw.
            seed: Seed for the sampler.
            within_cell: `UNIFORM` to spread evenly inside a band, or
                `PEAKED` to concentrate on the referential point.
            cells: `DOMINANT` to draw only from the cells the rule base believes
                efficient, weighted by rule weight, or `EVERY` to draw from
                every cell a rule names, in equal share.

        Returns:
            Array of shape ``(count, n_variables)`` with entries in ``[0, 1]``.

        Raises:
            ValueError: If *count* is not positive, or *within_cell* or *cells*
                is unknown.
        """
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}.")
        if within_cell not in (UNIFORM, PEAKED):
            raise ValueError(f"within_cell must be {UNIFORM!r} or {PEAKED!r}, got {within_cell!r}.")
        if cells not in (DOMINANT, EVERY):
            raise ValueError(f"cells must be {DOMINANT!r} or {EVERY!r}, got {cells!r}.")

        generator = np.random.default_rng(seed)
        population = _latin_hypercube(count, self.n_variables, generator)

        if cells == EVERY:
            drawn_from = self.cells()
            if not drawn_from:
                return population
            # Equal share rather than a weighted draw: with every rule kept,
            # splitting the population evenly is what makes the count of rules
            # mean what it says, five rules being five fifths of the draw.
            chosen = np.concatenate(
                [
                    np.full(len(part), index)
                    for index, part in enumerate(np.array_split(np.arange(count), len(drawn_from)))
                ]
            )
        else:
            drawn_from = self.believed_efficient_cells()
            if not drawn_from:
                return population
            named = self.cells()
            weights = np.array(
                [self.rule_set.normalised_weights()[named.index(cell)] for cell in drawn_from]
            )
            chosen = generator.choice(len(drawn_from), size=count, p=weights / weights.sum())

        for index, cell in enumerate(drawn_from):
            rows = np.flatnonzero(chosen == index)
            if rows.size == 0:
                continue
            # Stratified within the group that shares this cell, so the band is
            # covered evenly however few individuals land in it.
            strata = _latin_hypercube(rows.size, len(cell), generator)
            for column, (variable, referential) in enumerate(cell):
                lower, upper = referential.band
                unit = strata[:, column]
                population[rows, variable] = (
                    lower + unit * (upper - lower)
                    if within_cell == UNIFORM
                    else _triangular(unit, lower, upper)
                )
        return population

    def train(self, observed_data: np.ndarray) -> Self:
        """Fine-tune the rule base against observed data.

        Declared for the in-loop learning mode and unused while the rule base is
        only an initializer. ``desdeo_brb.BRBModel.fit``;
        what is missing is the mapping from a run record onto per-objective
        targets.

        Args:
            observed_data: Past generations as decision and objective vectors.

        Returns:
            Self, with updated parameters.
        """
        raise NotImplementedError("Declared for the learning mode; unused so far.")

    def render_rules(self, threshold: float = 0.001) -> str:
        """Return a human-readable rendering of the rule base.

        Only the variables a rule actually constrains are shown. Every decision
        variable is an attribute, so listing them all would bury each rule's two
        or three real conditions among a dozen it is indifferent to.

        Args:
            threshold: Belief mass below which a consequent value is omitted.

        Returns:
            One block per objective.
        """
        members = list(Referential)
        blocks = []
        for objective, model in enumerate(self.models):
            base = model.rule_base
            lines = []
            for k in range(base.n_rules):
                conditions = [
                    f"x_{self.attributes[i] + 1} is {members[int(base.rule_antecedent_indices[k, i])].value}"
                    for i in range(base.n_attributes)
                    if base.attribute_weights[k, i] > 0
                ]
                beliefs = ", ".join(
                    f"{members[n].value}: {base.belief_degrees[k, n]:.3f}"
                    for n in range(base.n_consequents)
                    if base.belief_degrees[k, n] >= threshold
                )
                unassigned = self.ignorance[k, objective]
                unknown = f", unknown: {unassigned:.3f}" if unassigned > threshold else ""
                lines.append(
                    f"Rule {k}: IF {' AND '.join(conditions) or 'anything'} "
                    f"THEN f_{objective + 1} = {{{beliefs}{unknown}}} "
                    f"[w={base.rule_weights[k]:.3f}]"
                )
            blocks.append(f"# objective f_{objective + 1}\n" + "\n".join(lines))
        return "\n\n".join(blocks)
