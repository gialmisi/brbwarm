"""A belief rule base holding what an engineer said about the problem.

Each rule names one variable at one referential level and leaves every other
variable unconstrained. Its consequent is a belief distribution over grades for
every output, carrying as much mass as the engineer's strength for that
direction and leaving the rest unassigned. An output nobody spoke about
therefore comes back as ignorance rather than as a guess. Aggregating the
marginals is the evidential reasoning rule's job.

The rule base is the representation the warm start reads from. Its content can
be recovered by differentiating its own predictions, which is how the walk
takes its direction without a sign table kept alongside.
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np

COMBINATIONS = ("er", "average")


def _evidential(weights: np.ndarray, beliefs: np.ndarray) -> np.ndarray:
    """Combine rules with the analytic evidential reasoning algorithm of desdeo-brb.

    *weights* is ``(designs, rules)`` of normalised activations and *beliefs*
    is ``(rules, grades)`` with rows summing to at most one. Returns
    ``(designs, grades)``, clipped to the unit interval against round off; a
    design that activates no rule gets no belief.
    """
    from desdeo_brb.inference import compute_combined_belief_degrees

    weights = np.asarray(weights, dtype=float)
    beliefs = np.asarray(beliefs, dtype=float)
    combined = np.zeros((len(weights), beliefs.shape[1]))
    active = weights.sum(axis=1) > 0
    if active.any():
        combined[active] = compute_combined_belief_degrees(beliefs, weights[active])
    return np.clip(combined, 0.0, 1.0)


class RuleBase(Protocol):
    """What the walk needs of a rule base: a shape, a prediction, and a stop."""

    n_variables: int
    n_outputs: int

    def predict(self, designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the expected position of each output and the ignorance about it."""
        ...

    def stop(self, threshold: float = 0.5) -> Callable[[np.ndarray], np.ndarray]:
        """Return a feasibility test read off the predicted violation."""
        ...


def _memberships(values: np.ndarray, points: np.ndarray, spread: float) -> np.ndarray:
    sigma = max(spread * float(np.mean(np.diff(points))), 1e-6) if len(points) > 1 else 1.0
    raw = np.exp(-0.5 * ((values[:, None] - points[None, :]) / sigma) ** 2)
    totals = raw.sum(axis=1, keepdims=True)
    return np.divide(raw, totals, out=np.zeros_like(raw), where=totals > 0)


def _place(position: float, mass: float, grades: int) -> np.ndarray:
    belief = np.zeros(grades)
    if mass <= 0:
        return belief
    place = float(np.clip(position, 0.0, 1.0)) * (grades - 1)
    lower = int(np.clip(np.floor(place), 0, grades - 2))
    upper_share = place - lower
    belief[lower] = (1.0 - upper_share) * mass
    belief[lower + 1] = upper_share * mass
    return belief


class DirectionalRuleBase:
    """Marginal belief rules over one referential grid.

    Args:
        sign: Direction per variable and output, in ``{-1, 0, 1}``.
        strength: Belief mass per variable and output, in ``[0, 1]``.
        referentials: Levels per variable, evenly spaced on the unit interval.
        grades: Grades each output is described over.
        spread: Membership width as a share of the spacing between levels.
        combination: ``"er"`` for the evidential reasoning rule, or
            ``"average"`` for a weighted mean of the same consequents, which is
            the ablation that says what evidential reasoning is worth.
    """

    def __init__(
        self,
        sign: np.ndarray,
        strength: np.ndarray,
        *,
        referentials: int = 5,
        grades: int = 5,
        spread: float = 0.6,
        combination: str = "er",
    ) -> None:
        """Build one rule per claimed variable and level from the direction table."""
        if combination not in COMBINATIONS:
            raise ValueError(f"combination must be one of {COMBINATIONS}, got {combination!r}.")
        sign = np.asarray(sign, dtype=float)
        strength = np.asarray(strength, dtype=float)
        if sign.shape != strength.shape:
            raise ValueError("sign and strength must have the same shape.")
        self.n_variables, self.n_outputs = sign.shape
        self.grades = int(grades)
        self.spread = float(spread)
        self.combination = combination
        self.points = np.linspace(0.0, 1.0, int(referentials))
        self.scale = np.linspace(0.0, 1.0, self.grades)

        variables, levels, beliefs = [], [], []
        for i in range(self.n_variables):
            for j, value in enumerate(self.points):
                belief = np.zeros((self.n_outputs, self.grades))
                for o in range(self.n_outputs):
                    if sign[i, o] == 0 or strength[i, o] <= 0:
                        continue
                    position = value if sign[i, o] > 0 else 1.0 - value
                    belief[o] = _place(
                        position, float(np.clip(strength[i, o], 0.0, 1.0)), self.grades
                    )
                if belief.any():
                    variables.append(i)
                    levels.append(j)
                    beliefs.append(belief)
        self.variables = np.array(variables, dtype=int)
        self.levels = np.array(levels, dtype=int)
        self.beliefs = np.array(beliefs) if beliefs else np.zeros((0, self.n_outputs, self.grades))

    @property
    def n_rules(self) -> int:
        """Return how many rules the base holds."""
        return len(self.variables)

    def activations(self, designs: np.ndarray) -> np.ndarray:
        """Return each rule's normalised activation on each design."""
        designs = np.atleast_2d(np.asarray(designs, dtype=float))
        weights = np.zeros((len(designs), self.n_rules))
        for i in range(self.n_variables):
            mine = self.variables == i
            if not mine.any():
                continue
            membership = _memberships(designs[:, i], self.points, self.spread)
            weights[:, mine] = membership[:, self.levels[mine]]
        totals = weights.sum(axis=1, keepdims=True)
        return np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)

    def combine(self, designs: np.ndarray) -> np.ndarray:
        """Return the combined belief over grades, per output, per design.

        Rows need not sum to one. What is missing is the belief no rule was
        willing to commit.
        """
        designs = np.atleast_2d(np.asarray(designs, dtype=float))
        out = np.zeros((len(designs), self.n_outputs, self.grades))
        if self.n_rules == 0:
            return out
        weights = self.activations(designs)
        for o in range(self.n_outputs):
            beliefs = self.beliefs[:, o, :]
            if self.combination == "average":
                out[:, o, :] = np.clip(weights @ beliefs, 0.0, 1.0)
                continue
            out[:, o, :] = _evidential(weights, beliefs)
        return out

    def predict(self, designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the expected position of each output and the ignorance about it.

        Position is taken over the belief actually assigned, so that an output
        nobody spoke about sits in the middle with full ignorance rather than
        scoring badly.
        """
        combined = self.combine(designs)
        assigned = combined.sum(axis=2)
        expected = combined @ self.scale
        position = np.where(assigned > 1e-9, expected / np.maximum(assigned, 1e-9), 0.5)
        return position, np.clip(1.0 - assigned, 0.0, 1.0)

    def stop(self, threshold: float = 0.5) -> Callable[[np.ndarray], np.ndarray]:
        """Return a feasibility test read off the predicted violation.

        Zero where the rule base predicts a feasible design, positive beyond
        *threshold*. Used to stop a walk without evaluating any constraint.
        """

        def predicted_violation(designs: np.ndarray) -> np.ndarray:
            return np.maximum(self.predict(designs)[0][:, -1] - threshold, 0.0)

        return predicted_violation


def derived_directions(
    rule_base: RuleBase,
    seed: int,
    *,
    bases: int = 60,
    low: float = 0.25,
    high: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Return what the rule base itself says about which way each variable pushes each output.

    Finite differences of its own predictions, one variable at a time from
    many base points. Nothing here reads the table the rules were built from.

    Args:
        rule_base: The rule base to differentiate.
        seed: Seed for the base points.
        bases: How many base points.
        low: Lower setting of the varied variable.
        high: Upper setting of the varied variable.

    Returns:
        Sign and pull, each of shape ``(n_variables, n_outputs)``.
    """
    generator = np.random.default_rng(seed)
    points = generator.random((bases, rule_base.n_variables))
    change = np.zeros((rule_base.n_variables, rule_base.n_outputs))
    for i in range(rule_base.n_variables):
        lower, upper = points.copy(), points.copy()
        lower[:, i], upper[:, i] = low, high
        change[i] = (rule_base.predict(upper)[0] - rule_base.predict(lower)[0]).mean(axis=0)
    sign = np.sign(np.where(np.abs(change) > 1e-6, change, 0.0))
    magnitude = np.abs(change)
    totals = magnitude.sum(axis=0, keepdims=True)
    return sign, np.divide(magnitude, totals, out=np.zeros_like(magnitude), where=totals > 0)


def local_directions(
    rule_base: RuleBase, design: np.ndarray, *, delta: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Return which way each variable pushes each output around one design.

    The same finite differences as `derived_directions`, taken at one point
    instead of averaged over the box, so a rule that fires only in one corner
    changes the answer there. Nothing here reads anything but the rule base.

    Args:
        rule_base: The rule base to differentiate.
        design: Where to read, shape ``(n_variables,)`` on the unit cube.
        delta: Half-width of the difference per variable, clipped to the cube.

    Returns:
        Sign and pull, each of shape ``(n_variables, n_outputs)``.
    """
    design = np.asarray(design, dtype=float)
    n = rule_base.n_variables
    lower, upper = np.tile(design, (n, 1)), np.tile(design, (n, 1))
    lower[np.arange(n), np.arange(n)] = np.clip(design - delta, 0.0, 1.0)
    upper[np.arange(n), np.arange(n)] = np.clip(design + delta, 0.0, 1.0)
    change = rule_base.predict(upper)[0] - rule_base.predict(lower)[0]
    sign = np.sign(np.where(np.abs(change) > 1e-6, change, 0.0))
    magnitude = np.abs(change)
    totals = magnitude.sum(axis=0, keepdims=True)
    return sign, np.divide(magnitude, totals, out=np.zeros_like(magnitude), where=totals > 0)
