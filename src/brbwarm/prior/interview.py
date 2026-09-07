"""A rule base built solely from what an engineer answers in an interview.

The interview is structured after Afsar, Silvennoinen and Miettinen (EMO 2023),
whose question list serves stakeholders who do not yet have a formulated
problem. Here the engineer already has the problem and the questions ask how
it behaves. Every question is about past attempts, never about wants, so the
answers would be the same whatever the engineer wished for. The control at the
end checks exactly that.

The questions, and what each yields:

Vocabulary
    For each variable, what would you call low, typical and high?
    Three levels per variable, on the variable's own range.
Explored ranges
    Which ranges of each variable have you actually tried?
    Where the rules apply with full belief. Outside, belief fades to ignorance.
Attempts
    How many designs have you evaluated, and how many failed?
    The failure count calibrates the feasibility stop.
Single effects
    If you raise a variable a little, which outputs move, and which way?
    Out of ten attempts, how many would contradict that?
    One rule per variable and level, with a belief in three words.
Ballpark
    Of everything you evaluated, which third would you call low, middling and
    high for each output? Where did each output mostly land?
    One band per output on the engineer's observed scale, not on an
    aspiration. The stated direction of each effect orders the levels around
    it. The longer form, one band per variable and level, is kept as an
    input: the two disagreed on half the levels, since a band is coarser than
    a direction, and the short form asks a fifth as many questions.
Repair
    When a design fails, what do you change first? And second?
    The order in which variables are trusted to restore feasibility.
Worst designs
    Which designs were the worst you built, poor on everything at once?
    The attempts that most of the others beat on every output, each as one
    rule naming every variable's level and every output's band. A report of
    what happened, the same whatever the engineer wanted. Off by default.
Surprises
    Which combinations of two settings behaved differently from what the
    single effects would suggest? Which combinations failed, or cannot be
    built or run, regardless of cost?
    Up to a small budget of two-condition rules, each naming only the outputs
    that surprised.
Control
    Would any answer change if the client cared more about one output than
    another? An answer that would is a preference, and is dropped.

The simulated engineer answers from a design history, which stands in for
their memory. Every answer is coarse, as a person's would be: three-level
words, a frequency in three words, a band, a count. The engineer keeps no
copy of the history once the answers are given, so no raw value can reach the
rule base, and nothing from any optimisation run does.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from brbwarm.prior.directional import _evidential, _memberships
from brbwarm.prior.engineer import spearman_columns

# The three words of every vocabulary, on the unit interval.
LEVELS = np.array([0.0, 0.5, 1.0])
WORDS = ("low", "typical", "high")

# How often a statement holds, as belief mass.
FREQUENCY = {"always": 1.0, "usually": 0.7, "sometimes": 0.4}

# The engineer's bands for an output, as positions on its observed range.
BANDS = ("low", "middling", "high")

# How an output's observed values are divided into the three bands.
SCALES = ("tertiles", "range")

# How the ballpark question is asked: one band per output over every attempt,
# or one band per variable and level.
BALLPARKS = ("centre", "levels")


def level_of(values: np.ndarray, lower: float = 0.0, upper: float = 1.0) -> np.ndarray:
    """Return the word each value gets: thirds of the range, as 0, 1, 2."""
    span = max(upper - lower, 1e-12)
    return np.minimum((3 * (np.asarray(values, dtype=float) - lower) / span).astype(int), 2)


def _frequency_word(consistency: float) -> str:
    """Turn how consistently an effect held into one of three words."""
    if consistency >= 0.6:
        return "always"
    if consistency >= 0.35:
        return "usually"
    return "sometimes"


@dataclass(frozen=True)
class Surprise:
    """One two-condition statement: when *variables* sit at *levels*, the *mentioned* outputs land in *bands*."""

    variables: tuple[int, int]
    levels: tuple[int, int]
    bands: tuple[int, ...]
    mentioned: tuple[int, ...]
    support: int


@dataclass(frozen=True)
class WorstDesign:
    """One attempt the engineer remembers as poor on everything: its level words and its bands."""

    levels: tuple[int, ...]
    bands: tuple[int, ...]
    beaten_by: int


class InterviewEngineer:
    """The engineer's answers, simulated from a design history.

    Args:
        history: Past attempts, shape ``(count, n)`` on the unit cube.
        measured: What each attempt gave, shape ``(count, m)``: objectives
            first, violation last, positive where the attempt failed.
        budget: How many surprises the engineer states at most.
        noticeable: Rank correlation below which no effect is claimed.
        support: Attempts a combination needs before it is spoken about.
        share: Share of those attempts that must agree for a surprise to count.
        scale: How the engineer divides an output into low, middling and high:
            ``"tertiles"`` of the values seen, or thirds of the ``"range"`` seen.
            One extreme attempt stretches the second and silences the rules
            about that output, which is a scale a person would not use, but
            it is kept as an input so the choice can be swept.
        ballpark: ``"centre"`` asks one band per output and lets the stated
            direction order the levels; ``"levels"`` asks one band per
            variable and level.
        worst: How many of their worst designs the engineer names, from zero.
        bluffing: Answer the same questions at random: the same claims in the
            same places, with directions, frequency words and bands drawn by
            chance. The control for the form of the knowledge. Counts and
            explored ranges are kept, since they are the form, not the content.
        seed: Seed for the bluffing draws.

    Raises:
        ValueError: If the shapes do not match or there are too few attempts.
    """

    def __init__(
        self,
        history: np.ndarray,
        measured: np.ndarray,
        *,
        budget: int = 5,
        noticeable: float = 0.15,
        support: int = 6,
        share: float = 0.7,
        scale: str = "tertiles",
        ballpark: str = "centre",
        worst: int = 0,
        bluffing: bool = False,
        seed: int = 0,
    ) -> None:
        """Answer every question from the history."""
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}, got {scale!r}.")
        if ballpark not in BALLPARKS:
            raise ValueError(f"ballpark must be one of {BALLPARKS}, got {ballpark!r}.")
        if worst < 0:
            raise ValueError(f"worst must be non-negative, got {worst}.")
        x = np.asarray(history, dtype=float)
        y = np.asarray(measured, dtype=float)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
            raise ValueError("history and measured must be 2-D with one row per attempt.")
        if len(x) < 10:
            raise ValueError(f"An engineer needs at least 10 attempts to speak from, got {len(x)}.")
        if budget < 0:
            raise ValueError(f"budget must be non-negative, got {budget}.")
        self.n, self.m = x.shape[1], y.shape[1]
        self.ballpark_form = ballpark
        self.bluffing = bool(bluffing)
        chance = np.random.default_rng(seed)
        self.attempts = len(x)
        self.failures = int((y[:, -1] > 0.0).sum())

        # Explored ranges, spoken to the nearest tenth, widened outward.
        self.explored = np.column_stack(
            [np.floor(x.min(axis=0) * 10) / 10, np.ceil(x.max(axis=0) * 10) / 10]
        ).clip(0.0, 1.0)

        # The engineer's scale per output: the lowest, middle and highest third
        # of what they have seen, so one extreme attempt does not stretch the
        # scale. Failure is pass or fail.
        if scale == "tertiles":
            self.cuts = np.array(
                [np.quantile(y[:, o], [1.0 / 3.0, 2.0 / 3.0]) for o in range(self.m - 1)]
            )
        else:
            low, high = y[:, : self.m - 1].min(axis=0), y[:, : self.m - 1].max(axis=0)
            self.cuts = np.column_stack([low + (high - low) / 3.0, low + 2.0 * (high - low) / 3.0])
        bands = np.column_stack(
            [np.searchsorted(self.cuts[o], y[:, o], side="right") for o in range(self.m - 1)]
            + [(y[:, -1] > 0.0).astype(int) * 2]
        )
        levels = np.column_stack([level_of(x[:, i]) for i in range(self.n)])

        # Single effects: direction, and how often it held, in three words.
        rho = spearman_columns(x, y)
        noticed = np.abs(rho) >= noticeable
        if bluffing:
            # As many claims, in the same places, with the content drawn by
            # chance: the direction, and how often it is said to hold.
            self.sign = np.where(noticed, chance.choice([-1.0, 1.0], size=rho.shape), 0.0)
            spoken = chance.choice(list(FREQUENCY), size=rho.shape)
        else:
            self.sign = np.sign(np.where(noticed, rho, 0.0))
        self.words = np.empty(rho.shape, dtype=object)
        self.frequency = np.zeros(rho.shape)
        for i in range(self.n):
            for o in range(self.m):
                if self.sign[i, o] == 0:
                    self.words[i, o] = ""
                    continue
                self.words[i, o] = spoken[i, o] if bluffing else _frequency_word(abs(rho[i, o]))
                self.frequency[i, o] = FREQUENCY[self.words[i, o]]

        # Repair: what to change first when a design fails. Trust follows the order.
        claimed = np.flatnonzero(self.sign[:, -1] != 0)
        if bluffing:
            claimed = chance.permutation(claimed)
        self.repair_order = tuple(int(i) for i in claimed[np.argsort(-np.abs(rho[claimed, -1]))])
        for rank, i in enumerate(self.repair_order):
            self.frequency[i, -1] = max(self.frequency[i, -1] * 0.85**rank, FREQUENCY["sometimes"])

        # Ballpark: where each output mostly landed. In the short form one
        # band per output, over every attempt, and the stated direction places
        # the levels around it. In the long form one band per variable and
        # level, spoken only about levels tried often enough.
        self.ballpark = np.full((self.n, 3, self.m), -1, dtype=int)
        if ballpark == "centre":
            centre = np.round(bands.mean(axis=0)).astype(int)
            if bluffing:
                centre = chance.integers(0, 3, size=self.m)
            for i in range(self.n):
                for o in range(self.m):
                    if self.sign[i, o] == 0:
                        continue
                    for level in range(3):
                        self.ballpark[i, level, o] = int(
                            np.clip(centre[o] + self.sign[i, o] * (level - 1), 0, 2)
                        )
        else:
            for i in range(self.n):
                for level in range(3):
                    rows = levels[:, i] == level
                    if rows.sum() >= support:
                        self.ballpark[i, level] = np.round(bands[rows].mean(axis=0)).astype(int)
            if bluffing:
                spoken_about = self.ballpark >= 0
                self.ballpark = np.where(
                    spoken_about, chance.integers(0, 3, size=self.ballpark.shape), -1
                )

        # Surprises: combinations whose outcome differed from what the single effects suggest.
        candidates: list[tuple[float, Surprise]] = []
        for i, k in combinations(range(self.n), 2):
            for a in range(3):
                for b in range(3):
                    rows = (levels[:, i] == a) & (levels[:, k] == b)
                    count = int(rows.sum())
                    if count < support:
                        continue
                    seen = bands[rows]
                    modal = np.array(
                        [np.bincount(seen[:, o], minlength=3).argmax() for o in range(self.m)]
                    )
                    agreement = np.array([(seen[:, o] == modal[o]).mean() for o in range(self.m)])
                    expected = np.full(self.m, np.nan)
                    for o in range(self.m):
                        known = [
                            self.ballpark[v, level, o]
                            for v, level in ((i, a), (k, b))
                            if self.ballpark[v, level, o] >= 0
                        ]
                        if known:
                            expected[o] = np.mean(known)
                    gap = np.where(np.isfinite(expected), np.abs(modal - expected), 0.0)
                    mentioned = [
                        o for o in range(self.m) if gap[o] >= 1.0 and agreement[o] >= share
                    ]
                    failed = float((y[rows, -1] > 0.0).mean())
                    if failed >= 0.9 and (self.m - 1) not in mentioned:
                        mentioned.append(self.m - 1)
                        modal[self.m - 1] = 2
                    if not mentioned:
                        continue
                    score = (float(gap.max()) + (2.0 if failed >= 0.9 else 0.0)) * min(count, 10)
                    candidates.append(
                        (
                            score,
                            Surprise(
                                (i, k),
                                (a, b),
                                tuple(int(v) for v in modal),
                                tuple(mentioned),
                                count,
                            ),
                        )
                    )
        candidates.sort(key=lambda item: -item[0])
        self.surprises: tuple[Surprise, ...] = tuple(
            surprise for _, surprise in candidates[:budget]
        )
        if bluffing:
            self.surprises = tuple(
                Surprise(
                    s.variables,
                    s.levels,
                    tuple(int(b) for b in np.asarray(chance.integers(0, 3, size=len(s.bands)))),
                    s.mentioned,
                    s.support,
                )
                for s in self.surprises
            )

        # Worst designs: the attempts beaten on every objective by the most
        # others. Failure is not an objective here; a design can be poor and
        # feasible, and the band it gets for failure says which it was.
        objectives = y[:, : self.m - 1]
        beaten_by = np.array(
            [
                int(
                    (
                        np.all(objectives <= objectives[j], axis=1)
                        & np.any(objectives < objectives[j], axis=1)
                    ).sum()
                )
                for j in range(len(objectives))
            ]
        )
        self.worst: tuple[WorstDesign, ...] = tuple(
            WorstDesign(
                tuple(int(v) for v in levels[j]),
                tuple(int(b) for b in bands[j]),
                int(beaten_by[j]),
            )
            for j in np.argsort(-beaten_by, kind="stable")[:worst]
            if beaten_by[j] > 0
        )
        if bluffing:
            self.worst = tuple(
                WorstDesign(
                    tuple(int(v) for v in np.asarray(chance.integers(0, 3, size=self.n))),
                    tuple(int(b) for b in np.asarray(chance.integers(0, 3, size=self.m))),
                    w.beaten_by,
                )
                for w in self.worst
            )

    @property
    def claimed(self) -> int:
        """Return how many single effects the engineer stated."""
        return int((self.sign != 0).sum())

    def sentences(self) -> list[str]:
        """Return the answers as the sentences an engineer would say."""
        out = []
        for i in range(self.n):
            for o in range(self.m):
                if self.sign[i, o] != 0:
                    what = "failure" if o == self.m - 1 else f"f_{o + 1}"
                    way = "up" if self.sign[i, o] > 0 else "down"
                    out.append(f"Raising x_{i + 1} moves {what} {way} ({self.words[i, o]}).")
        for surprise in self.surprises:
            i, k = surprise.variables
            a, b = surprise.levels
            said = ", ".join(
                f"{'failure' if o == self.m - 1 else f'f_{o + 1}'} is {BANDS[surprise.bands[o]]}"
                for o in surprise.mentioned
            )
            out.append(f"When x_{i + 1} is {WORDS[a]} and x_{k + 1} is {WORDS[b]}: {said}.")
        for design in self.worst:
            where = ", ".join(f"x_{i + 1} {WORDS[level]}" for i, level in enumerate(design.levels))
            what = ", ".join(
                f"{'failure' if o == self.m - 1 else f'f_{o + 1}'} {BANDS[band]}"
                for o, band in enumerate(design.bands)
            )
            out.append(f"A poor design: {where}; {what}.")
        out.append(f"{self.failures} of {self.attempts} attempts failed.")
        return out


class InterviewRuleBase:
    """Rules with one or two conditions and band consequents, from the interview.

    A single-effect rule says: when ``x_i`` is at a level, each output the
    engineer spoke about lands in the band they named, with the belief of the
    frequency word. A surprise says the same for two conditions at once, and
    names only the outputs that surprised. A worst design names every variable
    and every output. Outside the explored ranges, belief fades to ignorance,
    so the rule base knows where its author stops knowing.

    Args:
        engineer: The answers.
        spread: Width of a level's membership, in levels.
        specificity: Weight of a two-condition rule against a one-condition
            one. A rule naming every variable weighs that many times one.
    """

    def __init__(
        self, engineer: InterviewEngineer, *, spread: float = 0.6, specificity: float = 2.0
    ) -> None:
        """Turn the answers into rules."""
        self.n_variables, self.n_outputs = engineer.n, engineer.m
        self.spread = float(spread)
        self.explored = np.asarray(engineer.explored, dtype=float)
        self.scale = np.array([0.0, 0.5, 1.0])
        antecedents: list[dict[int, int]] = []
        thetas: list[float] = []
        beliefs: list[np.ndarray] = []
        for i in range(self.n_variables):
            for level in range(3):
                belief = np.zeros((self.n_outputs, 3))
                for o in range(self.n_outputs):
                    band = self._band(engineer, i, level, o)
                    if band < 0:
                        continue
                    belief[o, band] = engineer.frequency[i, o]
                if belief.any():
                    antecedents.append({i: level})
                    thetas.append(1.0)
                    beliefs.append(belief)
        for surprise in engineer.surprises:
            belief = np.zeros((self.n_outputs, 3))
            mass = FREQUENCY["always"] if surprise.support >= 10 else FREQUENCY["usually"]
            for o in surprise.mentioned:
                belief[o, surprise.bands[o]] = mass
            antecedents.append(dict(zip(surprise.variables, surprise.levels, strict=True)))
            thetas.append(float(specificity))
            beliefs.append(belief)
        for design in engineer.worst:
            belief = np.zeros((self.n_outputs, 3))
            for o, band in enumerate(design.bands):
                belief[o, band] = FREQUENCY["always"]
            antecedents.append(dict(enumerate(design.levels)))
            thetas.append(float(self.n_variables))
            beliefs.append(belief)
        self.antecedents = antecedents
        self.theta = np.array(thetas)
        self.beliefs = np.array(beliefs) if beliefs else np.zeros((0, self.n_outputs, 3))

    @staticmethod
    def _band(engineer: InterviewEngineer, i: int, level: int, o: int) -> int:
        """Return the band a single-effect rule asserts for output *o* at *level*, or -1.

        The ballpark answer places the band. When the engineer stated a
        direction but the ballpark is the same at every level, the bands are
        too coarse to show it, and the stated direction orders the levels
        around that band instead. Without this a stated claim was silently
        dropped whenever its effect stayed within one band.
        """
        if engineer.sign[i, o] == 0:
            return -1
        bands = [int(engineer.ballpark[i, lv, o]) for lv in range(3)]
        known = [b for b in bands if b >= 0]
        if len(known) >= 2 and len(set(known)) == 1:
            return int(np.clip(known[0] + engineer.sign[i, o] * (level - 1), 0, 2))
        return bands[level]

    @property
    def n_rules(self) -> int:
        """Return how many rules the base holds."""
        return len(self.antecedents)

    def activations(self, designs: np.ndarray) -> np.ndarray:
        """Return each rule's normalised activation on each design."""
        designs = np.atleast_2d(np.asarray(designs, dtype=float))
        member = [_memberships(designs[:, i], LEVELS, self.spread) for i in range(self.n_variables)]
        weights = np.ones((len(designs), self.n_rules))
        for r, antecedent in enumerate(self.antecedents):
            for i, level in antecedent.items():
                weights[:, r] *= member[i][:, level]
            weights[:, r] *= self.theta[r]
        totals = weights.sum(axis=1, keepdims=True)
        return np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)

    def coverage(self, designs: np.ndarray) -> np.ndarray:
        """Return how far inside the explored ranges each design sits, from one down to zero."""
        designs = np.atleast_2d(np.asarray(designs, dtype=float))
        low, high = self.explored[:, 0], self.explored[:, 1]
        outside = np.maximum(np.maximum(low[None, :] - designs, designs - high[None, :]), 0.0)
        sigma = max(self.spread * 0.25, 1e-6)
        return np.prod(np.exp(-0.5 * (outside / sigma) ** 2), axis=1)

    def combine(self, designs: np.ndarray) -> np.ndarray:
        """Return the combined belief over bands, per output, per design.

        Rows need not sum to one. What is missing is what no rule committed
        to, and what the engineer never explored.
        """
        designs = np.atleast_2d(np.asarray(designs, dtype=float))
        out = np.zeros((len(designs), self.n_outputs, 3))
        if self.n_rules == 0:
            return out
        weights = self.activations(designs)
        inside = self.coverage(designs)[:, None]
        for o in range(self.n_outputs):
            out[:, o, :] = _evidential(weights, self.beliefs[:, o, :]) * inside
        return out

    def predict(self, designs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the expected band position of each output and the ignorance about it."""
        combined = self.combine(designs)
        assigned = combined.sum(axis=2)
        expected = combined @ self.scale
        position = np.where(assigned > 1e-9, expected / np.maximum(assigned, 1e-9), 0.5)
        return position, np.clip(1.0 - assigned, 0.0, 1.0)

    def stop(self, threshold: float = 0.5) -> Callable[[np.ndarray], np.ndarray]:
        """Return a feasibility test read off the predicted failure: zero where the design is expected to pass."""

        def predicted_violation(designs: np.ndarray) -> np.ndarray:
            return np.maximum(self.predict(designs)[0][:, -1] - threshold, 0.0)

        return predicted_violation

    def calibrated_threshold(
        self, engineer: InterviewEngineer, seed: int, *, raw_share: float = 0.3, probes: int = 2000
    ) -> float:
        """Return the stop threshold at which the predicted failure rate matches the stated one.

        Every failure in the engineer's history came from raw attempts, which
        were *raw_share* of it, so the rate of failure over the whole space is
        about ``failures / (raw_share * attempts)``. The threshold is the
        quantile of the predicted failure on unevaluated random designs that
        reproduces that rate.
        """
        rate = min(engineer.failures / max(raw_share * engineer.attempts, 1.0), 0.99)
        probe = np.random.default_rng(seed).random((probes, self.n_variables))
        predicted = self.predict(probe)[0][:, -1]
        return float(np.quantile(predicted, 1.0 - rate))

    def sentences(self) -> list[str]:
        """Return every rule as a sentence."""
        out = []
        for antecedent, belief in zip(self.antecedents, self.beliefs, strict=True):
            conditions = " and ".join(
                f"x_{i + 1} is {WORDS[level]}" for i, level in antecedent.items()
            )
            said = []
            for o in range(self.n_outputs):
                if belief[o].any():
                    band = int(belief[o].argmax())
                    what = "failure" if o == self.n_outputs - 1 else f"f_{o + 1}"
                    said.append(f"{what} is {BANDS[band]} ({belief[o, band]:.1f})")
            out.append(f"If {conditions}: " + ", ".join(said) + ".")
        return out
