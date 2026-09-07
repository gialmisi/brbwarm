"""Reading a final population back to the engineer through their own rule base.

The interview recorded what the engineer believed before the search. Reading
the final population through the same rule base says which of those beliefs
the good designs bear out, which they do not, and what they add. Nothing here
writes to the rule base: the designs are explained by the interview, never
fed into it.

Four readings, named by the explanation types of Kamath and Liu as adapted
to multiobjective optimisation by Misitano and Miettinen:

* where the good designs are, per variable, against the model's range and
  the range the engineer explored (global);
* which stated effects hold among the good designs, with the share of
  designs that agree with each (global, with example-based support);
* what the rule base expected of chosen designs against what they are
  (local);
* one final design against the seed the engineer's knowledge would have
  built, read through the stated effects (contrastive).

The correlation "among the final designs" is the same rank correlation the
simulated engineer answered from, taken over the final designs only. Over
the engineer's history it reads as an effect; along a front it reads as a
trade-off among designs worth building, which is why it can differ in
strength from the engineer's word without the engineer being wrong about
the physics.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from brbwarm.config import EMOConfig, EngineerConfig
from brbwarm.glue.emo import nearest_lattice_size, run_emo
from brbwarm.glue.problem_adapter import as_desdeo_problem
from brbwarm.prior.combine import spearman_columns
from brbwarm.prior.history import design_history
from brbwarm.prior.interview import BANDS, WORDS, InterviewEngineer, InterviewRuleBase, level_of
from brbwarm.prior.walk import warm_start
from brbwarm.problem.boxed import BoxedProblem

# Verdicts on a stated effect among the final designs.
HELD, REVERSED, VANISHED = "held", "reversed", "vanished"

# The percentiles that bound where the good designs are.
RANGE_PERCENTILES = (5.0, 95.0)


@dataclass(frozen=True)
class Claim:
    """One stated effect read against the final designs."""

    variable: int
    output: int
    sign: int
    word: str
    correlation: float
    agree: float
    contradict: float
    verdict: str


@dataclass(frozen=True)
class Expectation:
    """What the rule base expected of one design against what it is."""

    levels: tuple[int, ...]
    expected: tuple[int, ...]
    actual: tuple[int, ...]
    expected_to_fail: bool
    objectives: tuple[float, ...]


@dataclass(frozen=True)
class Move:
    """One variable's change from seed to final design, read through a stated effect."""

    variable: int
    change: float
    output: int
    word: str
    expected_up: bool
    went_up: bool


@dataclass(frozen=True)
class Contrast:
    """A final design against the seed it grew from."""

    seed: np.ndarray
    seed_objectives: np.ndarray
    seed_feasible: bool
    final: np.ndarray
    final_objectives: np.ndarray
    moves: tuple[Move, ...]
    median_distance: float
    survived_share: float


@dataclass
class Explanation:
    """Everything the four readings produce for one arm."""

    engineer: InterviewEngineer
    rule_base: InterviewRuleBase
    designs: np.ndarray
    objectives: np.ndarray
    ranges: np.ndarray
    claims: list[Claim]
    unstated: list[tuple[int, int, float]]
    expectations: list[Expectation]
    agreement: np.ndarray
    contrast: Contrast | None
    picked: tuple[int, ...] = field(default_factory=tuple)


def good_design_ranges(
    designs: np.ndarray, percentiles: tuple[float, float] = RANGE_PERCENTILES
) -> np.ndarray:
    """Return, per variable, the range the good designs occupy on the unit cube.

    Args:
        designs: Feasible final designs, shape ``(count, n)``.
        percentiles: Lower and upper percentile bounding the range.

    Returns:
        Array of shape ``(n, 2)``.
    """
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    return np.percentile(designs, percentiles, axis=0).T


def claims_against_front(
    engineer: InterviewEngineer,
    designs: np.ndarray,
    objectives: np.ndarray,
    *,
    noticeable: float = 0.15,
    unstated: float = 0.3,
) -> tuple[list[Claim], list[tuple[int, int, float]]]:
    """Read every stated single effect against the final designs.

    A design agrees with an effect when it sits on the same side of the
    median in the variable and in the output as the effect says. The verdict
    is ``held`` when the correlation among the final designs has the stated
    sign and at least *noticeable* size, ``reversed`` when it has the other
    sign at that size, and ``vanished`` when it is smaller than anything the
    engineer would have claimed.

    Args:
        engineer: The answers.
        designs: Feasible final designs, shape ``(count, n)``.
        objectives: Their objective vectors, shape ``(count, m - 1)``.
        noticeable: Correlation below which an effect is not claimed.
        unstated: Correlation from which an effect the engineer never
            mentioned is reported.

    Returns:
        The claims, and the unstated effects as ``(variable, output, correlation)``.
    """
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    objectives = np.atleast_2d(np.asarray(objectives, dtype=float))
    rho = spearman_columns(designs, objectives)
    claims = []
    for i in range(engineer.n):
        for o in range(objectives.shape[1]):
            if engineer.sign[i, o] == 0:
                continue
            high_x = designs[:, i] > np.median(designs[:, i])
            high_f = objectives[:, o] > np.median(objectives[:, o])
            agree = (high_x == high_f) if engineer.sign[i, o] > 0 else (high_x != high_f)
            r = float(rho[i, o])
            if abs(r) < noticeable:
                verdict = VANISHED
            elif np.sign(r) == engineer.sign[i, o]:
                verdict = HELD
            else:
                verdict = REVERSED
            claims.append(
                Claim(
                    i,
                    o,
                    int(engineer.sign[i, o]),
                    str(engineer.words[i, o]),
                    r,
                    float(agree.mean()),
                    float(1.0 - agree.mean()),
                    verdict,
                )
            )
    missing = [
        (i, o, float(rho[i, o]))
        for i in range(engineer.n)
        for o in range(objectives.shape[1])
        if engineer.sign[i, o] == 0 and abs(rho[i, o]) >= unstated
    ]
    return claims, missing


def expectations(
    engineer: InterviewEngineer,
    rule_base: InterviewRuleBase,
    designs: np.ndarray,
    objectives: np.ndarray,
) -> tuple[list[Expectation], np.ndarray]:
    """Return what the rule base expected of every design against what it is.

    Bands are the engineer's own: low, middling and high are the tertiles
    of what they had seen, and the rule base's expected band is its
    predicted position rounded to the nearest of the three.

    Args:
        engineer: The answers, which carry the tertile cuts.
        rule_base: The rule base built from them.
        designs: Feasible final designs, shape ``(count, n)``.
        objectives: Their objective vectors, shape ``(count, m - 1)``.

    Returns:
        One expectation per design, and the agreement per output as a
        boolean array of shape ``(count, m - 1)``.
    """
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    objectives = np.atleast_2d(np.asarray(objectives, dtype=float))
    position, _ = rule_base.predict(designs)
    expected = np.clip(np.round(position[:, :-1] * 2), 0, 2).astype(int)
    actual = np.column_stack(
        [
            np.searchsorted(engineer.cuts[o], objectives[:, o], side="right")
            for o in range(objectives.shape[1])
        ]
    )
    failing = rule_base.stop()(designs) > 0
    levels = np.column_stack([level_of(designs[:, i]) for i in range(designs.shape[1])])
    rows = [
        Expectation(
            tuple(int(v) for v in levels[j]),
            tuple(int(v) for v in expected[j]),
            tuple(int(v) for v in actual[j]),
            bool(failing[j]),
            tuple(float(v) for v in objectives[j]),
        )
        for j in range(len(designs))
    ]
    return rows, expected == actual


def contrast_with_seed(
    engineer: InterviewEngineer,
    problem: BoxedProblem,
    seeds: np.ndarray,
    designs: np.ndarray,
    objectives: np.ndarray,
    *,
    minimum_change: float = 0.05,
) -> Contrast | None:
    """Pair the final design that moved most with the seed it grew from.

    Args:
        engineer: The answers.
        problem: The problem, to evaluate the seed.
        seeds: The walked initial population, shape ``(count, n)``.
        designs: Feasible final designs.
        objectives: Their objective vectors.
        minimum_change: A variable's change below which no sentence is made.

    Returns:
        The contrast, or ``None`` when there is nothing to pair.
    """
    seeds = np.atleast_2d(np.asarray(seeds, dtype=float))
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    if len(seeds) == 0 or len(designs) == 0:
        return None
    distance = np.linalg.norm(designs[:, None, :] - seeds[None, :, :], axis=2)
    nearest = distance.argmin(axis=1)
    j = int(np.argmax(distance.min(axis=1)))
    k = int(nearest[j])
    seed_objectives = np.asarray(problem.evaluate(seeds[k][None, :]))[0]
    seed_feasible = bool(problem.violations(seeds[k][None, :])[0] <= 0.0)
    moves = []
    for i in range(designs.shape[1]):
        change = float(designs[j, i] - seeds[k, i])
        if abs(change) < minimum_change:
            continue
        for o in range(objectives.shape[1]):
            if engineer.sign[i, o] == 0:
                continue
            moves.append(
                Move(
                    i,
                    change,
                    o,
                    str(engineer.words[i, o]),
                    bool(engineer.sign[i, o] * np.sign(change) > 0),
                    bool(objectives[j, o] > seed_objectives[o]),
                )
            )
    return Contrast(
        seed=seeds[k],
        seed_objectives=seed_objectives,
        seed_feasible=seed_feasible,
        final=designs[j],
        final_objectives=np.asarray(objectives[j], dtype=float),
        moves=tuple(moves),
        median_distance=float(np.median(distance.min(axis=1))),
        survived_share=float((distance.min(axis=1) < 1e-9).mean()),
    )


def explain(
    problem: BoxedProblem,
    seed: int,
    *,
    algorithm: str = "nsga3",
    population: int = 105,
    evaluations: int = 1050,
    engineer: EngineerConfig | None = None,
    bluffing: bool = False,
    population_seed_offset: int = 500_000,
    run_seed_offset: int = 530_000,
    base_seed: int = 0,
) -> Explanation:
    """Rerun one cell for one arm and read its final population back through the rule base.

    The seeding matches `brbwarm.harness.sweep`, so the designs explained
    are the ones the sweep produced for that seed.

    Args:
        problem: The problem, with its stored front available for nothing
            here; only its evaluation is used.
        seed: The repetition seed.
        algorithm: The optimizer.
        population: The population size asked for; resolved to the lattice.
        evaluations: The evaluation budget.
        engineer: The interview's settings, or the defaults.
        bluffing: Explain the bluffer's run instead of the honest engineer's.
        population_seed_offset: As in the sweep configuration.
        run_seed_offset: As in the sweep configuration.
        base_seed: As in the sweep configuration.

    Returns:
        The four readings for that arm.
    """
    settings = engineer or EngineerConfig()
    realised = nearest_lattice_size(population, problem.n_objectives)
    generator = np.random.default_rng(base_seed + population_seed_offset + seed)
    history_seed, engineer_seed, walk_seed, _ = (int(v) for v in generator.integers(2**32, size=4))
    past = design_history(problem, settings.history, history_seed)
    measured = np.column_stack(
        [np.asarray(problem.evaluate(past)), np.asarray(problem.violations(past))]
    )
    who = InterviewEngineer(
        past,
        measured,
        budget=settings.surprises,
        worst=settings.worst,
        ballpark=settings.ballpark,
        bluffing=bluffing,
        seed=engineer_seed,
    )
    rule_base = InterviewRuleBase(who)
    seeds = warm_start(
        rule_base, realised, walk_seed, delta=settings.delta, weights=settings.weights
    )
    record, _ = run_emo(
        problem=as_desdeo_problem(problem),
        initial_population=seeds,
        emo_config=EMOConfig(population_size=realised),
        budget=10 * (evaluations // realised + 1),
        seed=base_seed + run_seed_offset + seed,
        algorithm=algorithm,
        evaluations=evaluations,
    )
    last = record.filter(record["generation"] == record["generation"].max())
    designs = last.select([f"u_{i + 1}" for i in range(problem.n)]).to_numpy()
    feasible = np.asarray(problem.violations(designs)) <= 0.0
    designs = designs[feasible]
    objectives = (
        np.asarray(problem.evaluate(designs))
        if len(designs)
        else np.empty((0, problem.n_objectives))
    )
    claims, unstated = claims_against_front(who, designs, objectives)
    rows, agreement = expectations(who, rule_base, designs, objectives)
    order = np.argsort(objectives[:, 0]) if len(objectives) else np.array([], dtype=int)
    picked = (
        tuple(int(v) for v in (order[0], order[len(order) // 2], order[-1]))
        if len(order) >= 3
        else tuple(int(v) for v in order)
    )
    return Explanation(
        engineer=who,
        rule_base=rule_base,
        designs=designs,
        objectives=objectives,
        ranges=good_design_ranges(designs) if len(designs) else np.zeros((problem.n, 2)),
        claims=claims,
        unstated=unstated,
        expectations=rows,
        agreement=agreement,
        contrast=contrast_with_seed(who, problem, seeds, designs, objectives),
        picked=picked,
    )


def render(
    honest: Explanation,
    bluffer: Explanation | None,
    problem: BoxedProblem,
    *,
    variables: list[str] | None = None,
    outputs: list[str] | None = None,
    variable_scale: float = 1.0,
    variable_unit: str = "",
) -> str:
    """Render the readings as the Markdown the paper's example is drawn from.

    Args:
        honest: The honest engineer's readings.
        bluffer: The bluffer's, for the one-line comparison, or ``None``.
        problem: The problem, for its variable bounds.
        variables: Names for the variables, or the model's symbols.
        outputs: Names for the objectives, or the model's symbols.
        variable_scale: Factor applied to variables in the model's units
            for display, such as 1000 for millimetres from metres.
        variable_unit: Unit label shown after scaled variable values.

    Returns:
        Markdown text.
    """
    names = variables or [v.symbol for v in problem._original.variables]
    outs = outputs or [o.symbol for o in problem._original.objectives]
    who = honest.engineer
    lower, upper = problem._lower * variable_scale, problem._upper * variable_scale
    unit = f" {variable_unit}" if variable_unit else ""

    def units(x: np.ndarray) -> np.ndarray:
        return np.asarray(problem.to_units(x))[0] * variable_scale

    lines = ["# What the front tells the engineer", ""]
    lines.append(
        f"{len(honest.designs)} feasible final designs; {who.n} variables; {honest.rule_base.n_rules} rules from the interview."
    )
    lines += ["", "## Where the good designs are", ""]
    explored_differs = np.any(who.explored[:, 0] > 0.0) or np.any(who.explored[:, 1] < 1.0)
    head = (
        "| variable | range of the model | "
        + ("explored | " if explored_differs else "")
        + "good designs |"
    )
    lines.append(head)
    lines.append("|---|---|" + ("---|" if explored_differs else "") + "---|")
    good = np.column_stack(
        [units(honest.ranges[:, 0][None, :]), units(honest.ranges[:, 1][None, :])]
    )
    for i in range(who.n):
        row = f"| {names[i]} | {lower[i]:.3g} to {upper[i]:.3g}{unit} | "
        if explored_differs:
            explored = units(who.explored[i][None, :])
            row += f"{explored[0]:.3g} to {explored[1]:.3g}{unit} | "
        row += f"{good[i, 0]:.3g} to {good[i, 1]:.3g}{unit} |"
        lines.append(row)
    lines += ["", "## Which stated effects hold among the good designs", ""]
    lines.append(
        "| the engineer said | how often | among the final designs | agree | contradict | verdict |"
    )
    lines.append("|---|---|---|---|---|---|")
    for c in sorted(honest.claims, key=lambda c: -abs(c.correlation)):
        lines.append(
            f"| {names[c.variable]} {'raises' if c.sign > 0 else 'lowers'} {outs[c.output]} | {c.word} "
            f"| {c.correlation:.2f} | {c.agree:.0%} | {c.contradict:.0%} | {c.verdict} |"
        )
    if honest.unstated:
        said = "; ".join(
            f"{names[i]} goes with {'higher' if r > 0 else 'lower'} {outs[o]} ({r:.2f})"
            for i, o, r in honest.unstated
        )
        lines += ["", f"Effects the engineer never mentioned that shape the front: {said}."]
    counts = {v: sum(c.verdict == v for c in honest.claims) for v in (HELD, REVERSED, VANISHED)}
    lines += [
        "",
        f"Honest engineer: {counts[HELD]} held, {counts[REVERSED]} reversed, {counts[VANISHED]} vanished.",
    ]
    if bluffer is not None:
        b = {v: sum(c.verdict == v for c in bluffer.claims) for v in (HELD, REVERSED, VANISHED)}
        lines.append(
            f"Bluffer, the same interview answered at random: {b[HELD]} held, {b[REVERSED]} reversed, {b[VANISHED]} vanished."
        )
    lines += ["", "## What the rule base expected of three designs", ""]
    for j in honest.picked:
        e = honest.expectations[j]
        levels = ", ".join(f"{names[i]} {WORDS[e.levels[i]]}" for i in range(who.n))
        said = "; ".join(
            f"{outs[o]} expected {BANDS[e.expected[o]]}, is {BANDS[e.actual[o]]}"
            for o in range(len(outs))
        )
        lines.append(
            f"> {levels}: {said}; expected to fail: {'yes' if e.expected_to_fail else 'no'}."
        )
        lines.append(">")
    if len(honest.designs):
        matched = "; ".join(
            f"{outs[o]} {honest.agreement[:, o].sum()} of {len(honest.designs)}"
            for o in range(len(outs))
        )
        failing = sum(e.expected_to_fail for e in honest.expectations)
        lines.append(
            f"Expected band matched the outcome on {matched}; designs expected to fail but feasible: {failing}."
        )
    contrast = honest.contrast
    if contrast is not None:
        lines += ["", "## One design against the one the engineer would have built", ""]
        lines.append(
            f"{contrast.survived_share:.0%} of the seeds survived the run unchanged; the median design moved "
            f"{contrast.median_distance:.2f} on the unit cube. The pair that moved most:"
        )
        seed = units(contrast.seed[None, :])
        final = units(contrast.final[None, :])
        lines.append("")
        lines.append(
            "> Your knowledge would have built: "
            + ", ".join(f"{names[i]} {seed[i]:.3g}{unit}" for i in range(who.n))
            + f". You expected it to be buildable; it was {'' if contrast.seed_feasible else 'not'}."
        )
        lines.append(
            "> The optimiser arrived at: "
            + ", ".join(f"{names[i]} {final[i]:.3g}{unit}" for i in range(who.n))
            + ", at "
            + ", ".join(f"{outs[o]} {contrast.final_objectives[o]:.3g}" for o in range(len(outs)))
            + "."
        )
        for m in contrast.moves:
            lines.append(
                f"> {names[m.variable]} {'up' if m.change > 0 else 'down'} by {abs(m.change) * (upper[m.variable] - lower[m.variable]):.3g}{unit}: "
                f"you said {outs[m.output]} goes {'up' if m.expected_up else 'down'} ({m.word}); "
                f"it went {'up' if m.went_up else 'down'}."
            )
    lines += [
        "",
        "The correlation among the final designs is the rank correlation of the variable and the output over "
        "the feasible final designs, the same statistic the simulated engineer answered from over their own "
        "history. Over the history it reads as an effect; along the front it reads as a trade-off among "
        "designs worth building. The words always, usually and sometimes are the rule base's belief masses "
        "1.0, 0.7 and 0.4; the simulated engineer says always from a rank correlation of 0.6, usually from "
        "0.35, and sometimes down to 0.15, below which no effect is claimed.",
    ]
    return "\n".join(lines) + "\n"


def summary(explanation: Explanation) -> dict[str, Any]:
    """Return the readings' counts as plain numbers, for tests and provenance."""
    return {
        "designs": int(len(explanation.designs)),
        "rules": int(explanation.rule_base.n_rules),
        "claims": {
            v: sum(c.verdict == v for c in explanation.claims) for v in (HELD, REVERSED, VANISHED)
        },
        "unstated": len(explanation.unstated),
        "agreement": [int(v) for v in explanation.agreement.sum(axis=0)]
        if len(explanation.designs)
        else [],
        "moved": explanation.contrast.median_distance if explanation.contrast else None,
    }
