"""The interview of one repetition, written out as the engineer would have said it.

The transcript is the exhibit the paper draws its worked excerpt from: what
the engineer answered to each question, and the rules those answers became.
It is generated from the same seed derivation as the sweep, so the transcript
for a problem and seed is the interview behind that repetition's warm start.
Nothing here evaluates the problem beyond the design history the simulated
engineer answers from.
"""

from dataclasses import dataclass

import numpy as np

from brbwarm.config import EngineerConfig
from brbwarm.prior.history import design_history
from brbwarm.prior.interview import BANDS, WORDS, InterviewEngineer, InterviewRuleBase
from brbwarm.problem.boxed import BoxedProblem

FORMATS = ("latex", "markdown")


def interview(
    problem: BoxedProblem,
    seed: int,
    *,
    engineer: EngineerConfig | None = None,
    bluffing: bool = False,
    population_seed_offset: int = 500_000,
    base_seed: int = 0,
) -> tuple[InterviewEngineer, InterviewRuleBase]:
    """Return the engineer and rule base behind one repetition's warm start.

    The seeding matches `brbwarm.prior.arms.initial_population` as the sweep
    calls it, so the answers are the ones that seeded that repetition.

    Args:
        problem: The problem on the unit cube.
        seed: The repetition seed.
        engineer: The interview's settings, or the defaults.
        bluffing: Interview the bluffer instead of the honest engineer.
        population_seed_offset: As in the sweep configuration.
        base_seed: As in the sweep configuration.

    Returns:
        The answers and the rules made from them.
    """
    settings = engineer or EngineerConfig()
    generator = np.random.default_rng(base_seed + population_seed_offset + seed)
    history_seed, engineer_seed, _, _ = (int(v) for v in generator.integers(2**32, size=4))
    past = design_history(problem, settings.history, history_seed)
    measured = np.column_stack(
        [np.asarray(problem.evaluate(past)), np.asarray(problem.violations(past))]
    )
    who = InterviewEngineer(
        past,
        measured,
        budget=settings.surprises,
        ballpark=settings.ballpark,
        bluffing=bluffing,
        seed=engineer_seed,
    )
    return who, InterviewRuleBase(who)


@dataclass(frozen=True)
class Transcript:
    """The interview as rows of question and answer, then the rules as sentences."""

    answers: list[tuple[str, str]]
    rules: list[str]
    n_rules: int
    n_two_condition: int


def _number(value: float) -> str:
    """Format a value to three significant figures without an exponent where it can be avoided."""
    if value == 0.0:
        return "0"
    if 1e-3 <= abs(value) < 1e5:
        text = f"{value:.3g}"
        return text if "e" not in text else f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{value:.2e}"


def transcript(
    engineer: InterviewEngineer,
    rule_base: InterviewRuleBase,
    problem: BoxedProblem,
    *,
    variables: list[str] | None = None,
    outputs: list[str] | None = None,
    variable_scale: float = 1.0,
    variable_unit: str = "",
    output_scale: list[float] | None = None,
    output_unit: list[str] | None = None,
) -> Transcript:
    """Write out the answers and the rules in the engineer's words.

    Objectives are reported as the problem is minimised, which is how the
    engineer's scale was read; a maximised objective appears negated.

    Args:
        engineer: The answers.
        rule_base: The rules made from them.
        problem: The problem, for its variable bounds.
        variables: Names for the variables, or the model's symbols.
        outputs: Names for the objectives, or the model's symbols.
        variable_scale: Factor applied to variables in the model's units.
        variable_unit: Unit label after scaled variable values.
        output_scale: One factor per objective, or none.
        output_unit: One unit label per objective, or none.

    Returns:
        The transcript.

    Raises:
        ValueError: If a list of names, factors or units has the wrong length.
    """
    n, m = engineer.n, engineer.m
    names = variables or [v.symbol for v in problem._original.variables]
    outs = outputs or [o.symbol for o in problem._original.objectives]
    scales = output_scale or [1.0] * (m - 1)
    units = output_unit or [""] * (m - 1)
    for what, values, wanted in (
        ("variables", names, n),
        ("outputs", outs, m - 1),
        ("output_scale", scales, m - 1),
        ("output_unit", units, m - 1),
    ):
        if len(values) != wanted:
            raise ValueError(f"{what} must have {wanted} entries, got {len(values)}.")
    everything = [*outs, "failure"]
    vunit = f" {variable_unit}" if variable_unit else ""
    ounits = [f" {u}" if u else "" for u in units]

    def in_units(row: np.ndarray) -> np.ndarray:
        return np.asarray(problem.to_units(row))[0] * variable_scale

    low, high = in_units(engineer.explored[:, 0]), in_units(engineer.explored[:, 1])
    lower, upper = problem._lower * variable_scale, problem._upper * variable_scale
    answers = [
        ("Attempts", f"{engineer.attempts}, of which {engineer.failures} failed."),
        (
            "Explored",
            "; ".join(
                f"{names[i]} {_number(low[i])} to {_number(high[i])}{vunit}"
                + (
                    " (the whole range)"
                    if np.isclose(low[i], lower[i]) and np.isclose(high[i], upper[i])
                    else ""
                )
                for i in range(n)
            )
            + ".",
        ),
        (
            "Scale",
            "; ".join(
                f"{outs[o]} low below {_number(engineer.cuts[o, 0] * scales[o])}{ounits[o]}, "
                f"middling to {_number(engineer.cuts[o, 1] * scales[o])}{ounits[o]}, high above"
                for o in range(m - 1)
            )
            + ".",
        ),
    ]
    if engineer.ballpark_form == "centre":
        centres = []
        for o in range(m - 1):
            spoken = [
                int(engineer.ballpark[i, 1, o]) for i in range(n) if engineer.ballpark[i, 1, o] >= 0
            ]
            if spoken:
                centres.append(f"{outs[o]} {BANDS[spoken[0]]}")
        answers.append(("Ballpark", ("; ".join(centres) + ".") if centres else "Not asked."))
    effects = []
    for i in range(n):
        said = [
            f"{everything[o]} {'up' if engineer.sign[i, o] > 0 else 'down'} ({engineer.words[i, o]})"
            for o in range(m)
            if engineer.sign[i, o] != 0
        ]
        if said:
            effects.append(f"{names[i]}: " + ", ".join(said))
    answers.append(("Single effects", ("; ".join(effects) + ".") if effects else "None."))
    answers.append(
        (
            "Repair",
            (", then ".join(names[i] for i in engineer.repair_order) + ".")
            if engineer.repair_order
            else "None named.",
        )
    )
    surprises = []
    for s in engineer.surprises:
        (i, k), (a, b) = s.variables, s.levels
        outcome = ", ".join(f"{everything[o]} {BANDS[s.bands[o]]}" for o in s.mentioned)
        surprises.append(f"{WORDS[a]} {names[i]} and {WORDS[b]} {names[k]}: {outcome}")
    answers.append(("Surprises", ("; ".join(surprises) + ".") if surprises else "None."))

    rules = []
    for antecedent, belief in zip(rule_base.antecedents, rule_base.beliefs, strict=True):
        conditions = " and ".join(
            f"{names[i]} is {WORDS[level]}" for i, level in antecedent.items()
        )
        said = []
        for o in range(m):
            if belief[o].any():
                band = int(belief[o].argmax())
                said.append(f"{everything[o]} {BANDS[band]} ({belief[o, band]:.1f})")
        rules.append(f"If {conditions}: " + ", ".join(said) + ".")
    two = sum(len(a) == 2 for a in rule_base.antecedents)
    return Transcript(answers, rules, rule_base.n_rules, two)


def _latex_text(text: str) -> str:
    """Escape the characters LaTeX treats specially in plain text."""
    for char, escaped in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        text = text.replace(char, escaped)
    return text


def render(
    record: Transcript,
    *,
    fmt: str = "latex",
    title: str = "The interview and the rules it became.",
    label: str = "tab:transcript",
) -> str:
    """Render the transcript as a LaTeX table or a Markdown table.

    Args:
        record: The transcript.
        fmt: One of `FORMATS`.
        title: The caption (LaTeX) or heading (Markdown).
        label: The LaTeX label.

    Returns:
        The text.

    Raises:
        ValueError: If the format is unknown.
    """
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}.")
    count = (
        f"{record.n_rules}: {record.n_rules - record.n_two_condition} with one condition, "
        f"{record.n_two_condition} with two."
    )
    if fmt == "markdown":
        lines = [f"# {title}", "", "| question | answer |", "|---|---|"]
        lines += [f"| {q} | {a} |" for q, a in record.answers]
        lines += [f"| Rules | {count} |"]
        lines += [f"| | {rule} |" for rule in record.rules]
        return "\n".join(lines) + "\n"
    lines = [
        "% Generated by `brbwarm transcript`; do not edit by hand.",
        r"\begin{table}[t]",
        rf"\caption{{{_latex_text(title)}}}",
        rf"\label{{{label}}}",
        r"\footnotesize",
        r"\begin{tabular}{@{}p{0.16\textwidth}p{0.82\textwidth}@{}}",
        r"\hline",
    ]
    lines += [f"{_latex_text(q)} & {_latex_text(a)} \\\\" for q, a in record.answers]
    lines += [r"\hline", f"Rules & {_latex_text(count)} \\\\"]
    lines += [f" & {_latex_text(rule)} \\\\" for rule in record.rules]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"
