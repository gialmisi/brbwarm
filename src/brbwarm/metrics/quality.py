"""Measuring what a prior actually knows, against the oracle.

The quantitative quality axis every benefit curve is plotted against. What a
prior was *asked* for and what it *demonstrably has* are different things, and
only the second is shown on an axis: a generator asked for quality 0.67 may land
elsewhere once dominance has been accounted for, and a partially covering prior can only
be scored on the variables it speaks about.

That last point is why the oracle's cells are projected onto the prior's
addressed variables before comparison. A prior that says "the key variables I
know about should all be low" is right about what it claims, even though it
leaves others unmentioned; scoring it against the full pattern would punish it
for silence instead of error.

The consequence is that **precision and recall are conditional on coverage and
must be read beside it**. Scored on its own terms, a prior naming all three bands
of a single variable is trivially right about that variable and earns a perfect
score while knowing nothing; the flat prior used as a control is exactly this
case, and reports ``measured_coverage`` near zero to say so. Neither number is
meaningful alone.
"""

from collections.abc import Collection, Iterable

from brbwarm.prior.rules import Referential

# A referential pattern keyed by the variable it constrains.
Cell = tuple[tuple[int, Referential], ...]


def project(cell: tuple[Referential, ...], variables: Iterable[int]) -> Cell:
    """Restrict a positional oracle cell to the variables a prior addresses.

    Args:
        cell: A referential value per key variable, in index order.
        variables: The variable indices to keep.

    Returns:
        The pattern over those variables, keyed by index.

    Raises:
        IndexError: If a requested variable lies outside *cell*.
    """
    return tuple((variable, cell[variable]) for variable in sorted(variables))


def project_all(cells: Iterable[tuple[Referential, ...]], variables: Iterable[int]) -> set[Cell]:
    """Project every cell onto *variables*, collapsing any that coincide."""
    kept = list(variables)
    return {project(cell, kept) for cell in cells}


def cell_overlap(believed: Collection[Cell], truly_efficient: Collection[Cell]) -> dict[str, float]:
    """Return precision, recall, and F1 of believed against truly efficient cells.

    Args:
        believed: Cells the prior believes efficient.
        truly_efficient: Cells that really are, projected onto the same variables.

    Returns:
        Mapping with ``precision``, ``recall``, ``f1``, and the counts they came
        from. Precision is ``0.0`` when the prior believes nothing, and recall
        ``0.0`` when there is nothing to find.
    """
    found = set(believed)
    wanted = set(truly_efficient)
    hits = len(found & wanted)

    precision = hits / len(found) if found else 0.0
    recall = hits / len(wanted) if wanted else 0.0
    denominator = precision + recall
    f1 = 2 * precision * recall / denominator if denominator > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "believed_cells": float(len(found)),
        "efficient_cells": float(len(wanted)),
        "correct_cells": float(hits),
    }


def score_prior(prior: object, family: object) -> dict[str, float]:
    """Score a prior's believed-efficient cells against a problem's oracle.

    Args:
        prior: A :class:`~brbwarm.prior.brb.BRBPrior`.
        family: The :class:`~brbwarm.problem.family.ProblemFamily` it refers to.

    Returns:
        The overlap measures, plus the coverage the prior actually achieved.
    """
    believed = prior.believed_efficient_cells()  # type: ignore[attr-defined]
    # What the prior mentions
    addressed = prior.rule_set.addressed_variables  # type: ignore[attr-defined]
    truly_efficient = project_all(family.efficient_cells(), addressed)  # type: ignore[attr-defined]

    scores = cell_overlap(believed, truly_efficient)
    scores["measured_coverage"] = prior.rule_set.coverage(family.key_variables)  # type: ignore[attr-defined]
    scores["addressed_variables"] = float(len(addressed))
    return scores
