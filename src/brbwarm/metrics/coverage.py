"""Indicators that compare two sets to each other, and designs to the reference designs.

Hypervolume and IGD both score a population against the reference front as the
standard. IGD cannot reward a run for finding points beyond the reference, and
hypervolume rewards it silently. Neither compares two runs to each other, and
neither looks at decision vectors. These two do.

Set coverage is Zitzler's C metric: the share of one set dominated by the
other. Between the warm and cold final populations of one seed it says which
found solutions the other did not reach. Against the reference front it says
whether a run found solutions better than the stored front, which a front
approximated in a few hundred generations leaves room for.

Design novelty uses what the stored fronts carry that most do not: the decision
vectors that produced them. The distance from each final design to the nearest
reference design says whether a run found different designs, which no
objective space indicator can, since two designs can land on the same
objective point.
"""

import numpy as np
import polars as pl

from brbwarm.metrics.convergence import feasible_only, objective_columns


def dominates(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return, for each row of *b*, whether some row of *a* dominates it.

    Minimisation throughout: a row dominates another when it is no worse on
    every objective and strictly better on at least one.

    Args:
        a: Objective vectors, shape ``(n_a, m)``.
        b: Objective vectors, shape ``(n_b, m)``.

    Returns:
        Boolean array of length ``n_b``.
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(b), dtype=bool)
    no_worse = np.all(a[:, None, :] <= b[None, :, :] + 1e-12, axis=2)
    better = np.any(a[:, None, :] < b[None, :, :] - 1e-12, axis=2)
    return np.any(no_worse & better, axis=0)


def set_coverage(a: np.ndarray, b: np.ndarray) -> float:
    """Return the share of *b* dominated by at least one member of *a*.

    Not symmetric. ``set_coverage(a, b)`` and ``set_coverage(b, a)`` together
    say which set reached solutions the other did not.

    Args:
        a: Objective vectors, shape ``(n_a, m)``.
        b: Objective vectors, shape ``(n_b, m)``.

    Returns:
        A value in ``[0, 1]``; zero when *b* is empty.
    """
    b = np.atleast_2d(np.asarray(b, dtype=float))
    if len(b) == 0:
        return 0.0
    return float(dominates(a, b).mean())


def design_novelty(designs: np.ndarray, reference_designs: np.ndarray) -> np.ndarray:
    """Return each design's distance to the nearest reference design.

    Both on the unit cube, so distances are comparable across problems of the
    same dimension and the caller decides what counts as far.

    Args:
        designs: Decision vectors, shape ``(n, d)``.
        reference_designs: The decision vectors behind the stored front,
            shape ``(n_reference, d)``.

    Returns:
        Array of length ``n``.
    """
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    reference_designs = np.atleast_2d(np.asarray(reference_designs, dtype=float))
    if len(designs) == 0:
        return np.zeros(0)
    if len(reference_designs) == 0:
        raise ValueError("Novelty needs at least one reference design to measure against.")
    gaps = np.sqrt(((designs[:, None, :] - reference_designs[None, :, :]) ** 2).sum(axis=2))
    return gaps.min(axis=1)


def coverage_trajectory(
    run_record: pl.DataFrame, other_record: pl.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Return, per generation, the share of the other run's population this run dominates.

    Both directions are needed to read it, so call it twice with the records
    swapped. Only feasible members take part on either side, so a generation
    in which the covered run has no feasible member reads as zero in this
    direction, and generations are matched by number: two runs of one cell
    have the same generations, and a generation only one of them reached is
    left out rather than compared with nothing.

    Args:
        run_record: The covering run's record.
        other_record: The covered run's record.

    Returns:
        The shared generation numbers, and the coverage at each.

    Raises:
        ValueError: If either record lacks the columns this needs.
    """
    for record in (run_record, other_record):
        missing = [name for name in ("generation",) if name not in record.columns]
        if missing or len(objective_columns(record)) < 2:
            raise ValueError("Both run records need objective columns and a generation column.")
    shared = sorted(
        set(run_record["generation"].unique().to_list())
        & set(other_record["generation"].unique().to_list())
    )
    columns = objective_columns(run_record)
    mine, theirs = feasible_only(run_record), feasible_only(other_record)
    values = [
        set_coverage(
            mine.filter(pl.col("generation") == generation).select(columns).to_numpy(),
            theirs.filter(pl.col("generation") == generation).select(columns).to_numpy(),
        )
        for generation in shared
    ]
    return np.array(shared), np.array(values, dtype=float)
