"""Measuring prior quality against the oracle.

Precision and recall of the believed-efficient cells against the oracle's
efficient cells: the quantitative quality axis the benefit curves are plotted
against. Distinguishes the quality a prior was requested to have from the
quality it measurably has.
"""

from collections.abc import Collection


def cell_overlap(
    believed: Collection[object], truly_efficient: Collection[object]
) -> dict[str, float]:
    """Return precision, recall, and F1 of believed against truly efficient cells.

    Args:
        believed: Cells the prior believes efficient.
        truly_efficient: Cells the oracle knows to be efficient.

    Returns:
        Mapping with keys ``precision``, ``recall``, and ``f1``.
    """
    raise NotImplementedError("Not implemented.")
