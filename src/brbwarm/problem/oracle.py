"""Analytic ground truth over referential cells.

The oracle is what any prior is scored against: it says which referential cells
are truly efficient, and what objective tuple each cell truly maps to. Derived
analytically from the family, but is never sampled.
"""

from brbwarm.prior.rules import Referential


def referential_anchoring() -> dict[Referential, tuple[float, float]]:
    """Return the low/med/high split shared by decision and objective space.

    Returns:
        The interval each referential value denotes:
        ``low = [0, 1/3]``, ``medium = [1/3, 2/3]``, ``high = [2/3, 1]``.
    """
    return {value: value.band for value in Referential}
