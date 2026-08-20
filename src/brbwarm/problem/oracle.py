"""The referential vocabulary shared by decision and objective space.

Both spaces are split into the same three bands, so a rule written about the
decision variables and a belief expressed about an objective speak the same
language. Values outside the unit interval are clamped to the nearest band,
matching the wrapping boundary condition belief-rule inference already applies
to its inputs.
"""

import itertools

import numpy as np

from brbwarm.prior.rules import Referential

# A referential pattern over a fixed, ordered set of variables.
Cell = tuple[Referential, ...]


def referential_anchoring() -> dict[Referential, tuple[float, float]]:
    """Return the interval each referential value denotes.

    Returns:
        ``low = [0, 1/3]``, ``medium = [1/3, 2/3]``, ``high = [2/3, 1]``.
    """
    return {value: value.band for value in Referential}


def classify(values: np.ndarray | float) -> np.ndarray:
    """Map values onto referential values by the anchoring above.

    Args:
        values: Scalar or array of values, in or outside ``[0, 1]``.

    Returns:
        An array of :class:`~brbwarm.prior.rules.Referential`, matching the
        shape of *values*.
    """
    array = np.asarray(values, dtype=float)
    members = list(Referential)
    # Band index by flooring onto thirds; clamped so out-of-range values fall
    # into the nearest band rather than off the end.
    indices = np.clip(np.floor(array * len(members)).astype(int), 0, len(members) - 1)
    return np.asarray(members, dtype=object)[indices]


def enumerate_cells(n_variables: int) -> tuple[Cell, ...]:
    """Return every referential pattern over *n_variables* variables.

    Args:
        n_variables: How many variables the pattern covers.

    Returns:
        All ``3 ** n_variables`` patterns, in a deterministic order.

    Raises:
        ValueError: If *n_variables* is not positive.
    """
    if n_variables <= 0:
        raise ValueError(f"n_variables must be positive, got {n_variables}.")
    return tuple(itertools.product(Referential, repeat=n_variables))
