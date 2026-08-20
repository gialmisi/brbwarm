"""Conversion between plain decision-variable arrays and DESDEO populations.

DESDEO's operators utilize polars dataframes keyed by the problem's
variable symbols; the core-logic and ``desdeo_brb`` handle
``np.ndarray`` of shape ``(n_individuals, n_variables)`` with entries in
``[0, 1]``.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl


def variable_symbols(n: int) -> list[str]:
    """Return the DESDEO variable symbols for an ``n``-dimensional problem.

    Follows the ``x_1 ... x_n`` convention used throughout
    ``desdeo.problem.testproblems``.

    Args:
        n: Number of decision variables.

    Returns:
        The symbols, in index order.

    Raises:
        ValueError: If *n* is not positive.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}.")
    return [f"x_{i}" for i in range(1, n + 1)]


def population_to_frame(
    population: np.ndarray, symbols: Sequence[str] | None = None
) -> pl.DataFrame:
    """Wrap a decision-variable array as a DESDEO population.

    Args:
        population: Array of shape ``(n_individuals, n_variables)``.
        symbols: Column names, one per variable. Defaults to
            variable symbols.

    Returns:
        A frame with one column per variable and one row per individual.

    Raises:
        ValueError: If the population is not two-dimensional, is empty, or its
            width does not match with symbols.
    """
    array = np.asarray(population, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"population must be 2-dimensional, got shape {array.shape}.")
    if array.shape[0] == 0:
        raise ValueError("population must contain at least one individual.")
    names = list(symbols) if symbols is not None else variable_symbols(array.shape[1])
    if len(names) != array.shape[1]:
        raise ValueError(f"Got {len(names)} symbols for {array.shape[1]} variables.")
    return pl.DataFrame(array, schema=names, orient="row")


def frame_to_population(frame: pl.DataFrame, symbols: Sequence[str] | None = None) -> np.ndarray:
    """Extract a decision-variable array from a DESDEO population dataframe.

    Args:
        frame: A dataframe containing at least the variable columns. Extra columns
            (objectives, targets, ``generation``) are ignored.
        symbols: Which columns to extract, in order. Defaults to every column.

    Returns:
        Array of shape ``(n_individuals, n_variables)``.

    Raises:
        ValueError: If a requested symbol is absent from *frame*.
    """
    names = list(symbols) if symbols is not None else list(frame.columns)
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"Frame is missing variable columns {missing}.")
    return frame.select(names).to_numpy().astype(float)
