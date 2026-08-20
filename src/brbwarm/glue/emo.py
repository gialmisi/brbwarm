"""Running a DESDEO EMO from an externally supplied initial population."""

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import polars as pl
    from desdeo.problem import Problem

    from brbwarm.config import EMOConfig


def run_emo(
    problem: Problem,
    initial_population: np.ndarray,
    emo_config: EMOConfig,
    budget: int,
    seed: int,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run the EMO and return its run record and provenance.

    Args:
        problem: The DESDEO problem to solve.
        initial_population: Array of shape ``(population_size, n)`` in ``[0, 1]``.
        emo_config: Algorithm and operator settings.
        budget: Budget in generations.
        seed: Seed for the run.

    Returns:
        A pair of the per-generation run record; decision vectors, objective
        vectors, and fitness, keyed by generation, and a dictionary recording
        which algorithm and template actually ran.
    """
    raise NotImplementedError("Not implemented.")
