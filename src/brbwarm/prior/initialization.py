"""Turning an arm into an initial population.

The initial population is the only variable manipulated across arms, so this is
the one place they differ. Everything here returns plain arrays in
``[0, 1]^n``; wrapping for the optimizer happens in `brbwarm.glue`.
"""

import numpy as np
from scipy.stats import qmc


def cold_latin_hypercube(population_size: int, n_variables: int, seed: int) -> np.ndarray:
    """Draw the cold baseline population by Latin hypercube sampling.

    The comparison baseline: space-filling, carrying no information about where
    the efficient region lies.

    Args:
        population_size: Number of individuals to draw.
        n_variables: Number of decision variables.
        seed: Seed for the sampler.

    Returns:
        Array of shape ``(population_size, n_variables)`` with entries in
        ``[0, 1]``.

    Raises:
        ValueError: If either dimension is not positive.
    """
    if population_size <= 0:
        raise ValueError(f"population_size must be positive, got {population_size}.")
    if n_variables <= 0:
        raise ValueError(f"n_variables must be positive, got {n_variables}.")
    sampler = qmc.LatinHypercube(d=n_variables, seed=seed)
    return np.asarray(sampler.random(n=population_size), dtype=float)
