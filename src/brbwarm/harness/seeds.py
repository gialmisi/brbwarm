"""Deterministic seed derivation.

Every stochastic step of a cell, i.e., prior sampling, initial population, the
EMO run, gets its seed from one root via a hash of the wildcard values.  Two
consequences: a cell is reproducible in isolation without replaying the ones
before it, and no two ``(arm, cell, seed, stage)`` combinations share a stream.
"""

import hashlib

import numpy as np

# Upper bound of derived seeds, the widest value ``np.random.default_rng``
# accepts as a plain integer seed without truncation concerns.
_SEED_MODULUS = 2**32


def derive_seed(base_seed: int, *parts: object) -> int:
    """Derive a reproducible child seed from a root seed and wildcard values.

    The derivation is a hash, so adding a factor to the grid does not renumber
    the seeds of existing cells.

    Args:
        base_seed: The root seed of the experiment.
        *parts: Values identifying the stage, typically the arm, cell id, seed,
            and a stage label.

    Returns:
        An integer in ``[0, 2**32)``.
    """
    payload = "\x1f".join([str(base_seed), *(str(part) for part in parts)])
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _SEED_MODULUS


def rng(base_seed: int, *parts: object) -> np.random.Generator:
    """Return a generator seeded by `derive_seed` with the same arguments.

    Args:
        base_seed: The root seed of the experiment.
        *parts: Values identifying the stage.

    Returns:
        A seeded :class:`numpy.random.Generator`.
    """
    return np.random.default_rng(derive_seed(base_seed, *parts))
