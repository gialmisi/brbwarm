"""Seed derivation is deterministic, well-spread, and stable under grid growth."""

from brbwarm.harness.seeds import derive_seed, rng


def test_derivation_is_deterministic():
    assert derive_seed(7, "informed", "n-5", 3, "init") == derive_seed(
        7, "informed", "n-5", 3, "init"
    )


def test_distinct_wildcards_give_distinct_seeds():
    seeds = {
        derive_seed(0, arm, cell, seed, stage)
        for arm in ("cold", "informed")
        for cell in ("n-5", "n-10")
        for seed in (1, 2)
        for stage in ("prior", "init", "run")
    }
    assert len(seeds) == 2 * 2 * 2 * 3


def test_seed_fits_the_numpy_range():
    for i in range(200):
        assert 0 <= derive_seed(0, "arm", i) < 2**32


def test_rng_streams_match_their_seed():
    a = rng(0, "cold", 1).random(5)
    b = rng(0, "cold", 1).random(5)
    assert (a == b).all()
    assert (rng(0, "informed", 1).random(5) != a).any()
