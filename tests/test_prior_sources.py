"""Generating the rule sets the arms start from.

Both arms describe designs in the same vocabulary and say the same amount. What
separates them is where the designs come from, so the tests here are mostly
about that difference being the only one.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from brbwarm.prior.brb import DOMINANT, EVERY, BRBPrior
from brbwarm.prior.rules import Referential
from brbwarm.prior.sources import (
    ARMS,
    PRIOR_ARMS,
    known_designs,
    simulated_prior,
)
from brbwarm.problem.family import ProblemFamily
from brbwarm.problem.registry import family_for

FAMILY = ProblemFamily(n=10, k=8, lam=8.0, epsilon=0.01)
POPULATION = 105


@dataclass(frozen=True)
class Cell:
    """The bit of a factor cell a problem reads."""

    n: int
    k: int
    lam: float = 0.0
    epsilon: float = 0.0


def _boxed():
    """A problem whose designs come from a stored front rather than a formula."""
    return family_for("crashworthiness", Cell(n=5, k=5))


def test_the_arms_are_cold_and_the_two_that_describe_designs():
    assert ARMS == ("cold", "informed", "clueless")
    assert PRIOR_ARMS == ("informed", "clueless")
    assert "cold" not in PRIOR_ARMS


@pytest.mark.parametrize("arm", PRIOR_ARMS)
def test_exactly_the_requested_number_of_rules(arm):
    """Asked for five regions, five are described, never four.

    Run against the boxed problem: the needle's front occupies three cells, so
    an informed expert cannot describe five regions of it however long it draws.
    """
    family = _boxed()
    for wanted in (1, 2, 3, 5, 8):
        for seed in range(5):
            assert len(simulated_prior(family, arm, rules=wanted, seed=seed).rules) == wanted


@pytest.mark.parametrize("arm", PRIOR_ARMS)
def test_every_rule_names_every_key_variable(arm):
    """The first test keeps consequents and antecedents complete throughout."""
    for rule in simulated_prior(FAMILY, arm, rules=3, seed=1).rules:
        assert sorted(rule.antecedent) == list(range(FAMILY.k))
        assert len(rule.consequents) == 3


@pytest.mark.parametrize("arm", PRIOR_ARMS)
def test_no_two_rules_describe_the_same_region(arm):
    rules = simulated_prior(FAMILY, arm, rules=3, seed=2).rules
    assert len({rule.cell for rule in rules}) == len(rules)


@pytest.mark.parametrize("arm", PRIOR_ARMS)
def test_a_rule_keeps_bands_and_nothing_numeric(arm):
    """Nothing of a design survives into a rule but the bands it falls in."""
    for rule in simulated_prior(FAMILY, arm, rules=3, seed=3).rules:
        for value in rule.antecedent.values():
            assert isinstance(value, Referential)
        for consequent in rule.consequents:
            assert set(consequent) <= set(Referential)
            assert sum(consequent.values()) == pytest.approx(1.0)


def test_the_same_seed_gives_the_same_rules():
    first = simulated_prior(FAMILY, "informed", rules=3, seed=11)
    second = simulated_prior(FAMILY, "informed", rules=3, seed=11)
    assert [rule.cell for rule in first.rules] == [rule.cell for rule in second.rules]


def test_different_seeds_generally_differ():
    seen = {
        tuple(rule.cell for rule in simulated_prior(_boxed(), "informed", rules=3, seed=s).rules)
        for s in range(8)
    }
    assert len(seen) > 1


def test_an_informed_prior_describes_designs_from_the_front():
    """Every antecedent it names is one some known-good design actually sits in."""
    from brbwarm.problem.oracle import classify

    family = _boxed()
    designs = known_designs(family)
    reachable = {tuple(classify(x[: family.k])) for x in designs}

    for rule in simulated_prior(family, "informed", rules=8, seed=4).rules:
        pattern = tuple(rule.antecedent[index] for index in range(family.k))
        assert pattern in reachable


def test_a_clueless_prior_is_not_confined_to_the_front():
    """Guessed rules reach regions no good design occupies.

    This is what separates the arms. If a guess only ever landed where the front
    is, the control would be measuring the same thing as the treatment.
    """
    from brbwarm.problem.oracle import classify

    family = _boxed()
    reachable = {tuple(classify(x[: family.k])) for x in known_designs(family)}

    guessed = set()
    for seed in range(10):
        for rule in simulated_prior(family, "clueless", rules=8, seed=seed).rules:
            guessed.add(tuple(rule.antecedent[index] for index in range(family.k)))

    assert guessed - reachable


def test_asking_for_more_regions_than_exist_says_so():
    """The needle's front runs along one diagonal, so it occupies three cells.

    Asking an expert to describe more regions than the front has is a
    configuration mistake, and returning fewer would hide it.
    """
    with pytest.raises(ValueError, match="distinct statements"):
        simulated_prior(FAMILY, "informed", rules=8, seed=1)


def test_a_clueless_expert_is_not_limited_that_way():
    """Guesses are drawn from the whole vocabulary, which is far larger."""
    assert len(simulated_prior(FAMILY, "clueless", rules=8, seed=1).rules) == 8


def test_cold_is_not_a_prior_arm():
    with pytest.raises(ValueError, match="does not use a prior"):
        simulated_prior(FAMILY, "cold", rules=3, seed=1)


def test_a_rule_count_must_be_positive():
    with pytest.raises(ValueError, match="rules must be at least 1"):
        simulated_prior(FAMILY, "informed", rules=0, seed=1)


@pytest.mark.parametrize("arm", PRIOR_ARMS)
def test_the_population_splits_evenly_between_the_rules(arm):
    """Five rules means five fifths of the draw, not five weighted votes."""
    from brbwarm.problem.oracle import classify

    family = _boxed()
    rule_set = simulated_prior(family, arm, rules=5, seed=6)
    population = BRBPrior.construct_from_rules(rule_set).sample(POPULATION, seed=7, cells=EVERY)

    patterns = [tuple(rule.antecedent[i] for i in range(family.k)) for rule in rule_set.rules]
    counts = dict.fromkeys(patterns, 0)
    for member in classify(population[:, : family.k]):
        key = tuple(member)
        if key in counts:
            counts[key] += 1

    assert min(counts.values()) >= POPULATION // len(patterns) - 1


def test_every_rule_is_used_rather_than_the_undominated_ones():
    """The arms sample from every region named, not a filtered subset."""
    rule_set = simulated_prior(_boxed(), "informed", rules=8, seed=8)
    prior = BRBPrior.construct_from_rules(rule_set)

    assert len(prior.believed_efficient_cells()) < len(rule_set.rules)
    every = prior.sample(POPULATION, seed=9, cells=EVERY)
    dominant = prior.sample(POPULATION, seed=9, cells=DOMINANT)
    assert not np.array_equal(every, dominant)


def test_the_population_stays_in_the_unit_cube():
    for arm in PRIOR_ARMS:
        population = BRBPrior.construct_from_rules(
            simulated_prior(FAMILY, arm, rules=3, seed=10)
        ).sample(POPULATION, seed=11, cells=EVERY)
        assert population.shape == (POPULATION, FAMILY.n)
        assert population.min() >= 0.0
        assert population.max() <= 1.0


def test_known_designs_come_from_the_analytic_set_where_there_is_one():
    designs = known_designs(FAMILY)
    assert designs.shape[1] == FAMILY.n
    np.testing.assert_allclose(FAMILY.distance_to_efficient_set(designs), 0.0, atol=1e-9)


def test_known_designs_come_from_the_stored_front_otherwise():
    family = _boxed()
    designs = known_designs(family)
    assert designs.shape[1] == family.n
    assert designs.min() >= 0.0
    assert designs.max() <= 1.0
