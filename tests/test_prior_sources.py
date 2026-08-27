"""Generated priors have the quality and coverage they were asked for."""

import numpy as np
import pytest

from brbwarm.metrics import igd_at, score_prior
from brbwarm.prior.brb import BRBPrior
from brbwarm.prior.sources import (
    ARMS,
    PER_RULE,
    PRIOR_ARMS,
    SHARED,
    addressed_variables,
    simulated_prior,
)
from brbwarm.problem import ProblemFamily
from brbwarm.problem.base import ReferentialProblem

FAMILY = ProblemFamily(n=10, k=8, lam=8.0, epsilon=0.01)
FRONT = FAMILY.analytic_front(300)


def _prior(arm, addressed=FAMILY.k, seed=1, quality=1.0):
    return BRBPrior.construct_from_rules(
        simulated_prior(FAMILY, arm, addressed=addressed, seed=seed, quality=quality)
    )


def _mean_over_seeds(arm, addressed=FAMILY.k, metric="coupling", quality=1.0):
    values = []
    for seed in range(1, 6):
        drawn = _prior(arm, addressed, seed, quality).sample(400, seed=seed)
        values.append(
            FAMILY.coupling(drawn).mean()
            if metric == "coupling"
            else igd_at(FAMILY.evaluate(drawn), FRONT)
        )
    return float(np.median(values))


def _uniform_baseline(metric="coupling"):
    values = []
    for seed in range(1, 6):
        drawn = np.random.default_rng(seed).random((400, FAMILY.n))
        values.append(
            FAMILY.coupling(drawn).mean()
            if metric == "coupling"
            else igd_at(FAMILY.evaluate(drawn), FRONT)
        )
    return float(np.median(values))


def test_the_cold_arm_is_not_a_prior_arm():
    assert "cold" in ARMS
    assert "cold" not in PRIOR_ARMS


def test_an_arm_without_a_prior_is_rejected():
    with pytest.raises(ValueError, match="does not use a prior"):
        simulated_prior(FAMILY, "cold", addressed=FAMILY.k, seed=1)


@pytest.mark.parametrize("quality", [-0.1, 1.1])
def test_an_out_of_range_quality_is_rejected(quality):
    with pytest.raises(ValueError, match=r"quality must be in \[0, 1\]"):
        simulated_prior(FAMILY, "wrong", addressed=FAMILY.k, seed=1, quality=quality)


@pytest.mark.parametrize("addressed", [0, 99])
def test_an_out_of_range_variable_count_is_rejected(addressed):
    with pytest.raises(ValueError, match=r"addressed must be in \[1, 8\]"):
        addressed_variables(FAMILY, addressed, np.random.default_rng(0))


@pytest.mark.parametrize("requested", [0.0, 0.5, 1.0])
def test_the_warm_arm_is_truthful_whatever_quality_is_asked_for(requested):
    """Error is a control, not an axis: a trusted expert does not misinform."""
    scores = score_prior(_prior("warm", quality=requested), FAMILY)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0


def test_a_truthful_prior_starts_nearer_the_needle_than_no_prior():
    assert _mean_over_seeds("warm") < _uniform_baseline()


def test_the_count_controls_how_many_variables_are_addressed():
    for wanted in (1, 3, FAMILY.k):
        rule_set = simulated_prior(FAMILY, "warm", addressed=wanted, seed=1)
        assert len(rule_set.addressed_variables) == wanted


def test_the_free_variable_is_always_addressed():
    """A rule silent about it says nothing about where along the front a region sits."""
    assert simulated_prior(FAMILY, "warm", addressed=1, seed=1).addressed_variables == (0,)


def test_commenting_on_more_variables_starts_nearer_the_needle():
    wide = _mean_over_seeds("warm", addressed=FAMILY.k)
    middling = _mean_over_seeds("warm", addressed=4)
    narrow = _mean_over_seeds("warm", addressed=1)
    assert wide < middling < narrow


def test_commenting_on_one_variable_is_barely_better_than_nothing():
    assert _mean_over_seeds("warm", addressed=1) == pytest.approx(_uniform_baseline(), rel=0.2)


def test_the_oracle_arm_ignores_what_it_was_asked_for():
    """It is the ceiling by definition, whatever the cell asks for."""
    scores = score_prior(_prior("oracle", addressed=1, quality=0.0), FAMILY)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["measured_coverage"] == 1.0


def test_the_wrong_arm_believes_none_of_the_efficient_cells():
    scores = score_prior(_prior("wrong"), FAMILY)
    assert scores["precision"] == 0.0


def test_the_wrong_arm_is_worse_than_no_prior_at_all():
    """Bad information should hurt, not merely fail to help."""
    assert _mean_over_seeds("wrong", metric="igd") > _uniform_baseline("igd")


def test_the_flat_prior_matches_uniform_sampling():
    """The control isolating the sampling machinery from what a prior says.

    It runs the whole path -- rules, dominance, weighted cell choice, a draw
    inside a band -- and must come out where uniform sampling does.
    """
    assert _mean_over_seeds("uninformative") == pytest.approx(_uniform_baseline(), rel=0.1)
    assert _mean_over_seeds("uninformative", metric="igd") == pytest.approx(
        _uniform_baseline("igd"), rel=0.15
    )


def test_the_flat_prior_reports_that_it_covers_almost_nothing():
    """Its precision is perfect on the one variable it names, which is the point."""
    scores = score_prior(_prior("uninformative"), FAMILY)
    assert scores["measured_coverage"] < 0.2
    assert scores["addressed_variables"] == 1.0


def test_the_arms_order_as_designed():
    """Oracle beats a fair prior beats no prior beats a wrong one."""
    oracle = _mean_over_seeds("oracle", metric="igd")
    partial = _mean_over_seeds("warm", addressed=4, metric="igd")
    flat = _mean_over_seeds("uninformative", metric="igd")
    wrong = _mean_over_seeds("wrong", metric="igd")
    assert oracle < partial < flat < wrong


def test_a_cell_the_prior_gets_right_is_also_described_right():
    """Naming the right region while misdescribing it is not a correct prior."""
    rule_set = simulated_prior(FAMILY, "oracle", addressed=FAMILY.k, seed=1)
    efficient = set(FAMILY.efficient_cells())

    for rule in rule_set.rules:
        cell = tuple(rule.antecedent[variable] for variable in range(FAMILY.k))
        assert cell in efficient
        asserted = tuple(next(iter(c)) for c in rule.consequents)
        assert asserted == FAMILY.cell_to_true_tuple(cell)


def test_a_cell_the_prior_gets_wrong_is_described_attractively():
    """Otherwise dominance would filter it out and a poor prior would score well."""
    rule_set = simulated_prior(FAMILY, "wrong", addressed=FAMILY.k, seed=1)
    efficient = set(FAMILY.efficient_cells())
    attractive = {FAMILY.cell_to_true_tuple(cell) for cell in efficient}

    for rule in rule_set.rules:
        cell = tuple(rule.antecedent[variable] for variable in range(FAMILY.k))
        assert cell not in efficient
        asserted = tuple(next(iter(c)) for c in rule.consequents)
        assert asserted in attractive
        assert asserted != FAMILY.cell_to_true_tuple(cell)


class _Unstructured(ReferentialProblem):
    """A stand-in for a problem nobody constructed: no free variable to point at.

    Only what `addressed_variables` reads is implemented; the rest would be
    supplied by a real problem and is not exercised here.
    """

    def __init__(self, n: int, k: int) -> None:
        self.n = n
        self.k = k

    def evaluate(self, x):
        raise NotImplementedError

    def analytic_front(self, num_points):
        raise NotImplementedError

    def analytic_pareto_set(self, num_points):
        raise NotImplementedError

    def efficient_cells(self):
        raise NotImplementedError

    def distance_to_efficient_set(self, x):
        raise NotImplementedError

    def desdeo_problem(self):
        raise NotImplementedError


def test_a_problem_may_have_no_free_variable():
    """The default, since only a constructed problem has one to name."""
    assert _Unstructured(n=8, k=6).free_variables == ()
    assert _Unstructured(n=8, k=6).slaved_variables == (0, 1, 2, 3, 4, 5)


@pytest.mark.parametrize("addressed", [1, 3, 6])
def test_without_one_the_subset_is_drawn_from_every_key_variable(addressed):
    family = _Unstructured(n=8, k=6)
    chosen = addressed_variables(family, addressed, np.random.default_rng(0))
    assert len(chosen) == addressed
    assert set(chosen) <= set(family.key_variables)
    assert list(chosen) == sorted(chosen)


def test_without_one_no_variable_is_privileged():
    """The needle always names x_1 first; here nothing is singled out."""
    family = _Unstructured(n=8, k=6)
    seen = {addressed_variables(family, 2, np.random.default_rng(seed))[0] for seed in range(40)}
    assert len(seen) > 1


def test_the_choice_is_reproducible_under_its_seed():
    family = _Unstructured(n=8, k=6)
    first = addressed_variables(family, 3, np.random.default_rng(7))
    assert first == addressed_variables(family, 3, np.random.default_rng(7))


def test_a_free_variable_is_still_privileged_where_one_exists():
    """The needle and DTLZ2 keep the behaviour they had."""
    assert simulated_prior(FAMILY, "warm", addressed=1, seed=1).addressed_variables == (0,)

    from brbwarm.problem.dtlz2 import DTLZ2Family

    dtlz2 = DTLZ2Family(n=10, k=8)
    assert addressed_variables(dtlz2, 2, np.random.default_rng(0)) == (0, 1)


def test_scoring_uses_what_the_prior_says_not_what_its_rule_base_holds():
    """Scoring is conditional on what the prior speaks about.

    Every variable is an attribute now, so scoring against those would compare a
    partial prior with the full pattern and punish it for silence.
    """
    prior = _prior("warm", addressed=2)
    scores = score_prior(prior, FAMILY)

    assert prior.models[0].rule_base.n_attributes == FAMILY.n
    assert scores["addressed_variables"] == 2
    assert scores["precision"] == 1.0


# How many variables each rule names, and how many rules there are


@pytest.mark.parametrize("addressing", [SHARED, PER_RULE])
def test_the_requested_number_of_rules_is_a_guarantee(addressing):
    """Naming fewer variables must not quietly return fewer rules.

    Dropping a variable projects several cells onto one antecedent. Returning
    short would confound the two axes: a sweep varying how many variables are
    named would also be varying how many regions were described.
    """
    for wanted in (1, 2, 3):
        for seed in range(6):
            rule_set = simulated_prior(
                FAMILY, "warm", addressed=2, seed=seed, regions=wanted, addressing=addressing
            )
            assert len(rule_set.rules) == wanted


def test_shared_addressing_names_the_same_variables_throughout():
    """One expert, one vocabulary: every rule names the same variables."""
    rule_set = simulated_prior(FAMILY, "warm", addressed=2, seed=1, regions=3, addressing=SHARED)
    named = {tuple(sorted(rule.antecedent)) for rule in rule_set.rules}

    assert len(named) == 1


def test_per_rule_addressing_varies_between_rules():
    """An expert reaching for whatever is salient about each region."""
    rule_set = simulated_prior(FAMILY, "warm", addressed=2, seed=1, regions=3, addressing=PER_RULE)
    named = {tuple(sorted(rule.antecedent)) for rule in rule_set.rules}

    assert len(named) > 1


@pytest.mark.parametrize("addressing", [SHARED, PER_RULE])
def test_every_rule_names_the_requested_number_of_variables(addressing):
    for rule in simulated_prior(
        FAMILY, "warm", addressed=3, seed=2, regions=3, addressing=addressing
    ).rules:
        assert len(rule.antecedent) == 3


def test_an_impossible_request_says_why():
    """Some counts cannot be met however many cells are drawn.

    Naming one variable admits at most three antecedents, and the efficient
    cells need not project onto three distinct ones. Asking for more rules than
    the vocabulary can express is a configuration mistake, and returning fewer
    would hide it.
    """
    wanted = len(FAMILY.efficient_cells())
    achievable = len(simulated_prior(FAMILY, "warm", addressed=1, seed=1, regions=None).rules)
    if achievable >= wanted:
        pytest.skip("naming one variable happens to suffice on this instance")

    with pytest.raises(ValueError, match="distinct antecedents"):
        simulated_prior(FAMILY, "warm", addressed=1, seed=1, regions=wanted)


def test_an_unknown_addressing_is_refused():
    with pytest.raises(ValueError, match="addressing must be one of"):
        simulated_prior(FAMILY, "warm", addressed=2, seed=1, addressing="whatever")


def test_describing_every_region_accepts_collisions():
    """Without a requested count there is nothing to guarantee.

    ``regions=None`` means describing every efficient cell, so cells that
    collapse onto one antecedent simply produce one rule.
    """
    rule_set = simulated_prior(FAMILY, "warm", addressed=1, seed=1, regions=None)

    assert 1 <= len(rule_set.rules) <= 3


def test_the_provenance_records_both_axes_and_the_mode():
    rule_set = simulated_prior(FAMILY, "warm", addressed=2, seed=1, regions=3, addressing=PER_RULE)

    assert "regions=3" in rule_set.provenance
    assert "addressed=2" in rule_set.provenance
    assert f"addressing={PER_RULE}" in rule_set.provenance
