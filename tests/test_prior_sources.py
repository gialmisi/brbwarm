"""Generated priors have the quality and coverage they were asked for."""

import numpy as np
import pytest

from brbwarm.metrics import igd_at, score_prior
from brbwarm.prior.brb import BRBPrior
from brbwarm.prior.sources import ARMS, PRIOR_ARMS, addressed_variables, simulated_prior
from brbwarm.problem import ProblemFamily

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
