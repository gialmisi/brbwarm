"""The rule base encodes an authored prior and samples from what it believes."""

import numpy as np
import pytest

from brbwarm.metrics import igd_at
from brbwarm.prior.brb import PEAKED, UNIFORM, BRBPrior
from brbwarm.prior.rules import Referential, Rule, RuleSet
from brbwarm.problem import ProblemFamily

FAMILIES = [(10, 8, 8.0, 0.01), (20, 5, 2.0, 0.01), (6, 3, 4.0, 0.0)]
IDS = [f"n{n}-k{k}-lam{lam}" for n, k, lam, _ in FAMILIES]


@pytest.fixture(params=FAMILIES, ids=IDS)
def family(request):
    n, k, lam, epsilon = request.param
    return ProblemFamily(n=n, k=k, lam=lam, epsilon=epsilon)


def _perfect_prior(family):
    """Author one rule per truly efficient cell, with the oracle's consequents."""
    rules = [
        Rule(
            antecedent=dict(enumerate(cell)),
            consequents=[{value: 1.0} for value in family.cell_to_true_tuple(cell)],
        )
        for cell in family.efficient_cells()
    ]
    return BRBPrior.construct_from_rules(
        RuleSet(n_variables=family.n, n_objectives=3, rules=rules, provenance="perfect")
    )


def _keyed(cells):
    return {tuple(enumerate(cell)) for cell in cells}


def test_construction_keeps_the_rule_base_sparse(family):
    """An authored prior is a handful of rules, not the full Cartesian product."""
    prior = _perfect_prior(family)
    assert len(prior.rule_set.rules) == 3
    assert prior.models[0].rule_base.n_rules == 3
    assert prior.models[0].rule_base.n_rules < len(family.all_cells())


def test_every_variable_becomes_an_attribute():
    """Including ones no rule names, so training can later find them relevant."""
    rules = [
        Rule(
            antecedent={0: Referential.LOW, 3: Referential.HIGH},
            consequents=[{Referential.LOW: 1.0}] * 3,
        ),
        Rule(antecedent={0: Referential.HIGH}, consequents=[{Referential.HIGH: 1.0}] * 3),
    ]
    prior = BRBPrior.construct_from_rules(RuleSet(n_variables=5, n_objectives=3, rules=rules))

    assert prior.attributes == (0, 1, 2, 3, 4)
    assert prior.models[0].rule_base.n_attributes == 5
    # What the prior speaks about is a separate, smaller thing.
    assert prior.rule_set.addressed_variables == (0, 3)


def test_a_variable_a_rule_does_not_name_carries_no_weight_in_it():
    """That is how a rule says nothing about a variable rather than a value."""
    rules = [
        Rule(
            antecedent={0: Referential.LOW, 3: Referential.HIGH},
            consequents=[{Referential.LOW: 1.0}] * 3,
        ),
        Rule(antecedent={0: Referential.HIGH}, consequents=[{Referential.HIGH: 1.0}] * 3),
    ]
    prior = BRBPrior.construct_from_rules(RuleSet(n_variables=5, n_objectives=3, rules=rules))

    weights = prior.models[0].rule_base.attribute_weights
    np.testing.assert_allclose(weights[0], [1.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(weights[1], [1.0, 0.0, 0.0, 0.0, 0.0])
    # A variable nobody names carries no weight anywhere.
    np.testing.assert_allclose(weights[:, 1], 0.0)


def test_a_variable_nobody_names_changes_nothing(family):
    """It is present for training's sake, and inert until then."""
    named = [
        Rule(
            antecedent=dict(enumerate(cell)),
            consequents=[{value: 1.0} for value in family.cell_to_true_tuple(cell)],
        )
        for cell in family.efficient_cells()
    ]
    narrow = BRBPrior.construct_from_rules(
        RuleSet(n_variables=family.k, n_objectives=3, rules=named)
    )
    wide = BRBPrior.construct_from_rules(RuleSet(n_variables=family.n, n_objectives=3, rules=named))

    assert wide.models[0].rule_base.n_attributes > narrow.models[0].rule_base.n_attributes
    np.testing.assert_allclose(wide.predicted_objectives(), narrow.predicted_objectives())
    assert wide.believed_efficient_cells() == narrow.believed_efficient_cells()


def test_rendering_omits_the_variables_a_rule_is_indifferent_to():
    """Every variable is an attribute, so listing them all would bury the rule."""
    rules = [
        Rule(
            antecedent={0: Referential.LOW, 3: Referential.HIGH},
            consequents=[{Referential.LOW: 1.0}] * 3,
        )
    ]
    rendered = BRBPrior.construct_from_rules(
        RuleSet(n_variables=8, n_objectives=3, rules=rules)
    ).render_rules()

    assert "x_1 is low AND x_4 is high" in rendered
    for silent in ("x_2", "x_3", "x_5", "x_6", "x_7", "x_8"):
        assert silent not in rendered


def test_rendering_shows_unassigned_belief_as_unknown():
    rules = [
        Rule(
            antecedent={0: Referential.LOW},
            consequents=[{Referential.LOW: 1.0}, {Referential.HIGH: 1.0}, {}],
        )
    ]
    rendered = BRBPrior.construct_from_rules(
        RuleSet(n_variables=4, n_objectives=3, rules=rules)
    ).render_rules()
    assert "unknown: 1.000" in rendered


def test_one_model_per_objective_shares_the_antecedents(family):
    prior = _perfect_prior(family)
    assert len(prior.models) == 3
    first = prior.models[0].rule_base
    for model in prior.models[1:]:
        np.testing.assert_array_equal(
            model.rule_base.rule_antecedent_indices, first.rule_antecedent_indices
        )
        np.testing.assert_allclose(model.rule_base.attribute_weights, first.attribute_weights)


def test_ignorance_is_kept_beside_normalised_beliefs():
    """The library requires beliefs to sum to one; ignorance is recorded alongside."""
    rules = [
        Rule(antecedent={0: Referential.LOW}, consequents=[{Referential.LOW: 0.6}] * 3),
        Rule(antecedent={0: Referential.HIGH}, consequents=[{Referential.HIGH: 1.0}] * 3),
    ]
    prior = BRBPrior.construct_from_rules(RuleSet(n_variables=3, n_objectives=3, rules=rules))

    beliefs = prior.models[0].rule_base.belief_degrees
    np.testing.assert_allclose(beliefs.sum(axis=1), 1.0)
    np.testing.assert_allclose(prior.ignorance[:, 0], [0.4, 0.0])


def test_total_ignorance_becomes_the_flat_distribution():
    rules = [
        Rule(antecedent={0: value}, consequents=[dict.fromkeys(Referential, 0.0)] * 3)
        for value in Referential
    ]
    prior = BRBPrior.construct_from_rules(RuleSet(n_variables=3, n_objectives=3, rules=rules))
    np.testing.assert_allclose(prior.models[0].rule_base.belief_degrees, 1.0 / 3)
    np.testing.assert_allclose(prior.ignorance, 1.0)


def test_a_perfect_prior_believes_exactly_the_oracle_cells(family):
    prior = _perfect_prior(family)
    assert set(prior.believed_efficient_cells()) == _keyed(family.efficient_cells())


def test_a_perfect_prior_samples_close_to_the_needle(family):
    """The milestone: without this nothing downstream means anything."""
    prior = _perfect_prior(family)
    drawn = prior.sample(400, seed=0)
    uniform = np.random.default_rng(0).random((400, family.n))

    assert drawn.shape == (400, family.n)
    assert ((drawn >= 0.0) & (drawn <= 1.0)).all()
    assert family.coupling(drawn).mean() < 0.25 * family.coupling(uniform).mean()


def test_a_perfect_prior_starts_nearer_the_front_than_uniform(family):
    prior = _perfect_prior(family)
    front = family.analytic_front(300)
    drawn = prior.sample(400, seed=0)
    uniform = np.random.default_rng(0).random((400, family.n))
    assert igd_at(family.evaluate(drawn), front) < igd_at(family.evaluate(uniform), front)


def test_sampling_is_reproducible_and_seed_dependent(family):
    prior = _perfect_prior(family)
    np.testing.assert_allclose(prior.sample(50, seed=3), prior.sample(50, seed=3))
    assert not np.allclose(prior.sample(50, seed=3), prior.sample(50, seed=4))


def test_peaked_sampling_concentrates_more_tightly_than_uniform(family):
    prior = _perfect_prior(family)
    peaked = family.coupling(prior.sample(600, seed=0, within_cell=PEAKED)).mean()
    flat = family.coupling(prior.sample(600, seed=0, within_cell=UNIFORM)).mean()
    assert peaked < flat


def test_variables_no_rule_addresses_stay_uniform(family):
    """Ignorance falls back to uniform rather than to some arbitrary value."""
    rules = [Rule(antecedent={0: value}, consequents=[{value: 1.0}] * 3) for value in Referential]
    prior = BRBPrior.construct_from_rules(
        RuleSet(n_variables=family.n, n_objectives=3, rules=rules)
    )
    drawn = prior.sample(2000, seed=0)
    unaddressed = drawn[:, 1:]
    assert 0.45 < unaddressed.mean() < 0.55
    assert unaddressed.min() < 0.05
    assert unaddressed.max() > 0.95


@pytest.mark.parametrize(
    ("count", "mode", "match"),
    [(0, UNIFORM, "count must be positive"), (5, "sideways", "within_cell must be")],
)
def test_bad_sampling_arguments_are_rejected(family, count, mode, match):
    with pytest.raises(ValueError, match=match):
        _perfect_prior(family).sample(count, seed=0, within_cell=mode)


def test_rules_render_with_the_decision_variable_names(family):
    rendered = _perfect_prior(family).render_rules()
    assert "objective f_1" in rendered
    assert "x_1" in rendered
    assert rendered.count("Rule 0:") == 3


def test_training_is_declared_but_not_yet_implemented(family):
    with pytest.raises(NotImplementedError, match="learning mode"):
        _perfect_prior(family).train(np.zeros((4, 4)))


def _pair(first_consequents, second_consequents):
    """Two single-variable rules, so only their consequents distinguish them."""
    rules = [
        Rule(antecedent={0: Referential.LOW}, consequents=first_consequents),
        Rule(antecedent={0: Referential.HIGH}, consequents=second_consequents),
    ]
    return BRBPrior.construct_from_rules(RuleSet(n_variables=3, n_objectives=3, rules=rules))


def test_silence_about_an_objective_is_recorded_as_such():
    prior = _pair(
        [{Referential.LOW: 1.0}, {Referential.LOW: 1.0}, {}],
        [{Referential.LOW: 1.0}] * 3,
    )
    np.testing.assert_array_equal(prior.silent_objectives()[0], [False, False, True])
    np.testing.assert_array_equal(prior.silent_objectives()[1], [False, False, False])


def test_a_cell_is_not_condemned_on_an_objective_it_never_claimed():
    """Silence reads as "medium" once normalised; it must not be scored as one."""
    silent = _pair(
        [{Referential.LOW: 1.0}, {Referential.LOW: 1.0}, {}],
        [{Referential.LOW: 1.0}] * 3,
    )
    claiming = _pair(
        [{Referential.LOW: 1.0}, {Referential.LOW: 1.0}, {Referential.MEDIUM: 1.0}],
        [{Referential.LOW: 1.0}] * 3,
    )
    # The two priors predict the same numbers; only the claim behind them differs.
    np.testing.assert_allclose(silent.predicted_objectives(), claiming.predicted_objectives())
    assert len(silent.believed_efficient_cells()) == 2
    assert len(claiming.believed_efficient_cells()) == 1


def test_being_beaten_on_what_it_does_claim_still_dominates():
    """Silence protects nothing where the expert actually spoke."""
    prior = _pair(
        [{Referential.HIGH: 1.0}, {Referential.HIGH: 1.0}, {}],
        [{Referential.LOW: 1.0}, {Referential.LOW: 1.0}, {Referential.MEDIUM: 1.0}],
    )
    believed = prior.believed_efficient_cells()
    assert believed == (((0, Referential.HIGH),),)


def test_a_cell_claiming_nothing_at_all_is_never_dominated():
    """With no grounds given there are none to exclude it on."""
    prior = _pair([{}, {}, {}], [{Referential.LOW: 1.0}] * 3)
    assert len(prior.believed_efficient_cells()) == 2


def test_partial_belief_is_a_claim_and_still_counts():
    """Spread belief is less confident, not absent, so it stays in the comparison."""
    prior = _pair(
        [{Referential.LOW: 1.0}, {Referential.LOW: 1.0}, {Referential.HIGH: 0.6}],
        [{Referential.LOW: 1.0}] * 3,
    )
    assert not prior.silent_objectives()[0][2]
    assert len(prior.believed_efficient_cells()) == 1
