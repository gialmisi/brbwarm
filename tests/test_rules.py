"""The rule-set data contract: sparse antecedents, ignorance, and validation."""

import pytest

from brbwarm.prior.rules import Referential, Rule, RuleSet


def _rule(antecedent, consequents=None, weight=1.0):
    consequents = consequents or [{Referential.LOW: 1.0}] * 3
    return Rule(antecedent=antecedent, consequents=consequents, weight=weight)


def test_referential_anchoring_splits_the_unit_interval_in_thirds():
    assert Referential.LOW.band == pytest.approx((0.0, 1 / 3))
    assert Referential.MEDIUM.band == pytest.approx((1 / 3, 2 / 3))
    assert Referential.HIGH.band == pytest.approx((2 / 3, 1.0))
    assert Referential.MEDIUM.midpoint == pytest.approx(0.5)


def test_a_rule_addresses_only_some_variables():
    rule = _rule({0: Referential.LOW, 3: Referential.HIGH})
    assert rule.addressed_variables == (0, 3)
    assert rule.cell == ((0, Referential.LOW), (3, Referential.HIGH))


def test_unassigned_belief_mass_is_ignorance():
    rule = _rule({0: Referential.LOW}, [{Referential.LOW: 0.6}] * 2)
    assert rule.ignorance(0) == pytest.approx(0.4)
    assert _rule({0: Referential.LOW}).ignorance(0) == pytest.approx(0.0)


def test_belief_mass_above_one_is_rejected():
    with pytest.raises(ValueError, match="exceeding 1"):
        _rule({0: Referential.LOW}, [{Referential.LOW: 0.7, Referential.HIGH: 0.5}])


def test_rule_set_measures_its_own_coverage():
    rules = [_rule({0: Referential.LOW}), _rule({0: Referential.HIGH})]
    rule_set = RuleSet(n_variables=6, n_objectives=3, rules=rules)
    assert rule_set.addressed_variables == (0,)
    assert rule_set.coverage((0, 1, 2, 3)) == pytest.approx(0.25)
    assert rule_set.coverage(()) == 0.0


def test_consequent_count_must_match_objectives():
    with pytest.raises(ValueError, match="expected 3"):
        RuleSet(
            n_variables=4,
            n_objectives=3,
            rules=[_rule({0: Referential.LOW}, [{Referential.LOW: 1.0}])],
        )


def test_antecedents_outside_the_decision_space_are_rejected():
    with pytest.raises(ValueError, match="outside a 2-dimensional"):
        RuleSet(n_variables=2, n_objectives=3, rules=[_rule({5: Referential.LOW})])


def test_duplicate_antecedent_patterns_are_rejected():
    with pytest.raises(ValueError, match="duplicate antecedent"):
        RuleSet(
            n_variables=4,
            n_objectives=3,
            rules=[_rule({0: Referential.LOW}), _rule({0: Referential.LOW})],
        )


def test_rule_weights_normalise():
    rule_set = RuleSet(
        n_variables=4,
        n_objectives=3,
        rules=[_rule({0: Referential.LOW}, weight=3.0), _rule({0: Referential.HIGH}, weight=1.0)],
    )
    assert rule_set.normalised_weights() == pytest.approx([0.75, 0.25])
