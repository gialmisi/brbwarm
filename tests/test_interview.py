"""The interview engineer and the rule base built from its answers."""

import numpy as np
import pytest

from brbwarm.prior import derived_directions, structure_population
from brbwarm.prior.interview import (
    FREQUENCY,
    InterviewEngineer,
    InterviewRuleBase,
    WorstDesign,
    level_of,
)


def synthetic(count: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Three variables: f1 rises with x1, f2 falls with x2, failure when x1 + x3 is large."""
    generator = np.random.default_rng(seed)
    x = generator.random((count, 3))
    f1 = x[:, 0] + 0.05 * generator.standard_normal(count)
    f2 = -x[:, 1] + 0.05 * generator.standard_normal(count)
    violation = np.where(x[:, 0] + x[:, 2] > 1.3, 1.0, -0.3)
    return x, np.column_stack([f1, f2, violation])


@pytest.fixture
def engineer() -> InterviewEngineer:
    x, y = synthetic()
    return InterviewEngineer(x, y, budget=5)


def test_levels_are_thirds_of_the_range():
    assert level_of(np.array([0.0, 0.32, 0.34, 0.66, 0.67, 1.0])).tolist() == [0, 0, 1, 1, 2, 2]
    assert level_of(np.array([10.0, 20.0, 30.0]), 10.0, 30.0).tolist() == [0, 1, 2]


def test_single_effects_carry_direction_and_a_frequency_word(engineer):
    assert engineer.sign[0, 0] > 0 and engineer.words[0, 0] == "always"
    assert engineer.sign[1, 1] < 0 and engineer.words[1, 1] == "always"
    assert engineer.sign[2, 0] == 0 and engineer.words[2, 0] == ""
    assert engineer.frequency[0, 0] == FREQUENCY["always"]


def test_the_failure_answer_names_what_to_change_first(engineer):
    assert set(engineer.repair_order) == {0, 2}
    first, second = engineer.repair_order
    assert engineer.frequency[first, -1] >= engineer.frequency[second, -1]
    assert engineer.frequency[second, -1] >= FREQUENCY["sometimes"]


def test_ballpark_bands_follow_the_effect(engineer):
    assert engineer.ballpark[0, 0, 0] < engineer.ballpark[0, 2, 0]
    assert engineer.ballpark[1, 0, 1] > engineer.ballpark[1, 2, 1]
    assert set(np.unique(engineer.ballpark)) <= {-1, 0, 1, 2}


def test_attempts_and_failures_are_counted(engineer):
    x, y = synthetic()
    assert engineer.attempts == len(x)
    assert engineer.failures == int((y[:, -1] > 0).sum())


def test_explored_ranges_cover_the_history(engineer):
    x, _ = synthetic()
    assert np.all(engineer.explored[:, 0] <= x.min(axis=0))
    assert np.all(engineer.explored[:, 1] >= x.max(axis=0))


def test_surprises_respect_the_budget_and_name_only_what_surprised(engineer):
    assert len(engineer.surprises) <= 5
    for surprise in engineer.surprises:
        assert surprise.mentioned
        assert all(0 <= o < 3 for o in surprise.mentioned)
        assert surprise.support >= 6


def test_the_failing_combination_is_a_surprise_about_failure():
    x, y = synthetic(count=600)
    who = InterviewEngineer(x, y, budget=3)
    assert any(
        surprise.variables == (0, 2) and surprise.levels == (2, 2) and 2 in surprise.mentioned
        for surprise in who.surprises
    )


def test_zero_budget_means_single_condition_rules_only():
    x, y = synthetic()
    who = InterviewEngineer(x, y, budget=0)
    rule_base = InterviewRuleBase(who)
    assert who.surprises == ()
    assert all(len(antecedent) == 1 for antecedent in rule_base.antecedents)


def test_scaling_an_output_changes_no_answer():
    x, y = synthetic()
    scaled = y.copy()
    scaled[:, 0] *= 1000.0
    a, b = InterviewEngineer(x, y), InterviewEngineer(x, scaled)
    assert np.array_equal(a.sign, b.sign)
    assert np.array_equal(a.ballpark, b.ballpark)
    assert a.surprises == b.surprises


def test_answers_read_as_sentences(engineer):
    said = engineer.sentences()
    assert any(s.startswith("Raising x_1 moves f_1 up") for s in said)
    assert said[-1].endswith("attempts failed.")


def test_activations_are_normalised_and_prediction_is_shaped(engineer):
    rule_base = InterviewRuleBase(engineer)
    designs = np.random.default_rng(1).random((20, 3))
    weights = rule_base.activations(designs)
    assert np.allclose(weights.sum(axis=1), 1.0)
    position, ignorance = rule_base.predict(designs)
    assert position.shape == (20, 3) and ignorance.shape == (20, 3)
    assert np.all(position >= 0) and np.all(position <= 1)
    assert np.all(ignorance >= 0) and np.all(ignorance <= 1)


def test_belief_fades_outside_the_explored_ranges():
    x, y = synthetic()
    x[:, 2] = 0.2 + 0.3 * x[:, 2]
    y[:, 2] = np.where(x[:, 0] + x[:, 2] > 1.0, 1.0, -0.3)
    who = InterviewEngineer(x, y)
    rule_base = InterviewRuleBase(who)
    inside = np.array([[0.5, 0.5, 0.35]])
    outside = np.array([[0.5, 0.5, 0.95]])
    assert rule_base.coverage(inside)[0] == pytest.approx(1.0)
    assert rule_base.coverage(outside)[0] < 0.5
    assert rule_base.predict(outside)[1].mean() > rule_base.predict(inside)[1].mean()


def test_predicted_failure_orders_designs_correctly(engineer):
    rule_base = InterviewRuleBase(engineer)
    safe = np.array([[0.1, 0.5, 0.1]])
    doomed = np.array([[0.9, 0.5, 0.9]])
    assert rule_base.predict(doomed)[0][0, -1] > rule_base.predict(safe)[0][0, -1]
    stop = rule_base.stop()
    assert stop(safe)[0] == 0.0
    assert stop(doomed)[0] > 0.0


def test_calibration_matches_the_stated_failure_rate(engineer):
    rule_base = InterviewRuleBase(engineer)
    threshold = rule_base.calibrated_threshold(engineer, seed=3, raw_share=1.0)
    probe = np.random.default_rng(3).random((2000, 3))
    predicted = rule_base.predict(probe)[0][:, -1]
    rate = engineer.failures / engineer.attempts
    assert 0.0 <= threshold <= 1.0
    assert (predicted > threshold).mean() == pytest.approx(rate, abs=0.05)


def test_the_rule_base_yields_directions_and_a_walk(engineer):
    rule_base = InterviewRuleBase(engineer)
    sign, pull = derived_directions(rule_base, seed=0)
    assert sign[0, 0] > 0 and sign[1, 1] < 0
    assert sign[0, -1] > 0
    people = structure_population(sign, pull, rule_base.stop(), 12, seed=0)
    assert people.shape == (12, 3)
    assert np.all(people >= 0) and np.all(people <= 1)


def test_rules_read_as_sentences(engineer):
    rule_base = InterviewRuleBase(engineer)
    said = rule_base.sentences()
    assert len(said) == rule_base.n_rules
    assert all(s.startswith("If x_") for s in said)


def test_too_short_a_history_is_refused():
    x, y = synthetic(count=5)
    with pytest.raises(ValueError, match="at least 10"):
        InterviewEngineer(x, y)


def test_the_output_scale_is_an_input():
    x, y = synthetic()
    y[0, 0] = 1000.0  # one extreme attempt
    by_range = InterviewEngineer(x, y, scale="range", ballpark="levels")
    by_tertiles = InterviewEngineer(x, y, scale="tertiles", ballpark="levels")
    assert by_range.cuts[0, 1] > by_tertiles.cuts[0, 1]
    # On the stretched range nearly every attempt is "low", and the effect of x1 on f1 is silenced.
    assert by_range.ballpark[0, 0, 0] == by_range.ballpark[0, 2, 0]
    assert by_tertiles.ballpark[0, 0, 0] < by_tertiles.ballpark[0, 2, 0]
    with pytest.raises(ValueError, match="scale must be"):
        InterviewEngineer(x, y, scale="quartiles")


def test_a_stated_direction_survives_a_flat_ballpark():
    """A claim whose effect stays within one band must still give the rule base a direction."""
    generator = np.random.default_rng(3)
    x = generator.random((300, 2))
    # f1 depends weakly on x1: a clear rank correlation, but every level lands in the same band.
    f1 = 1.0 * x[:, 0] + 5.0 * x[:, 1] + 0.01 * generator.standard_normal(300)
    y = np.column_stack([f1, np.full(300, -0.3)])
    who = InterviewEngineer(x, y, budget=0, ballpark="levels")
    assert who.sign[0, 0] > 0
    assert len({int(b) for b in who.ballpark[0, :, 0] if b >= 0}) == 1
    sign, _ = derived_directions(InterviewRuleBase(who), seed=0)
    assert sign[0, 0] > 0


def test_the_short_ballpark_orders_levels_by_the_stated_direction(engineer):
    """One band per output, and the direction places low and high around it."""
    assert engineer.ballpark_form == "centre"
    for i in range(engineer.n):
        for o in range(engineer.m):
            column = engineer.ballpark[i, :, o]
            if engineer.sign[i, o] == 0:
                assert np.all(column == -1)
                continue
            assert np.all(column >= 0)
            steps = np.diff(column)
            assert np.all(steps * engineer.sign[i, o] >= 0)
            assert np.any(steps != 0)


def test_the_two_ballpark_forms_answer_differently_but_agree_on_direction():
    x, y = synthetic()
    short = InterviewEngineer(x, y, ballpark="centre")
    long = InterviewEngineer(x, y, ballpark="levels")
    assert np.array_equal(short.sign, long.sign)
    assert (short.ballpark >= 0).sum() <= (long.ballpark >= 0).sum()
    assert not np.array_equal(short.ballpark, long.ballpark)
    with pytest.raises(ValueError, match="ballpark must be"):
        InterviewEngineer(x, y, ballpark="guess")


def test_worst_designs_are_off_by_default_and_are_the_most_beaten(engineer):
    assert engineer.worst == ()
    x, y = synthetic()
    who = InterviewEngineer(x, y, worst=3)
    assert len(who.worst) == 3
    assert all(isinstance(design, WorstDesign) for design in who.worst)
    beaten = [design.beaten_by for design in who.worst]
    assert beaten == sorted(beaten, reverse=True)
    # Beaten on both objectives by most others: high f1 (x1 high) and high f2 (x2 low).
    for design in who.worst:
        assert len(design.levels) == 3 and len(design.bands) == 3
        assert design.bands[0] == 2 and design.bands[1] == 2
    with pytest.raises(ValueError, match="worst must be"):
        InterviewEngineer(x, y, worst=-1)


def test_worst_designs_become_full_antecedent_rules_that_weigh_more():
    x, y = synthetic()
    plain = InterviewRuleBase(InterviewEngineer(x, y, worst=0))
    with_worst = InterviewRuleBase(InterviewEngineer(x, y, worst=2))
    assert with_worst.n_rules == plain.n_rules + 2
    for antecedent, theta in list(zip(with_worst.antecedents, with_worst.theta, strict=True))[-2:]:
        assert len(antecedent) == 3
        assert theta == 3.0
    said = with_worst.sentences()[-1]
    assert said.startswith("If x_1 is") and " and x_3 is " in said


def test_the_engineer_keeps_no_copy_of_the_history(engineer):
    """Nothing but coarse answers survives the interview, so nothing raw can reach a rule."""
    x, _ = synthetic()
    for name, value in vars(engineer).items():
        if isinstance(value, np.ndarray):
            assert value.shape[0] != len(x) or name == "explored", name
    assert not hasattr(engineer, "_history")


def test_a_bluffing_engineer_makes_the_same_claims_about_nothing():
    x, y = synthetic()
    honest = InterviewEngineer(x, y, worst=2)
    liar = InterviewEngineer(x, y, worst=2, bluffing=True, seed=1)
    other = InterviewEngineer(x, y, worst=2, bluffing=True, seed=2)
    assert liar.bluffing and not honest.bluffing
    # Claims in the same places, and as many surprises and worst designs.
    assert np.array_equal(liar.sign != 0, honest.sign != 0)
    assert np.array_equal(liar.ballpark >= 0, honest.ballpark >= 0)
    assert len(liar.surprises) == len(honest.surprises)
    assert len(liar.worst) == len(honest.worst)
    assert liar.attempts == honest.attempts and liar.failures == honest.failures
    assert np.array_equal(liar.explored, honest.explored)
    # Different content, and different between two bluffers.
    assert not np.array_equal(liar.sign, honest.sign) or not np.array_equal(
        liar.words, honest.words
    )
    assert not np.array_equal(liar.sign, other.sign) or not np.array_equal(
        liar.ballpark, other.ballpark
    )
    rule_base = InterviewRuleBase(liar)
    assert rule_base.n_rules == InterviewRuleBase(honest).n_rules
    assert len(liar.sentences()) == len(honest.sentences())


def test_the_answers_read_as_sentences_including_worst_designs():
    x, y = synthetic()
    who = InterviewEngineer(x, y, worst=1)
    said = who.sentences()
    assert any(s.startswith("A poor design: x_1") for s in said)
