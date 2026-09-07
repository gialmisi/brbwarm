"""The directional prior: an engineer's description of the problem, as rules, as a warm start."""

from dataclasses import dataclass

import numpy as np
import pytest
from scipy.stats import spearmanr

from brbwarm.prior.directional import DirectionalRuleBase, derived_directions
from brbwarm.prior.engineer import DirectionalEngineer, spearman_columns
from brbwarm.prior.history import clustered_history, design_history
from brbwarm.prior.walk import structure_population, warm_start
from brbwarm.problem.registry import family_for


@dataclass(frozen=True)
class Cell:
    """A difficulty cell: enough of the protocol to build a boxed family."""

    n: int
    k: int
    lam: float = 0.0
    epsilon: float = 0.0


@pytest.fixture(scope="module")
def rocket():
    return family_for("rocket", Cell(n=4, k=4))


@pytest.fixture(scope="module")
def carsidec():
    return family_for("carsidec", Cell(n=7, k=7))


def measured(family, designs):
    return np.column_stack(
        [np.asarray(family.evaluate(designs)), np.asarray(family.violations(designs))]
    )


# Correlation


def test_spearman_matches_scipy_including_ties():
    g = np.random.default_rng(0)
    x = g.random((200, 3))
    y = np.column_stack([x[:, 1] + 0.1 * g.random(200), g.random(200)])
    y[::7, 0] = 0.3  # ties
    mine = spearman_columns(x, y)
    for i in range(3):
        for j in range(2):
            assert mine[i, j] == pytest.approx(spearmanr(x[:, i], y[:, j]).statistic, abs=1e-9)


def test_a_constant_column_correlates_with_nothing():
    x = np.random.default_rng(1).random((100, 3))
    assert np.all(spearman_columns(x, np.zeros((100, 1))) == 0.0)


# Engineer


def test_engineer_claims_nothing_about_an_output_that_never_moves(rocket):
    history = design_history(rocket, 100, seed=1)
    who = DirectionalEngineer(history, measured(rocket, history))
    assert np.all(who.sign[:, -1] == 0), "rocket is unconstrained; violation is constant"
    assert who.claimed > 0


def test_engineer_claims_true_directions_on_a_monotone_problem(carsidec):
    history = design_history(carsidec, 150, seed=2)
    who = DirectionalEngineer(history, measured(carsidec, history))
    # Weight rises with every thickness; the engineer must not claim otherwise.
    assert np.all(who.sign[:, 0] >= 0)
    assert (who.sign[:, 0] > 0).sum() >= 4


def test_bluffing_claims_where_the_honest_engineer_would_and_nowhere_else(rocket):
    history = design_history(rocket, 50, seed=3)
    honest = DirectionalEngineer(history, measured(rocket, history))
    who = DirectionalEngineer(history, measured(rocket, history), bluffing=True, seed=3)
    assert who.claimed == honest.claimed
    assert np.array_equal(who.sign != 0, honest.sign != 0)
    assert np.all(who.strength[who.sign != 0] > 0)
    assert np.all(who.strength[who.sign == 0] == 0)


def test_buckets_give_three_levels(rocket):
    history = design_history(rocket, 100, seed=4)
    who = DirectionalEngineer(history, measured(rocket, history), buckets=(0.35, 0.6))
    assert set(np.unique(who.strength)) <= {0.0, 0.33, 0.67, 1.0}


def test_engineer_refuses_a_history_too_short_to_read():
    with pytest.raises(ValueError):
        DirectionalEngineer(np.zeros((2, 3)), np.zeros((2, 2)))


# Rule base


def test_one_rule_per_claimed_variable_per_level():
    sign = np.array([[1.0, 0.0], [0.0, 0.0], [-1.0, 1.0]])
    strength = np.array([[0.8, 0.0], [0.0, 0.0], [0.5, 0.9]])
    rb = DirectionalRuleBase(sign, strength, referentials=5)
    assert rb.n_rules == 10, "two variables claimed, five levels each"


def test_full_strength_rule_gives_complete_directional_belief():
    rb = DirectionalRuleBase(np.array([[1.0]]), np.array([[1.0]]), referentials=5)
    high = rb.combine(np.array([[1.0]]))[0, 0]
    low = rb.combine(np.array([[0.0]]))[0, 0]
    assert high.sum() == pytest.approx(1.0, abs=1e-6)
    assert high[-1] > 0.9 and low[0] > 0.9


def test_no_claims_is_total_ignorance():
    rb = DirectionalRuleBase(np.zeros((3, 2)), np.zeros((3, 2)))
    position, ignorance = rb.predict(np.random.default_rng(0).random((5, 3)))
    assert rb.n_rules == 0
    assert np.all(ignorance == 1.0) and np.all(position == 0.5)


def test_hedged_rule_leaves_mass_unassigned():
    rb = DirectionalRuleBase(np.array([[1.0]]), np.array([[0.4]]), referentials=5)
    _, ignorance = rb.predict(np.array([[0.5]]))
    assert 0.5 < ignorance[0, 0] < 0.7


def test_averaging_is_a_distinct_combination():
    sign = np.array([[1.0], [1.0], [-1.0]])
    strength = np.array([[0.9], [0.4], [0.6]])
    x = np.random.default_rng(2).random((50, 3))
    er = DirectionalRuleBase(sign, strength).predict(x)[0]
    av = DirectionalRuleBase(sign, strength, combination="average").predict(x)[0]
    assert np.abs(er - av).max() > 1e-4


def test_derived_directions_recover_the_source_table():
    g = np.random.default_rng(5)
    sign = g.choice([-1.0, 0.0, 1.0], size=(6, 3))
    strength = np.where(sign != 0, g.uniform(0.2, 1.0, (6, 3)), 0.0)
    rb = DirectionalRuleBase(sign, strength)
    derived_sign, pull = derived_directions(rb, seed=0)
    claimed = sign != 0
    assert np.all(derived_sign[claimed] == sign[claimed])
    assert np.all(derived_sign[~claimed] == 0)
    assert np.all(pull >= 0) and np.allclose(pull.sum(axis=0)[claimed.any(axis=0)], 1.0)


def test_rejects_unknown_combination():
    with pytest.raises(ValueError):
        DirectionalRuleBase(np.ones((1, 1)), np.ones((1, 1)), combination="vote")


# Walk


def test_walk_with_the_oracle_reaches_full_feasibility(carsidec):
    history = design_history(carsidec, 150, seed=6)
    rb = DirectionalRuleBase(*_table(carsidec, history))
    sign, pull = derived_directions(rb, seed=6)
    population = structure_population(sign, pull, carsidec.violations, 30, seed=6, steps=60)
    assert population.shape == (30, 7)
    assert np.all(carsidec.violations(population) <= 0.0)


def test_model_stopped_walk_spends_no_constraint_evaluations(carsidec):
    history = design_history(carsidec, 150, seed=7)
    rb = DirectionalRuleBase(*_table(carsidec, history))
    calls = {"n": 0}

    def counting(x):
        calls["n"] += 1
        return carsidec.violations(x)

    population = warm_start(rb, 30, seed=7, steps=60)  # model stop
    assert calls["n"] == 0
    assert population.shape == (30, 7)
    assert np.all((population >= 0.0) & (population <= 1.0))
    # And it is not merely random: a meaningful share is truly feasible.
    assert (carsidec.violations(population) <= 0.0).mean() > 0.3


def test_walk_on_an_unconstrained_problem_stays_in_the_box(rocket):
    history = design_history(rocket, 100, seed=8)
    rb = DirectionalRuleBase(*_table(rocket, history))
    population = warm_start(rb, 20, seed=8, steps=40)
    assert population.shape == (20, 4)
    assert np.all((population >= 0.0) & (population <= 1.0))


def test_walk_with_no_directions_returns_nothing():
    sign, pull = np.zeros((3, 2)), np.zeros((3, 2))
    population = structure_population(
        sign, pull, lambda x: np.ones(len(np.atleast_2d(x))), 5, seed=0
    )
    assert len(population) == 0


# Histories


def test_clustered_history_stays_near_its_anchor(carsidec):
    anchor = design_history(carsidec, 20, seed=10)[0]
    history = clustered_history(carsidec, anchor, 0.05, 40, seed=10, failed_share=0.0)
    assert len(history) > 0
    assert np.abs(history - anchor).max() < 0.3
    assert np.all(carsidec.violations(history) <= 0.0)


def _table(family, history):
    who = DirectionalEngineer(history, measured(family, history))
    return who.sign, who.strength


def test_design_history_keeps_the_better_share_of_a_modest_number_of_attempts():
    """The attempts are the first count / keep_share feasible draws, ranked, and the best keep_share kept."""
    from brbwarm.prior.history import design_history
    from brbwarm.problem.registry import family_for

    family = family_for("rocket", type("Cell", (), {"n": 4, "k": 4, "lam": 0.0, "epsilon": 0.0})())
    half = design_history(family, 100, seed=5, keep_share=0.5, failed_share=0.3)
    everything = design_history(family, 100, seed=5, keep_share=1.0, failed_share=0.3)
    assert half.shape == (100, 4) and everything.shape == (100, 4)
    # With no selection, the seventy successes are the first seventy feasible draws, in merit order.
    generator = np.random.default_rng(5)
    generator.random((30, 4))  # the raw attempts are drawn first
    generator.random(family.n_objectives)  # then the weighting of the objectives
    draws = generator.random((5000, 4))
    feasible = draws[np.asarray(family.violations(draws)) <= 0.0]
    as_rows = lambda a: sorted(map(tuple, np.round(a, 12)))  # noqa: E731
    assert as_rows(everything[:70]) == as_rows(feasible[:70])
    # With selection, the seventy are a subset of the first hundred and forty feasible draws, not of all five thousand.
    first = feasible[:140]
    assert all(any(np.allclose(row, cand) for cand in first) for row in half[:70])
    assert not np.allclose(half[:70], everything[:70])


def test_a_bluffing_engineer_makes_the_same_claims_about_nothing():
    from brbwarm.prior.history import design_history
    from brbwarm.problem.registry import family_for

    family = family_for("rocket", type("Cell", (), {"n": 4, "k": 4, "lam": 0.0, "epsilon": 0.0})())
    history = design_history(family, 100, seed=2)
    measured = np.column_stack(
        [np.asarray(family.evaluate(history)), np.asarray(family.violations(history))]
    )
    honest = DirectionalEngineer(history, measured)
    liar = DirectionalEngineer(history, measured, bluffing=True, seed=2)
    assert liar.claimed == honest.claimed
    assert np.array_equal(liar.sign != 0, honest.sign != 0)
    assert not np.array_equal(liar.sign, honest.sign)


def test_the_batch_size_does_not_change_the_history():
    from brbwarm.prior.history import design_history
    from brbwarm.problem.registry import family_for

    family = family_for("rocket", type("Cell", (), {"n": 4, "k": 4, "lam": 0.0, "epsilon": 0.0})())
    assert np.allclose(
        design_history(family, 100, seed=3, batch=5000),
        design_history(family, 100, seed=3, batch=300),
    )


def test_clustered_history_remembers_failures_too():
    from brbwarm.prior.history import clustered_history, design_history
    from brbwarm.problem.registry import family_for

    family = family_for(
        "carsidec", type("Cell", (), {"n": 7, "k": 7, "lam": 0.0, "epsilon": 0.0})()
    )
    uniform = design_history(family, 100, seed=1)
    anchor = uniform[np.asarray(family.violations(uniform)) <= 0.0][0]
    history = clustered_history(family, anchor, 0.15, 100, seed=1)
    broken = np.asarray(family.violations(history)) > 0.0
    assert len(history) == 100
    assert 20 <= broken.sum() <= 30
    assert not np.any(
        np.asarray(
            family.violations(clustered_history(family, anchor, 0.15, 60, seed=1, failed_share=0.0))
        )
        > 0.0
    )


# Local reader


def test_local_directions_agree_with_the_global_ones_on_marginal_rules():
    from brbwarm.prior import DirectionalRuleBase, derived_directions, local_directions

    sign = np.array([[1.0, -1.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, -1.0]])
    strength = np.abs(sign) * 0.8
    rule_base = DirectionalRuleBase(sign, strength)
    global_sign, _ = derived_directions(rule_base, seed=0)
    for design in np.random.default_rng(0).random((5, 3)):
        local_sign, pull = local_directions(rule_base, design)
        assert np.array_equal(local_sign, global_sign)
        assert pull.shape == (3, 3)
        assert np.allclose(pull.sum(axis=0)[pull.sum(axis=0) > 0], 1.0)


def test_warm_start_reads_globally_or_locally_and_refuses_anything_else():
    from brbwarm.prior import DirectionalRuleBase, warm_start

    sign = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, 0.0]])
    rule_base = DirectionalRuleBase(sign, np.abs(sign) * 0.9)
    for reader in ("global", "local"):
        people = warm_start(rule_base, 8, seed=1, reader=reader)
        assert people.shape == (8, 2)
        assert np.all(people >= 0.0) and np.all(people <= 1.0)
    with pytest.raises(ValueError, match="reader must be"):
        warm_start(rule_base, 8, seed=1, reader="sideways")


def test_the_walk_asks_for_directions_where_it_stands():
    from brbwarm.prior import walk_population

    asked = []

    def directions(design):
        asked.append(design.copy())
        sign = np.array([[1.0, 1.0], [1.0, 1.0]])
        return sign, np.full((2, 2), 0.5)

    def feasibility(designs):
        return np.maximum(designs.sum(axis=1) - 1.0, 0.0)

    people = walk_population(directions, 2, feasibility, 6, seed=2)
    assert people.shape == (6, 2)
    assert np.all(people.sum(axis=1) <= 1.0 + 1e-9)
    assert len(asked) >= 6


def test_a_smaller_keep_share_does_not_shorten_the_history():
    from brbwarm.prior import design_history
    from brbwarm.problem.registry import family_for

    class _Cell:
        n, k, lam, epsilon = 3, 3, 0.0, 0.0

    family = family_for("truss", _Cell())
    half = design_history(family, 40, seed=1, keep_share=0.5)
    quarter = design_history(family, 40, seed=1, keep_share=0.25)
    assert len(half) == 40
    assert len(quarter) == 40


def test_the_directional_engineer_keeps_no_copy_of_the_history():
    from brbwarm.prior import DirectionalEngineer

    generator = np.random.default_rng(0)
    x = generator.random((50, 3))
    y = np.column_stack([x[:, 0], -x[:, 1], np.where(x[:, 2] > 0.7, 1.0, -0.3)])
    who = DirectionalEngineer(x, y)
    assert not hasattr(who, "history")
    assert all(
        value.shape[0] != 50 for value in vars(who).values() if isinstance(value, np.ndarray)
    )


def test_the_lattice_covers_every_trade_off_with_the_corners_first():
    from brbwarm.prior import simplex_lattice

    for m, count in ((2, 42), (3, 105), (5, 126), (3, 4)):
        weights = simplex_lattice(m, count)
        assert weights.shape == (count, m)
        assert np.allclose(weights.sum(axis=1), 1.0)
        assert np.all(weights >= 0.0)
        corners = {tuple(row) for row in np.eye(m)}
        assert corners <= {tuple(row) for row in weights}
    two = simplex_lattice(2, 5)
    assert np.allclose(np.sort(two[:, 0]), [0.0, 0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError, match="at least one"):
        simplex_lattice(0, 5)


def test_a_lattice_walk_reaches_both_ends_of_a_two_objective_front():
    """With corner weightings in the schedule, the walk lands on each objective's own extreme."""
    from brbwarm.prior import DirectionalRuleBase, warm_start

    # f1 falls with x1, f2 falls with x2, and the boundary is x1 + x2 <= 1.
    sign = np.array([[-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]])
    rule_base = DirectionalRuleBase(sign, np.abs(sign))

    def boundary(designs):
        return np.maximum(designs.sum(axis=1) - 1.0, 0.0)

    people = warm_start(rule_base, 12, seed=0, feasibility=boundary, weights="lattice")
    assert people.shape == (12, 2)
    # Every member is walked onto the boundary, and the members are spread along it.
    assert np.allclose(people.sum(axis=1), 1.0, atol=0.02)
    assert people[:, 0].max() - people[:, 0].min() > 0.6
    with pytest.raises(ValueError, match="weights must be"):
        warm_start(rule_base, 12, seed=0, weights="spiral")
