"""The sandbox turns an edited grid into a prior, a population, and a run."""

import numpy as np
import pytest

from brbwarm.prior.brb import BRBPrior
from brbwarm.prior.rules import Referential
from brbwarm.sandbox import model

SCENARIO = model.Scenario(n=6, k=4, lam=4.0, epsilon=0.01, population_size=24, budget=4, seed=1)
FAMILY = SCENARIO.family()
FRONT = FAMILY.analytic_front(120)


def test_blank_rows_say_nothing():
    rows = model.blank_rows(FAMILY, count=2)
    assert len(rows) == 2
    assert all(row[name] == model.SILENT for row in rows for name in model.variable_names(FAMILY))


def test_a_blank_grid_is_refused_with_a_usable_message():
    with pytest.raises(ValueError, match="Rule 1 comments on no variable"):
        model.rule_set_from_rows(model.blank_rows(FAMILY), FAMILY)


def test_correct_rules_describe_the_efficient_regions():
    rows = model.oracle_rows(FAMILY, addressed=FAMILY.k)
    rule_set = model.rule_set_from_rows(rows, FAMILY)
    prior = BRBPrior.construct_from_rules(rule_set)

    believed = {tuple(sorted(cell)) for cell in prior.believed_efficient_cells()}
    oracle = {tuple(enumerate(cell)) for cell in FAMILY.efficient_cells()}
    assert believed == oracle


@pytest.mark.parametrize("addressed", [1, 2, 4])
def test_correct_rules_comment_on_the_requested_number_of_variables(addressed):
    rows = model.oracle_rows(FAMILY, addressed=addressed)
    rule_set = model.rule_set_from_rows(rows, FAMILY)
    assert len(rule_set.addressed_variables) == addressed


def test_an_impossible_variable_count_is_refused():
    with pytest.raises(ValueError, match=r"addressed must be in \[1, 4\]"):
        model.oracle_rows(FAMILY, addressed=99)


def test_a_hand_written_grid_becomes_the_rules_it_describes():
    rows = [
        {
            "x_1": "low",
            "x_2": "low",
            "x_3": model.SILENT,
            "x_4": model.SILENT,
            "f_1": "low",
            "f_2": "high",
            "f_3": "medium",
            "weight": 2.0,
        },
        {
            "x_1": "high",
            "x_2": model.SILENT,
            "x_3": "high",
            "x_4": model.SILENT,
            "f_1": "high",
            "f_2": "low",
            "f_3": "medium",
            "weight": 1.0,
        },
    ]
    rule_set = model.rule_set_from_rows(rows, FAMILY)

    assert len(rule_set.rules) == 2
    assert rule_set.rules[0].antecedent == {0: Referential.LOW, 1: Referential.LOW}
    assert rule_set.rules[1].antecedent == {0: Referential.HIGH, 2: Referential.HIGH}
    # Rules may name different variables from one another.
    assert rule_set.addressed_variables == (0, 1, 2)
    assert rule_set.normalised_weights() == pytest.approx([2 / 3, 1 / 3])


def test_a_non_positive_weight_is_refused():
    rows = model.oracle_rows(FAMILY, addressed=2)
    rows[0]["weight"] = 0.0
    with pytest.raises(ValueError, match="weights must be positive"):
        model.rule_set_from_rows(rows, FAMILY)


def test_populations_are_built_for_both_arms():
    rule_set = model.rule_set_from_rows(model.oracle_rows(FAMILY, FAMILY.k), FAMILY)
    populations = model.initial_populations(SCENARIO, rule_set)

    assert set(populations) == {model.WARM, model.COLD}
    for population in populations.values():
        assert population.shape == (SCENARIO.population_size, SCENARIO.n)
        assert ((population >= 0.0) & (population <= 1.0)).all()


def test_correct_rules_start_nearer_the_front_than_a_cold_start():
    rule_set = model.rule_set_from_rows(model.oracle_rows(FAMILY, FAMILY.k), FAMILY)
    populations = model.initial_populations(SCENARIO, rule_set)
    diagnostics = {
        label: model.population_diagnostics(FAMILY, population, FRONT)
        for label, population in populations.items()
    }
    assert diagnostics[model.WARM]["igd"] < diagnostics[model.COLD]["igd"]
    assert diagnostics[model.WARM]["coupling"] < diagnostics[model.COLD]["coupling"]


@pytest.mark.slow
def test_running_both_arms_gives_a_curve_each():
    rule_set = model.rule_set_from_rows(model.oracle_rows(FAMILY, FAMILY.k), FAMILY)
    populations = model.initial_populations(SCENARIO, rule_set)
    records = model.run_arms(SCENARIO, populations)
    curves = model.igd_curves(FAMILY, records, FRONT)

    assert set(curves) == {model.WARM, model.COLD}
    for values in curves.values():
        assert len(values) == SCENARIO.budget
        assert all(value > 0 for value in values)
    assert model.objectives_at(records[model.WARM]).shape[1] == 3
    assert model.objectives_at(records[model.WARM], 1).shape[1] == 3


def test_the_scenario_describes_a_usable_family():
    family = SCENARIO.family()
    assert family.n == SCENARIO.n
    assert family.evaluate(np.zeros(SCENARIO.n)).shape == (1, 3)


def test_an_empty_weight_cell_means_unweighted():
    """A blank numeric cell is not the same as a zero, and must not become one."""
    rows = model.oracle_rows(FAMILY, addressed=2)
    rows[0]["weight"] = None
    rows[1]["weight"] = float("nan")
    rule_set = model.rule_set_from_rows(rows, FAMILY)
    assert all(rule.weight == 1.0 for rule in rule_set.rules)


def _app():
    """Return the sandbox app ready to run, or skip if Streamlit is absent."""
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import brbwarm.sandbox.app as sandbox_app

    return AppTest.from_file(str(Path(sandbox_app.__file__)), default_timeout=300)


def test_the_interface_loads_without_error():
    app = _app()
    app.run()
    assert not app.exception
    assert [element.value for element in app.title] == ["Prior sandbox"]
    assert "The rules" in [element.value for element in app.subheader]


def test_a_blank_grid_reports_the_problem_rather_than_crashing():
    app = _app()
    app.run()
    app.radio[0].set_value("Blank").run()
    assert not app.exception
    assert "comments on no variable" in app.error[0].value


def test_nothing_is_claimed_before_a_run():
    app = _app()
    app.run()
    assert "Nothing run yet." in [element.value for element in app.info]


@pytest.mark.slow
def test_running_from_the_interface_produces_curves_and_plots():
    app = _app()
    app.run()
    sliders = app.sidebar.slider
    sliders[0].set_value(6)  # decision variables
    sliders[1].set_value(4)  # key variables
    sliders[2].set_value(30)  # population size
    sliders[3].set_value(20)  # budget
    app.run()
    assert not app.exception

    app.button[0].click().run()
    assert not app.exception
    # Initial population, convergence, and final population.
    assert len(app.get("plotly_chart")) == 3


def test_an_objective_can_be_left_uncommented():
    """A comment naming f_1 and f_2 says nothing at all about f_3."""
    rows = [
        {
            "x_1": "low",
            "x_2": model.SILENT,
            "x_3": model.SILENT,
            "x_4": model.SILENT,
            "f_1": "low",
            "f_2": "medium",
            "f_3": model.SILENT,
            "weight": 1.0,
        }
    ]
    rule_set = model.rule_set_from_rows(rows, FAMILY)
    rule = rule_set.rules[0]
    assert rule.consequents[2] == {}
    assert rule.ignorance(2) == pytest.approx(1.0)
    assert rule.ignorance(0) == pytest.approx(0.0)


def test_silence_is_offered_for_consequents_as_well_as_antecedents():
    assert model.SILENT in model.CONSEQUENT_CHOICES
    assert model.SILENT in model.ANTECEDENT_CHOICES
