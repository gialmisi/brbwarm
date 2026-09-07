"""Reading a final population back to the engineer through the rule base."""

import numpy as np
import pytest

from brbwarm.config import EngineerConfig
from brbwarm.explain import (
    HELD,
    REVERSED,
    VANISHED,
    claims_against_front,
    expectations,
    explain,
    good_design_ranges,
    render,
    summary,
)
from brbwarm.prior import InterviewEngineer, InterviewRuleBase
from brbwarm.problem import problem


def _synthetic(count=300, seed=0):
    """Three variables: f1 rises with x1, f2 falls with x2, failure when x1 + x3 is large."""
    generator = np.random.default_rng(seed)
    x = generator.random((count, 3))
    f1 = x[:, 0] + 0.05 * generator.standard_normal(count)
    f2 = -x[:, 1] + 0.05 * generator.standard_normal(count)
    violation = np.where(x[:, 0] + x[:, 2] > 1.3, 1.0, -0.3)
    return x, np.column_stack([f1, f2, violation])


def test_a_stated_effect_is_held_reversed_or_vanished_by_the_final_designs():
    x, y = _synthetic()
    who = InterviewEngineer(x, y)
    assert who.sign[0, 0] > 0 and who.sign[1, 1] < 0
    # Final designs where f1 still rises with x1 but f2 no longer moves with x2.
    generator = np.random.default_rng(1)
    designs = generator.random((80, 3))
    objectives = np.column_stack([designs[:, 0], generator.random(80)])
    claims, unstated = claims_against_front(who, designs, objectives)
    by = {(c.variable, c.output): c for c in claims}
    assert by[(0, 0)].verdict == HELD and by[(0, 0)].agree > 0.8
    assert by[(1, 1)].verdict == VANISHED
    for claim in claims:
        assert claim.agree + claim.contradict == pytest.approx(1.0)
    # Reverse the first effect and the verdict follows.
    reversed_claims, _ = claims_against_front(
        who, designs, np.column_stack([-designs[:, 0], objectives[:, 1]])
    )
    assert {(c.variable, c.output): c for c in reversed_claims}[(0, 0)].verdict == REVERSED


def test_an_effect_the_engineer_never_mentioned_is_reported_when_it_shapes_the_front():
    x, y = _synthetic()
    who = InterviewEngineer(x, y)
    assert who.sign[2, 0] == 0
    designs = np.random.default_rng(2).random((80, 3))
    objectives = np.column_stack([designs[:, 2], -designs[:, 1]])
    _, unstated = claims_against_front(who, designs, objectives)
    assert any(i == 2 and o == 0 and r > 0.3 for i, o, r in unstated)


def test_expectations_use_the_engineers_own_bands():
    x, y = _synthetic()
    who = InterviewEngineer(x, y)
    rule_base = InterviewRuleBase(who)
    designs = np.random.default_rng(3).random((10, 3))
    rows, agreement = expectations(
        who, rule_base, designs, np.column_stack([designs[:, 0], -designs[:, 1]])
    )
    assert len(rows) == 10 and agreement.shape == (10, 2)
    for row in rows:
        assert set(row.expected) <= {0, 1, 2} and set(row.actual) <= {0, 1, 2}
        assert len(row.levels) == 3


def test_ranges_are_percentiles_per_variable():
    designs = np.random.default_rng(4).random((200, 3))
    ranges = good_design_ranges(designs)
    assert ranges.shape == (3, 2)
    assert np.all(ranges[:, 0] < ranges[:, 1])
    assert np.all(ranges[:, 0] > 0.0) and np.all(ranges[:, 1] < 1.0)


@pytest.fixture(scope="module")
def tbeam_explanation():
    tbeam = problem("mcwb_tbeam")
    settings = EngineerConfig(history=60)
    honest = explain(tbeam, 1, population=10, evaluations=40, engineer=settings)
    bluffer = explain(tbeam, 1, population=10, evaluations=40, engineer=settings, bluffing=True)
    return tbeam, honest, bluffer


def test_the_readings_cover_every_stated_effect_and_every_design(tbeam_explanation):
    tbeam, honest, _ = tbeam_explanation
    stated = int((honest.engineer.sign[:, :-1] != 0).sum())
    assert len(honest.claims) == stated
    assert len(honest.expectations) == len(honest.designs)
    assert honest.ranges.shape == (tbeam.n, 2)
    assert honest.contrast is not None and honest.contrast.moves
    counts = summary(honest)["claims"]
    assert sum(counts.values()) == stated


def test_the_seed_of_the_contrast_is_evaluated_by_the_problem(tbeam_explanation):
    tbeam, honest, _ = tbeam_explanation
    contrast = honest.contrast
    np.testing.assert_allclose(contrast.seed_objectives, tbeam.evaluate(contrast.seed[None, :])[0])
    assert contrast.seed_feasible == bool(tbeam.violations(contrast.seed[None, :])[0] <= 0.0)


def test_the_rendering_carries_the_four_readings_and_the_bluffer_line(tbeam_explanation):
    tbeam, honest, bluffer = tbeam_explanation
    text = render(
        honest,
        bluffer,
        tbeam,
        variables=["weld height", "weld length", "beam height", "beam thickness"],
        outputs=["cost", "deflection"],
        variable_scale=1000.0,
        variable_unit="mm",
    )
    for heading in (
        "## Where the good designs are",
        "## Which stated effects hold among the good designs",
        "## What the rule base expected of three designs",
        "## One design against the one the engineer would have built",
    ):
        assert heading in text
    assert "Bluffer, the same interview answered at random" in text
    assert "beam thickness" in text and "mm" in text
    assert "Your knowledge would have built" in text
