"""The nine two-objective engineering problems build, evaluate, and carry their constraints."""

import numpy as np
import pytest

from brbwarm.problem.registry import problem

# name, variables, constraints as DESDEO declares them
NINE = [
    ("fourbar", 4, 0),
    ("vessel", 4, 3),
    ("hatch", 2, 4),
    ("mcwb_solid", 4, 4),
    ("mcwb_hollow", 5, 5),
    ("mcwb_tbeam", 4, 5),
    ("mcwb_channel", 6, 7),
    ("mcwb_tapered", 7, 8),
    ("mcwb_ragsdell", 4, 4),
]


@pytest.mark.parametrize(("name", "n", "constraints"), NINE)
def test_builds_at_two_objectives_with_its_constraints(name, n, constraints):
    family = problem(name)
    assert family.n == n
    assert family.n_objectives == 2
    assert len(family._original.constraints or []) == constraints


@pytest.mark.parametrize(("name", "n", "constraints"), NINE)
def test_evaluates_on_the_unit_cube(name, n, constraints):
    """The welded beam variants need the problem's constants forwarded; this is what caught it."""
    family = problem(name)
    x = np.random.default_rng(0).random((50, n))
    objectives = np.asarray(family.evaluate(x))
    violations = np.asarray(family.violations(x))
    assert objectives.shape == (50, 2)
    assert np.all(np.isfinite(objectives))
    assert violations.shape == (50,)
    assert np.all(violations >= 0.0)
    if constraints == 0:
        assert np.all(violations == 0.0)


def test_water_management_has_five_objectives_and_seven_constraints():
    from brbwarm.problem.registry import problem

    class _Cell:
        n, k, lam, epsilon = 3, 3, 0.0, 0.0

    family = problem("water")
    x = np.random.default_rng(0).random((50, 3))
    assert family.n == 3 and family.n_objectives == 5
    assert family.evaluate(x).shape == (50, 5)
    violations = family.violations(x)
    assert violations.shape == (50,) and np.all(violations >= 0.0)
    assert len(family._original.constraints) == 7
