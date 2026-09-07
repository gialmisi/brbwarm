"""A boxed problem handed to DESDEO evaluates as the problem itself does."""

import numpy as np
import polars as pl
from desdeo.problem.evaluator import PolarsEvaluator

from brbwarm.glue.population import population_to_frame
from brbwarm.glue.problem_adapter import as_desdeo_problem
from brbwarm.problem import problem


def test_the_adapter_returns_the_unit_cube_problem():
    rocket = problem("rocket")
    desdeo_problem = as_desdeo_problem(rocket)
    assert [v.symbol for v in desdeo_problem.variables] == [f"u_{i + 1}" for i in range(rocket.n)]
    assert all(v.lowerbound == 0.0 and v.upperbound == 1.0 for v in desdeo_problem.variables)


def test_desdeo_evaluates_what_the_problem_evaluates():
    rocket = problem("rocket")
    points = np.random.default_rng(0).random((20, rocket.n))
    frame = population_to_frame(points, [f"u_{i + 1}" for i in range(rocket.n)])
    evaluated = PolarsEvaluator(as_desdeo_problem(rocket)).evaluate(frame)
    columns = [o.symbol for o in as_desdeo_problem(rocket).objectives]
    np.testing.assert_allclose(evaluated.select(columns).to_numpy(), rocket.evaluate(points))


def test_the_problem_is_built_once():
    rocket = problem("rocket")
    assert as_desdeo_problem(rocket) is as_desdeo_problem(rocket)
    assert isinstance(
        population_to_frame(np.zeros((1, rocket.n)), [f"u_{i + 1}" for i in range(rocket.n)]),
        pl.DataFrame,
    )
