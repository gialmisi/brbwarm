"""The DESDEO wrapping is numerically identical to the plain callable."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from desdeo.problem.evaluator import PolarsEvaluator

from brbwarm.config import FactorGrid
from brbwarm.glue.population import population_to_frame, variable_symbols
from brbwarm.glue.problem_adapter import as_desdeo_problem
from brbwarm.problem.family import ProblemFamily

GRID = FactorGrid.model_validate(
    yaml.safe_load((Path(__file__).parent / "data" / "problem_grid.yaml").read_text())
)
CELLS = [cell for cell in GRID.cells() if cell.k <= cell.n]
IDS = [f"n{c.n}-k{c.k}-lam{c.lam}-eps{c.epsilon}" for c in CELLS]


@pytest.fixture(params=CELLS, ids=IDS)
def family(request):
    return ProblemFamily.from_cell(request.param)


def _desdeo_objectives(problem, population):
    frame = population_to_frame(population, variable_symbols(population.shape[1]))
    evaluated = PolarsEvaluator(problem).evaluate(frame)
    return evaluated.select("f_1", "f_2", "f_3").to_numpy()


def test_the_wrapped_problem_matches_the_callable(family):
    problem = as_desdeo_problem(family)
    population = np.random.default_rng(0).random((32, family.n))
    np.testing.assert_allclose(
        _desdeo_objectives(problem, population), family.evaluate(population), rtol=1e-10, atol=1e-12
    )


def test_the_wrapped_problem_reproduces_the_front_on_the_needle(family):
    problem = as_desdeo_problem(family)
    np.testing.assert_allclose(
        _desdeo_objectives(problem, family.analytic_pareto_set(25)),
        family.analytic_front(25),
        rtol=1e-10,
        atol=1e-12,
    )


def test_variables_are_declared_over_the_unit_cube(family):
    problem = as_desdeo_problem(family)
    assert [variable.symbol for variable in problem.variables] == variable_symbols(family.n)
    assert all(variable.lowerbound == 0.0 for variable in problem.variables)
    assert all(variable.upperbound == 1.0 for variable in problem.variables)


def test_three_objectives_are_declared_for_minimisation(family):
    problem = as_desdeo_problem(family)
    assert [objective.symbol for objective in problem.objectives] == ["f_1", "f_2", "f_3"]
    assert all(not objective.maximize for objective in problem.objectives)


def test_a_problem_without_filler_variables_still_evaluates():
    family = ProblemFamily(n=3, k=3, lam=1.0, epsilon=0.5)
    problem = as_desdeo_problem(family)
    population = np.random.default_rng(1).random((8, 3))
    np.testing.assert_allclose(
        _desdeo_objectives(problem, population), family.evaluate(population), atol=1e-12
    )
    np.testing.assert_allclose(family.filler(population), 0.0)


def test_the_wrapped_problem_is_usable_as_an_emo_problem(family):
    """The generated problem is accepted by the machinery that will consume it."""
    from desdeo.emo.options.algorithms import nsga3_options
    from desdeo.emo.options.generator import ArchiveGeneratorOptions
    from desdeo.emo.options.templates import emo_constructor

    problem = as_desdeo_problem(family)
    population = np.random.default_rng(2).random((12, family.n))

    options = nsga3_options()
    options.template.termination.max_generations = 2
    options.template.generator = ArchiveGeneratorOptions(
        solutions=population_to_frame(population, variable_symbols(family.n)),
        outputs=pl.DataFrame(),
    )

    result = emo_constructor(options, problem)[0]()
    assert result.optimal_variables.height > 0
