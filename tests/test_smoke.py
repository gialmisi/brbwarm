"""The three pieces import together and each does something real."""

import numpy as np
import polars as pl


def test_imports_desdeo_brb_and_runs_a_function():
    import desdeo_brb
    from desdeo_brb.utils import generate_uniform_referential_values

    assert hasattr(desdeo_brb, "BRBModel")

    values = generate_uniform_referential_values(0.0, 1.0, 3)
    np.testing.assert_allclose(values, [0.0, 0.5, 1.0])


def test_imports_desdeo_emo_template_and_runs_a_function():
    from desdeo.emo.methods.templates import template1, template_xlemoo
    from desdeo.emo.options.algorithms import nsga3_options
    from desdeo.emo.options.generator import ArchiveGeneratorOptions

    assert callable(template1)
    # The mode-switch seam an in-loop learning mode would hook into.
    assert callable(template_xlemoo)

    options = nsga3_options()
    assert options.template.name == "Template1"
    # The entry point through which an external initial population is supplied.
    assert ArchiveGeneratorOptions.__name__ in str(type(options.template).model_fields["generator"])


def test_imports_brbwarm_and_runs_a_function():
    import brbwarm
    from brbwarm.glue import population_to_frame
    from brbwarm.harness import derive_seed

    assert brbwarm.__version__

    frame = population_to_frame(np.zeros((2, 3)))
    assert isinstance(frame, pl.DataFrame)
    assert frame.columns == ["x_1", "x_2", "x_3"]

    assert derive_seed(0, "cold", 1) == derive_seed(0, "cold", 1)


def test_the_three_compose_end_to_end():
    """A trivial cell: brbwarm builds a population, DESDEO consumes it as init."""
    from desdeo.emo.options.generator import ArchiveGeneratorOptions
    from desdeo.emo.options.templates import emo_constructor
    from desdeo.problem.testproblems import dtlz2

    from brbwarm.glue import population_to_frame
    from brbwarm.glue.population import variable_symbols
    from brbwarm.harness.seeds import rng

    n_variables, population_size = 5, 20
    problem = dtlz2(n_variables=n_variables, n_objectives=3)

    population = rng(0, "smoke", "init").random((population_size, n_variables))
    frame = population_to_frame(population, variable_symbols(n_variables))

    options = _nsga3_options_for(budget=2)
    options.template.generator = ArchiveGeneratorOptions(solutions=frame, outputs=pl.DataFrame())

    run, extras = emo_constructor(options, problem)
    result = run()

    assert result.optimal_variables.height > 0
    assert extras.archive is not None
    assert extras.archive.selections is not None


def _nsga3_options_for(budget: int):
    from desdeo.emo.options.algorithms import nsga3_options

    options = nsga3_options()
    options.template.termination.max_generations = budget
    return options
