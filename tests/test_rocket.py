"""The rocket injector design problem, read on the unit cube.

Kept alongside crashworthiness for contrast rather than similarity. A much
larger share of its cells is efficient, so it asks less of a prior, and a
warm-start benefit that appears on one and not the other says something about
which problems a belief rule prior helps with.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import pytest
from desdeo.problem.evaluator import PolarsEvaluator
from desdeo.problem.testproblems import rocket_injector_design

from brbwarm.problem.boxed import BoxedProblem
from brbwarm.problem.registry import ROCKET, available_problems, family_for

N_VARIABLES = 4


@dataclass(frozen=True)
class Cell:
    """The bit of a factor cell a problem reads."""

    n: int
    k: int
    lam: float = 0.0
    epsilon: float = 0.0


def _family(k: int = N_VARIABLES) -> BoxedProblem:
    return BoxedProblem(ROCKET, rocket_injector_design, k=k)


def test_registered():
    assert ROCKET in available_problems()
    family = family_for(ROCKET, Cell(n=N_VARIABLES, k=3))
    assert family.n == N_VARIABLES
    assert family.k == 3


def test_evaluation_matches_desdeo_in_its_own_units():
    family = _family()
    rng = np.random.default_rng(0)
    unit = rng.random((150, N_VARIABLES))

    original = rocket_injector_design()
    evaluator = PolarsEvaluator(original)
    frame = pl.DataFrame(
        family.to_units(unit),
        schema=[variable.symbol for variable in original.variables],
        orient="row",
    )
    symbols = [objective.symbol for objective in original.objectives]
    theirs = frame.pipe(evaluator.evaluate).select(symbols).to_numpy()

    np.testing.assert_array_equal(family.evaluate(unit), theirs)


def test_the_problem_is_read_on_the_unit_cube():
    for variable in _family().desdeo_problem().variables:
        assert variable.lowerbound == 0.0
        assert variable.upperbound == 1.0


def test_efficient_cells_are_mutually_non_dominated():
    family = _family()
    efficient = family.efficient_cells()
    objectives = np.vstack([family.cell_to_true_objectives(cell) for cell in efficient])

    for index in range(len(objectives)):
        others = np.delete(objectives, index, axis=0)
        dominated = np.any(
            np.all(others <= objectives[index], axis=1) & np.any(others < objectives[index], axis=1)
        )
        assert not dominated


def test_it_is_less_selective_than_crashworthiness():
    """The contrast this problem is here for, pinned so it cannot drift.

    Thirty-four of eighty-one cells are efficient, against twenty-one of two
    hundred and forty-three for crashworthiness. A prior therefore has far less
    to tell an optimiser here, and the count is asserted so that a change in
    DESDEO's objectives is noticed rather than absorbed.
    """
    family = _family()

    assert len(family.all_cells()) == 3**N_VARIABLES
    assert len(family.efficient_cells()) == 34


def test_no_variable_traces_the_front():
    assert _family().free_variables == ()


def test_from_cell_checks_the_width():
    with pytest.raises(ValueError, match=f"{N_VARIABLES} variables"):
        family_for(ROCKET, Cell(n=9, k=3))


def test_a_missing_front_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr("brbwarm.problem.reference.DEFAULT_DIRECTORY", tmp_path)

    with pytest.raises(FileNotFoundError, match="No reference front"):
        _family().analytic_front(100)


def test_the_wrapper_does_not_assume_a_naming_convention():
    """This problem names its variables a, DHA, DOA and OPTT.

    Nothing in the pipeline may assume the x_1..x_n convention that DESDEO's
    synthetic problems happen to follow. A real problem names its variables
    after what they are.
    """
    original = rocket_injector_design()
    assert [variable.symbol for variable in original.variables] != [
        f"x_{index + 1}" for index in range(N_VARIABLES)
    ]

    # The restated problem renames them, and the objectives still find the
    # symbols they refer to through the extra functions.
    family = _family()
    assert [variable.symbol for variable in family.desdeo_problem().variables] == [
        f"u_{index + 1}" for index in range(N_VARIABLES)
    ]
    assert np.all(np.isfinite(family.evaluate(np.full((1, N_VARIABLES), 0.5))))


def test_an_emo_run_accepts_this_problem():
    """run_emo must read the symbols off the problem rather than assume them.

    Before it did, a problem naming its variables anything else failed inside
    DESDEO's generator with a message about columns and nothing about naming.
    """
    from brbwarm.config import EMOConfig
    from brbwarm.glue.emo import nearest_lattice_size, run_emo
    from brbwarm.glue.problem_adapter import as_desdeo_problem
    from brbwarm.prior.initialization import cold_latin_hypercube

    family = _family()
    size = nearest_lattice_size(20)
    record, _ = run_emo(
        as_desdeo_problem(family),
        cold_latin_hypercube(size, family.n, seed=1),
        EMOConfig(engine="desdeo", population_size=size),
        2,
        1,
        algorithm="nsga3",
    )

    assert len(record) > 0


def test_the_run_record_names_objectives_by_position():
    """A record must not carry a problem's own objective names.

    This problem calls its objectives TF_max, TT_max and Xcc_max. Everything
    downstream, the metrics, the stored fronts, the dashboard, refers to them
    by position, so a record carrying the problem's own names fails far from
    where the naming was decided. It cost a reference front to learn that.
    """
    from brbwarm.config import EMOConfig
    from brbwarm.glue.emo import nearest_lattice_size, run_emo
    from brbwarm.glue.problem_adapter import as_desdeo_problem
    from brbwarm.prior.initialization import cold_latin_hypercube

    original = rocket_injector_design()
    own_names = [objective.symbol for objective in original.objectives]
    assert own_names == ["TF_max", "TT_max", "Xcc_max"]

    family = _family()
    size = nearest_lattice_size(20)
    record, _ = run_emo(
        as_desdeo_problem(family),
        cold_latin_hypercube(size, family.n, seed=1),
        EMOConfig(engine="desdeo", population_size=size),
        2,
        1,
        algorithm="nsga3",
    )

    for index in range(3):
        assert f"f_{index + 1}" in record.columns
    for name in own_names:
        assert name not in record.columns
