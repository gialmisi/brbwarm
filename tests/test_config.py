"""The factor grid is config-driven and its cell ids round-trip."""

import pytest
import yaml
from pydantic import ValidationError

from brbwarm.config import ExperimentConfig, FactorCell, FactorGrid

GRID = {
    "n": [5, 10],
    "k": [3],
    "lambda": [0.0, 0.5],
    "epsilon": [0.01],
    "quality": [1.0],
    "regions": [1],
    "population": [21],
    "addressed": [1, 2],
    "budget": [50],
}


def test_cell_id_round_trips():
    cell = FactorCell(
        n=5,
        k=3,
        **{"lambda": 0.25},
        epsilon=0.01,
        quality=1.0,
        regions=1,
        population=21,
        addressed=2,
        budget=50,
    )
    assert FactorCell.from_cell_id(cell.cell_id) == cell


def test_cell_id_is_a_safe_path_component():
    cell = FactorCell(
        n=5,
        k=3,
        **{"lambda": 0.25},
        epsilon=0.01,
        quality=1.0,
        regions=1,
        population=21,
        addressed=2,
        budget=50,
    )
    assert "/" not in cell.cell_id
    assert " " not in cell.cell_id


def test_grid_expands_to_the_full_cartesian_product():
    grid = FactorGrid.model_validate(GRID)
    cells = grid.cells()
    assert len(cells) == 2 * 1 * 2 * 1 * 1 * 2 * 1
    assert len({cell.cell_id for cell in cells}) == len(cells)


def test_lambda_is_exposed_under_its_paper_name():
    grid = FactorGrid.model_validate(GRID)
    assert grid.lam == [0.0, 0.5]


def test_config_loads_from_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump({"arms": ["cold", "warm"], "seeds": [1, 2], "factors": GRID}),
        encoding="utf-8",
    )
    config = ExperimentConfig.from_yaml(path)
    assert config.arms == ["cold", "warm"]
    assert len(config.cell_ids()) == 8


def test_empty_factor_is_rejected():
    with pytest.raises(ValueError, match="at least one value"):
        FactorGrid.model_validate({**GRID, "n": []})


def test_duplicate_seeds_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        ExperimentConfig(arms=["cold"], seeds=[1, 1], factors=FactorGrid.model_validate(GRID))


def test_malformed_cell_id_is_rejected():
    with pytest.raises(ValueError, match="Malformed|missing"):
        FactorCell.from_cell_id("n-5_k-3")


def test_more_regions_than_antecedents_is_refused():
    """Naming a variables in three bands admits at most 3 ** a antecedents.

    Asking for more rules than that cannot be satisfied however the efficient
    cells fall, so it is caught when the sweep is configured rather than part
    way through running it.
    """
    with pytest.raises(ValidationError, match=r"3 \*\* addressed"):
        FactorCell(
            n=5,
            k=5,
            **{"lambda": 0.0},
            epsilon=0.0,
            quality=1.0,
            regions=10,
            addressed=2,
            population=21,
            budget=10,
        )


def test_the_bound_is_the_combinatorial_one_and_no_tighter():
    """Exactly 3 ** addressed is allowed; a problem may still admit fewer.

    The config cannot know how a particular problem's cells project, so it
    enforces only what is impossible in principle. The generator raises for
    what is impossible on the problem in hand.
    """
    FactorCell(
        n=5,
        k=5,
        **{"lambda": 0.0},
        epsilon=0.0,
        quality=1.0,
        regions=9,
        addressed=2,
        population=21,
        budget=10,
    )


def test_the_cell_id_carries_both_axes():
    cell = FactorCell(
        n=5,
        k=5,
        **{"lambda": 0.0},
        epsilon=0.0,
        quality=1.0,
        regions=4,
        addressed=2,
        population=21,
        budget=10,
    )

    assert "regions-4" in cell.cell_id
    assert "addressed-2" in cell.cell_id
    assert FactorCell.from_cell_id(cell.cell_id) == cell
