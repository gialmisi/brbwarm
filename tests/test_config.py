"""The factor grid is config-driven and its cell ids round-trip."""

import pytest
import yaml

from brbwarm.config import ExperimentConfig, FactorCell, FactorGrid

GRID = {
    "n": [5, 10],
    "k": [3],
    "lambda": [0.0, 0.5],
    "epsilon": [0.01],
    "quality": [1.0],
    "coverage": [0.5, 1.0],
    "budget": [50],
}


def test_cell_id_round_trips():
    cell = FactorCell(
        n=5, k=3, **{"lambda": 0.25}, epsilon=0.01, quality=1.0, coverage=0.5, budget=50
    )
    assert FactorCell.from_cell_id(cell.cell_id) == cell


def test_cell_id_is_a_safe_path_component():
    cell = FactorCell(
        n=5, k=3, **{"lambda": 0.25}, epsilon=0.01, quality=1.0, coverage=0.5, budget=50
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
