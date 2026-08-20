"""The dashboard reads a results tree and refuses misleading overlays."""

import json

import numpy as np
import polars as pl
import pytest

from brbwarm.dashboard.data import (
    REAL_ENGINE,
    discover_runs,
    generation_range,
    load_metrics,
    objectives_at,
    reference_front,
)

CELL = "n-4_k-2_lam-0.1_epsilon-0.01_quality-1.0_coverage-1.0_budget-3"


def _write_run(root, arm, seed, engine="placeholder", generations=3):
    directory = root / arm / CELL / f"seed-{seed}"
    directory.mkdir(parents=True)
    record = pl.DataFrame(
        {
            "x_1": [0.1, 0.2] * generations,
            "f_1": [0.3, 0.4] * generations,
            "f_2": [0.5, 0.6] * generations,
            "f_3": [0.7, 0.8] * generations,
            "fitness": [1.5, 1.8] * generations,
            "generation": sum(([g, g] for g in range(1, generations + 1)), []),
        }
    )
    record.write_parquet(directory / "run_record.parquet")
    (directory / "metrics.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "cell": CELL,
                "seed": seed,
                "engine": engine,
                "best_fitness_trajectory": [1.0 / g for g in range(1, generations + 1)],
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def results(tmp_path):
    _write_run(tmp_path, "cold", 1)
    _write_run(tmp_path, "warm", 1)
    return tmp_path


def test_discovery_finds_every_run(results):
    runs = discover_runs(results)
    assert [run.arm for run in runs] == ["cold", "warm"]
    assert all(run.cell.cell_id == CELL for run in runs)
    assert all(run.seed == 1 for run in runs)


def test_discovery_of_a_missing_tree_is_empty(tmp_path):
    assert discover_runs(tmp_path / "nothing-here") == []


def test_directories_that_are_not_ours_are_skipped(results):
    stray = results / "cold" / "not-a-cell-id" / "seed-1"
    stray.mkdir(parents=True)
    (stray / "metrics.json").write_text("{}", encoding="utf-8")
    assert len(discover_runs(results)) == 2


def test_a_partial_tree_still_loads(results):
    """A cell whose record is still missing is reported, not raised on."""
    directory = results / "oracle" / CELL / "seed-1"
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text(json.dumps({"arm": "oracle"}), encoding="utf-8")

    runs = discover_runs(results)
    assert len(runs) == 3
    assert [run.has_run_record() for run in runs] == [True, False, True]


def test_metrics_load_one_row_per_run(results):
    assert load_metrics(discover_runs(results)).height == 2


def test_objectives_default_to_the_last_generation(results):
    run = discover_runs(results)[0]
    assert generation_range(run) == (1, 3)
    assert objectives_at(run).shape == (2, 3)
    np.testing.assert_allclose(objectives_at(run), objectives_at(run, 3))


def test_objectives_can_be_taken_at_an_earlier_generation(results):
    run = discover_runs(results)[0]
    assert objectives_at(run, 1).shape == (2, 3)


def test_the_front_is_withheld_from_placeholder_runs(results):
    """The stand-in engine optimises a different function, so no overlay."""
    run = discover_runs(results)[0]
    assert reference_front(run, {"engine": "placeholder"}) is None


def test_the_front_is_supplied_for_real_runs(results):
    run = discover_runs(results)[0]
    front = reference_front(run, {"engine": REAL_ENGINE}, num_points=25)
    assert front is not None
    assert front.shape == (25, 3)


def test_a_missing_record_is_reported_clearly(results):
    directory = results / "oracle" / CELL / "seed-1"
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text("{}", encoding="utf-8")
    run = next(run for run in discover_runs(results) if run.arm == "oracle")
    with pytest.raises(FileNotFoundError, match="No run record"):
        objectives_at(run)


def test_the_app_builds_over_a_results_tree(results):
    dash = pytest.importorskip("dash")
    from brbwarm.dashboard.app import build_app

    app = build_app(results)
    assert isinstance(app, dash.Dash)
    assert app.layout is not None


def test_the_app_builds_over_an_empty_tree(tmp_path):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import build_app

    assert build_app(tmp_path).layout is not None


def test_figures_say_so_when_there_is_nothing_to_draw(tmp_path):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import convergence_figure, objective_space_figure

    assert objective_space_figure([], {}, None).layout.annotations
    assert convergence_figure([], {}).layout.annotations
