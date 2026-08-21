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
    objective_bounds,
    objectives_at,
    reference_front,
)

CELL = "n-4_k-2_lam-0.1_epsilon-0.01_quality-1.0_addressed-2_budget-3"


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


def test_bounds_span_every_generation_not_just_one(results):
    runs = discover_runs(results)
    bounds = objective_bounds(runs)
    assert len(bounds) == 3
    for low, high in bounds:
        assert low < high


def test_bounds_always_contain_the_front(results):
    """The front must never be clipped out of view by the quantile."""
    runs = discover_runs(results)
    front = np.array([[0.0, 0.0, 0.0], [9.0, 9.0, 9.0]])
    bounds = objective_bounds(runs, front)
    for (low, high), column in zip(bounds, front.T, strict=True):
        assert low <= column.min()
        assert high >= column.max()


def test_a_few_extreme_points_do_not_set_the_scale(tmp_path):
    """An initial population far from the front would otherwise squash the view."""
    directory = _write_run(tmp_path, "cold", 1, generations=20)
    record = pl.read_parquet(directory / "run_record.parquet")
    outlier = record.head(1).with_columns(f_1=pl.Series([500.0]))
    pl.concat([record, outlier]).write_parquet(directory / "run_record.parquet")

    runs = discover_runs(tmp_path)
    clipped = objective_bounds(runs, quantile=0.9)
    unclipped = objective_bounds(runs, quantile=1.0)
    assert clipped[0][1] < 10
    assert unclipped[0][1] > 500


def test_bounds_of_a_tree_without_records_are_empty(tmp_path):
    assert objective_bounds([]) == []


@pytest.mark.parametrize("quantile", [0.4, 1.5])
def test_an_out_of_range_quantile_is_rejected(results, quantile):
    with pytest.raises(ValueError, match=r"quantile must be in \[0.5, 1\]"):
        objective_bounds(discover_runs(results), quantile=quantile)


def test_axes_do_not_move_between_generations(results):
    """The whole point of pinning them: motion should be the population, not the axes."""
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import projection_figure

    runs = discover_runs(results)
    ranges = {
        tuple(projection_figure(runs, {}, generation).layout.xaxis.range)
        for generation in (1, 2, 3)
    }
    assert len(ranges) == 1


def test_the_three_dimensional_scene_is_pinned_too(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import scatter3d_figure

    scene = scatter3d_figure(runs := discover_runs(results), {}, 1).layout.scene
    assert runs
    assert all(scene[axis].range is not None for axis in ("xaxis", "yaxis", "zaxis"))


def test_projections_are_the_default_view(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import objective_space_figure

    runs = discover_runs(results)
    figure = objective_space_figure(runs, {}, None)
    assert all(trace.type == "scatter" for trace in figure.data)


def test_the_three_dimensional_view_is_still_available(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import SCATTER_3D, objective_space_figure

    runs = discover_runs(results)
    figure = objective_space_figure(runs, {}, None, SCATTER_3D)
    assert all(trace.type == "scatter3d" for trace in figure.data)


def test_projections_cover_all_three_objective_planes(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import projection_figure
    from brbwarm.viz import OBJECTIVE_PLANES

    runs = discover_runs(results)
    figure = projection_figure(runs, {}, None)
    assert len(OBJECTIVE_PLANES) == 3
    titles = [annotation.text for annotation in figure.layout.annotations]
    assert titles == ["f_1 vs f_2", "f_1 vs f_3", "f_2 vs f_3"]


def test_each_run_gets_one_legend_entry_not_one_per_panel(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import projection_figure

    runs = discover_runs(results)
    figure = projection_figure(runs, {}, None)
    shown = [trace.name for trace in figure.data if trace.showlegend]
    assert sorted(shown) == sorted({run.label for run in runs})


def test_the_title_names_the_generation_being_drawn(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import projection_figure

    runs = discover_runs(results)
    assert "generation 2" in projection_figure(runs, {}, 2).layout.title.text
    assert "last generation" in projection_figure(runs, {}, None).layout.title.text


def test_playback_and_view_controls_are_wired(results):
    """One writer for the generation, and the ticker is among its inputs."""
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import build_app

    app = build_app(results)
    inputs = {
        key: [f"{i['id']}.{i['property']}" for i in callback["inputs"]]
        for key, callback in app.callback_map.items()
    }
    generation = next(v for k, v in inputs.items() if "generation.value" in k)
    assert "ticker.n_intervals" in generation
    assert "cell.value" in generation

    figure = next(v for k, v in inputs.items() if k == "objective-space.figure")
    assert "view.value" in figure

    assert any("ticker.disabled" in k for k in inputs)


def test_the_play_button_toggles_and_relabels():
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import playback_state

    assert playback_state(0, True) == (True, "Play")
    assert playback_state(None, True) == (True, "Play")
    assert playback_state(1, True) == (False, "Pause")
    assert playback_state(2, False) == (True, "Play")


def test_playback_advances_and_loops_at_the_end():
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import next_generation

    assert next_generation(1, 1, 5) == 2
    assert next_generation(4, 1, 5) == 5
    assert next_generation(5, 1, 5) == 1
    assert next_generation(1, 1, 1) == 1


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


def test_the_convergence_panel_prefers_igd_over_the_stand_in_metric(results):
    """A real run records IGD; only the stand-in engine records raw fitness."""
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import convergence_figure

    runs = discover_runs(results)
    real = {runs[0].label: {"igd_trajectory": [0.5, 0.2, 0.1]}}
    figure = convergence_figure(runs[:1], real)
    assert len(figure.data) == 1
    assert figure.layout.yaxis.title.text == "igd trajectory"
    assert figure.layout.yaxis.type == "log"


def test_the_convergence_panel_falls_back_to_the_stand_in_metric(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import convergence_figure

    runs = discover_runs(results)
    placeholder = {runs[0].label: {"best_fitness_trajectory": [1.0, 0.5]}}
    figure = convergence_figure(runs[:1], placeholder)
    assert figure.layout.yaxis.title.text == "best fitness trajectory"
    assert figure.layout.yaxis.type == "linear"


def test_figures_say_so_when_there_is_nothing_to_draw(tmp_path):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import convergence_figure, objective_space_figure

    assert objective_space_figure([], {}, None).layout.annotations
    assert convergence_figure([], {}).layout.annotations
