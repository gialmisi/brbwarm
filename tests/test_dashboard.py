"""The dashboard finds runs, groups them into conditions, and refuses bad overlays."""

import json

import numpy as np
import polars as pl
import pytest

from brbwarm.dashboard.data import (
    REAL_ENGINE,
    describe_condition,
    discover_runs,
    field_values,
    generation_range,
    group_by_condition,
    load_metrics,
    objective_bounds,
    objectives_at,
    reference_front,
    varying_fields,
)

CELL = "n-4_k-2_lam-0.1_epsilon-0.01_quality-1.0_regions-1_addressed-2_population-21_budget-3"


def _write_run(
    root, arm, seed, engine="placeholder", generations=3, problem="needle", algorithm="nsga3"
):
    directory = root / problem / algorithm / arm / CELL / f"seed-{seed}"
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
                "problem": problem,
                "algorithm": algorithm,
                "arm": arm,
                "cell": CELL,
                "seed": seed,
                "engine": engine,
                "igd_trajectory": [1.0 / g for g in range(1, generations + 1)],
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def results(tmp_path):
    for arm in ("cold", "informed"):
        for seed in (1, 2):
            _write_run(tmp_path, arm, seed)
    return tmp_path


def test_discovery_reads_the_problem_and_optimizer_from_the_path(results):
    runs = discover_runs(results)
    assert len(runs) == 4
    assert {run.problem for run in runs} == {"needle"}
    assert {run.algorithm for run in runs} == {"nsga3"}
    assert {run.arm for run in runs} == {"cold", "informed"}


def test_discovery_of_a_missing_tree_is_empty(tmp_path):
    assert discover_runs(tmp_path / "nothing-here") == []


def test_directories_that_are_not_ours_are_skipped(results):
    stray = results / "needle" / "nsga3" / "cold" / "not-a-cell-id" / "seed-1"
    stray.mkdir(parents=True)
    (stray / "metrics.json").write_text("{}", encoding="utf-8")
    assert len(discover_runs(results)) == 4


def test_a_partial_tree_still_loads(results):
    """A cell whose record is still missing is reported, not raised on."""
    directory = results / "needle" / "nsga3" / "clueless" / CELL / "seed-1"
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text(json.dumps({"arm": "clueless"}), encoding="utf-8")

    runs = discover_runs(results)
    assert len(runs) == 5
    assert sum(not run.has_run_record() for run in runs) == 1


def test_metrics_load_one_row_per_run(results):
    assert load_metrics(discover_runs(results)).height == 4


def test_only_the_fields_that_vary_are_reported(results):
    runs = discover_runs(results)
    assert varying_fields(runs) == ("arm",)


def test_a_second_optimizer_becomes_a_field_that_varies(results):
    _write_run(results, "cold", 1, algorithm="rvea")
    runs = discover_runs(results)
    assert set(varying_fields(runs)) == {"arm", "algorithm"}
    assert field_values(runs, "algorithm") == ["nsga3", "rvea"]


def test_runs_differing_only_by_seed_share_a_condition(results):
    runs = discover_runs(results)
    grouped = group_by_condition(runs, ("arm",))
    assert set(grouped) == {("cold",), ("informed",)}
    assert all(len(members) == 2 for members in grouped.values())


def test_a_field_reads_from_the_run_or_from_its_cell(results):
    run = discover_runs(results)[0]
    assert run.field("arm") == "cold"
    assert run.field("addressed") == 2
    with pytest.raises(ValueError, match="Unknown field"):
        run.field("nonsense")


def test_a_condition_label_names_only_what_distinguishes_it():
    assert describe_condition(("arm",), ("informed",)) == "informed"
    assert describe_condition(("arm", "addressed"), ("informed", 3)) == (
        "informed, variables commented on=3"
    )
    assert describe_condition((), ()) == "all runs"


def test_only_runs_matching_every_selection_are_kept(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import matching

    runs = discover_runs(results)
    selected = matching(runs, {"arm": ["informed"], "problem": ["needle"]})
    assert {run.arm for run in selected} == {"informed"}
    assert matching(runs, {"arm": []}) == []


def test_a_field_pinned_to_one_value_is_not_compared_across():
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import distinguishing_fields

    assert distinguishing_fields({"arm": ["cold", "informed"], "n": [10]}) == ("arm",)
    assert distinguishing_fields({"arm": ["cold"], "n": [10]}) == ()


def test_seeds_are_summarised_into_one_line_per_condition(results):
    """Five lines per condition would bury the comparison."""
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import trajectory_series

    runs = discover_runs(results)
    metrics = load_metrics(runs)
    by_directory = {run.directory: row for run, row in zip(runs, metrics.to_dicts(), strict=True)}
    series, colours, label = trajectory_series(runs, by_directory, ("arm",), "igd_trajectory")

    assert len(series) == 2
    assert len(colours) == 2
    assert label == "IGD to the analytic front"
    assert {name for name, _ in series} == {"cold", "informed"}


def test_a_condition_pools_the_points_of_its_seeds(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import objective_series

    runs = discover_runs(results)
    series = objective_series(runs, ("arm",), 1)
    assert len(series) == 2
    # Two seeds, two individuals apiece, at one generation.
    assert all(item.points.shape == (4, 3) for item in series)


def test_the_front_is_withheld_from_placeholder_runs(results):
    run = discover_runs(results)[0]
    assert reference_front(run, {"engine": "placeholder"}) is None


def test_the_front_is_supplied_for_real_runs(results):
    run = discover_runs(results)[0]
    front = reference_front(run, {"engine": REAL_ENGINE}, num_points=25)
    assert front is not None
    assert front.shape == (25, 3)


def test_bounds_span_every_generation(results):
    runs = discover_runs(results)
    bounds = objective_bounds(runs)
    assert len(bounds) == 3
    assert all(low < high for low, high in bounds)


def test_bounds_always_contain_the_front(results):
    runs = discover_runs(results)
    front = np.array([[0.0, 0.0, 0.0], [9.0, 9.0, 9.0]])
    for (low, high), column in zip(objective_bounds(runs, front), front.T, strict=True):
        assert low <= column.min()
        assert high >= column.max()


def test_a_few_extreme_points_do_not_set_the_scale(tmp_path):
    directory = _write_run(tmp_path, "cold", 1, generations=20)
    record = pl.read_parquet(directory / "run_record.parquet")
    outlier = record.head(1).with_columns(f_1=pl.Series([500.0]))
    pl.concat([record, outlier]).write_parquet(directory / "run_record.parquet")

    runs = discover_runs(tmp_path)
    assert objective_bounds(runs, quantile=0.9)[0][1] < 10
    assert objective_bounds(runs, quantile=1.0)[0][1] > 500


def test_bounds_of_a_tree_without_records_are_empty():
    assert objective_bounds([]) == []


@pytest.mark.parametrize("quantile", [0.4, 1.5])
def test_an_out_of_range_quantile_is_rejected(results, quantile):
    with pytest.raises(ValueError, match=r"quantile must be in \[0.5, 1\]"):
        objective_bounds(discover_runs(results), quantile=quantile)


def test_objectives_default_to_the_last_generation(results):
    run = discover_runs(results)[0]
    assert generation_range(run) == (1, 3)
    np.testing.assert_allclose(objectives_at(run), objectives_at(run, 3))


def test_a_missing_record_is_reported_clearly(results):
    directory = results / "needle" / "nsga3" / "clueless" / CELL / "seed-1"
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text("{}", encoding="utf-8")
    run = next(run for run in discover_runs(results) if run.arm == "clueless")
    with pytest.raises(FileNotFoundError, match="No run record"):
        objectives_at(run)


def test_the_play_button_toggles_and_relabels():
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import playback_state

    assert playback_state(0, True) == (True, "Play")
    assert playback_state(1, True) == (False, "Pause")
    assert playback_state(2, False) == (True, "Play")


def test_playback_advances_and_loops_at_the_end():
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import next_generation

    assert next_generation(1, 1, 5) == 2
    assert next_generation(5, 1, 5) == 1


def test_the_app_builds_with_one_control_per_varying_field(results):
    dash = pytest.importorskip("dash")
    from brbwarm.dashboard.app import build_app

    app = build_app(results)
    assert isinstance(app, dash.Dash)
    rendered = str(app.layout)
    # The problem is fixed; the arm varies and so gets a control.
    assert "filter-problem" in rendered
    assert "filter-arm" in rendered
    # Nothing else varies here, so nothing else is offered.
    assert "filter-addressed" not in rendered


def test_the_app_offers_a_control_for_each_thing_that_varies(results):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import build_app

    _write_run(results, "cold", 1, algorithm="rvea")
    rendered = str(build_app(results).layout)
    assert "filter-algorithm" in rendered


def test_the_app_builds_over_an_empty_tree(tmp_path):
    pytest.importorskip("dash")
    from brbwarm.dashboard.app import build_app

    assert build_app(tmp_path).layout is not None
