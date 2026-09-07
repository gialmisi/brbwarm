"""The stage commands chain into a full cell without an orchestrator."""

import json

import numpy as np
import polars as pl
import pytest
import yaml

from brbwarm.harness.artifacts import load_initial_population
from brbwarm.harness.cli import main

CONFIG = {
    "arms": ["cold", "interview"],
    "seeds": [1, 2],
    "base_seed": 0,
    "factors": {
        "n": [4],
        "k": [2],
        "lambda": [0.1],
        "epsilon": [0.01],
        "quality": [1.0],
        "regions": [1],
        "population": [21],
        "addressed": [2],
        "budget": [3],
    },
    "problems": ["needle"],
    "algorithms": ["nsga3"],
    "emo": {"engine": "placeholder", "population_size": 6},
    "engineer": {"history": 40, "surprises": 2},
}
CELL = "n-4_k-2_lam-0.1_epsilon-0.01_quality-1.0_regions-1_addressed-2_population-21_budget-3"
# The two bar truss brings its own three variables.
TRUSS_CELL = CELL.replace("n-4", "n-3")


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    return path


def _cell_args(config_path, out, arm="cold", seed=1, problem="needle"):
    cell = TRUSS_CELL if problem == "truss" else CELL
    return [
        "--config",
        str(config_path),
        "--problem",
        problem,
        "--algorithm",
        "nsga3",
        "--arm",
        arm,
        "--cell",
        cell,
        "--seed",
        str(seed),
        "--out",
        str(out),
    ]


def _run_cell(config_path, directory, arm="cold", seed=1, problem="needle"):
    """Drive one cell through all three stages and return its artifact paths."""
    population = directory / "initial_population.npz"
    record = directory / "run_record.parquet"
    provenance = directory / "run_provenance.json"
    metrics = directory / "metrics.json"
    assert (
        main(["initial-population", *_cell_args(config_path, population, arm, seed, problem)]) == 0
    )
    assert (
        main(
            [
                "run",
                *_cell_args(config_path, record, arm, seed, problem),
                "--initial-population",
                str(population),
                "--provenance",
                str(provenance),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "metrics",
                *_cell_args(config_path, metrics, arm, seed, problem),
                "--run-record",
                str(record),
                "--provenance",
                str(provenance),
            ]
        )
        == 0
    )
    return population, record, metrics


def test_a_cell_runs_end_to_end(config_path, tmp_path):
    population, record, metrics = _run_cell(config_path, tmp_path)

    array, provenance = load_initial_population(population)
    # The cell's population, not the configuration's fallback of six.
    assert array.shape == (21, 4)
    assert provenance["arm"] == "cold"
    assert provenance["cell"] == CELL

    assert pl.read_parquet(record)["generation"].max() == 3

    computed = json.loads(metrics.read_text(encoding="utf-8"))
    assert computed["generations"] == 3
    assert computed["lambda"] == 0.1
    assert computed["engine"] == "placeholder"


def test_a_cell_is_reproducible_in_isolation(config_path, tmp_path):
    first = _run_cell(config_path, tmp_path / "a")[0]
    second = _run_cell(config_path, tmp_path / "b")[0]
    np.testing.assert_array_equal(
        load_initial_population(first)[0], load_initial_population(second)[0]
    )


@pytest.mark.parametrize(("arm", "seed"), [("interview", 1), ("cold", 2)])
def test_arms_and_seeds_get_distinct_populations(config_path, tmp_path, arm, seed):
    baseline = load_initial_population(_run_cell(config_path, tmp_path / "base")[0])[0]
    other = load_initial_population(_run_cell(config_path, tmp_path / "other", arm, seed)[0])[0]
    assert not np.array_equal(baseline, other)


def test_a_population_built_for_another_arm_is_refused(config_path, tmp_path):
    population = _run_cell(config_path, tmp_path)[0]
    with pytest.raises(ValueError, match="built for arm 'cold', not 'interview'"):
        main(
            [
                "run",
                *_cell_args(config_path, tmp_path / "x.parquet", arm="interview"),
                "--initial-population",
                str(population),
                "--provenance",
                str(tmp_path / "x.json"),
            ]
        )


def test_summarise_collects_every_cell(config_path, tmp_path):
    paths = [
        _run_cell(config_path, tmp_path / f"{arm}-{seed}", arm, seed)[2]
        for arm in ("cold", "interview")
        for seed in (1, 2)
    ]
    out = tmp_path / "summary.parquet"
    assert main(["summarise", "--out", str(out), "--metrics", *[str(p) for p in paths]]) == 0

    summary = pl.read_parquet(out)
    assert summary.height == 4
    assert summary["arm"].to_list() == ["cold", "cold", "interview", "interview"]


def _real_config(path):
    """Write a configuration that runs the real problem and optimizer."""
    path.write_text(
        yaml.safe_dump({**CONFIG, "emo": {**CONFIG["emo"], "engine": "desdeo"}}), encoding="utf-8"
    )
    return path


def test_an_unknown_arm_is_rejected(config_path, tmp_path):
    _real_config(config_path)
    with pytest.raises(ValueError, match="Unknown arm 'sideways'"):
        main(["initial-population", *_cell_args(config_path, tmp_path / "x.npz", arm="sideways")])


@pytest.mark.parametrize("arm", ["directional", "interview", "bluffing"])
def test_warm_arms_walk_a_population_off_a_rule_base(config_path, tmp_path, arm):
    _real_config(config_path)
    out = tmp_path / "initial_population.npz"
    assert (
        main(["initial-population", *_cell_args(config_path, out, arm=arm, problem="truss")]) == 0
    )

    population, provenance = load_initial_population(out)
    assert population.shape == (21, 3)
    assert np.all(population >= 0.0) and np.all(population <= 1.0)
    assert provenance["source"] == f"warm:{arm}"
    assert provenance["rules"] > 0
    assert provenance["history"] == 40
    assert provenance["walk_failed"] is False


def test_a_warm_arm_needs_a_problem_with_constraints(config_path, tmp_path):
    _real_config(config_path)
    with pytest.raises(ValueError, match="needs a problem with constraints"):
        main(
            ["initial-population", *_cell_args(config_path, tmp_path / "x.npz", arm="directional")]
        )


def test_what_the_rule_base_held_reaches_the_metrics(config_path, tmp_path):
    """It is recorded at the first stage and needed at the last."""
    _real_config(config_path)
    metrics_path = _run_cell(config_path, tmp_path, arm="interview", problem="truss")[2]
    computed = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert computed["rules"] > 0
    assert computed["source"] == "warm:interview"
    assert computed["algorithm"] == "nsga3"
    assert len(computed["feasible_share_trajectory"]) == computed["generations"]


def test_a_stale_provenance_is_not_written_when_the_arm_mismatches(config_path, tmp_path):
    """The arm is checked before the run, so a mismatch leaves nothing behind."""
    _real_config(config_path)
    population = _run_cell(config_path, tmp_path)[0]
    provenance = tmp_path / "stale.json"
    with pytest.raises(ValueError, match="built for arm 'cold', not 'interview'"):
        main(
            [
                "run",
                *_cell_args(config_path, tmp_path / "x.parquet", arm="interview"),
                "--initial-population",
                str(population),
                "--provenance",
                str(provenance),
            ]
        )
    assert not provenance.exists()


def test_the_real_engine_runs_a_cold_cell_end_to_end(config_path, tmp_path):
    _real_config(config_path)
    population, record, metrics = _run_cell(config_path, tmp_path)

    array, provenance = load_initial_population(population)
    assert provenance["source"] == "cold:latin-hypercube"
    assert array.shape[1] == 4

    computed = json.loads(metrics.read_text(encoding="utf-8"))
    assert computed["algorithm"] == "nsga3"
    assert computed["template"] == "Template1"
    assert computed["generations"] == 3
    assert len(computed["igd_trajectory"]) == 3
    assert computed["igd_final"] > 0
    assert pl.read_parquet(record)["generation"].min() == 1


def test_no_subcommand_prints_help():
    assert main([]) == 1


def test_the_artifacts_record_which_problem_and_optimizer_produced_them(config_path, tmp_path):
    """A stored result must say what made it, not only which grid cell it sat in."""
    _real_config(config_path)
    metrics_path = _run_cell(config_path, tmp_path)[2]
    computed = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert computed["problem"] == "needle"
    assert computed["algorithm"] == "nsga3"


def test_an_unknown_problem_is_refused_before_anything_is_written(config_path, tmp_path):
    _real_config(config_path)
    out = tmp_path / "x.npz"
    args = _cell_args(config_path, out)
    args[args.index("needle")] = "no-such-problem"
    with pytest.raises(ValueError, match="Unknown problem 'no-such-problem'"):
        main(["initial-population", *args])
    assert not out.exists()


def test_metrics_carry_the_library_provenance(config_path, tmp_path):
    _real_config(config_path)
    computed = json.loads(_run_cell(config_path, tmp_path)[2].read_text(encoding="utf-8"))
    assert computed["desdeo_version"]
    assert computed["desdeo_brb_version"]
    assert computed["brbwarm_version"]
    # Present as keys even when an install records no commit.
    assert "desdeo_commit" in computed


def test_the_optimizer_runs_at_the_cell_population_not_the_fallback(tmp_path):
    """The size the search runs at must be the cell's, not the configuration's.

    These disagree on purpose here: the cell asks for 21 and the fallback says
    6. Passing the fallback to the optimizer ran every cell at one size whatever
    its path said, which the initial population could not reveal, since that was
    built at the right size and grown on the first generation. A whole sweep's
    population axis was fictitious before this was noticed.
    """
    config = dict(CONFIG)
    config["emo"] = {"engine": "desdeo", "population_size": 6}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    population = tmp_path / "initial_population.npz"
    record = tmp_path / "run_record.parquet"
    provenance = tmp_path / "run_provenance.json"
    assert main(["initial-population", *_cell_args(path, population)]) == 0
    assert (
        main(
            [
                "run",
                *_cell_args(path, record),
                "--initial-population",
                str(population),
                "--provenance",
                str(provenance),
            ]
        )
        == 0
    )

    frame = pl.read_parquet(record)
    last = frame.filter(pl.col("generation") == frame["generation"].max())
    assert len(last) == 21
    assert json.loads(provenance.read_text())["population_size"] == 21


def test_a_hedge_share_replaces_walked_members_with_the_cold_draw():
    from brbwarm.prior.arms import initial_population
    from brbwarm.problem.registry import family_for

    class _Cell:
        n, k, lam, epsilon = 3, 3, 0.0, 0.0

    family = family_for("truss", _Cell())
    cold, _ = initial_population("cold", family, 20, 7)
    # Random weightings, so the walked part does not change with its own size.
    plain, _ = initial_population("interview", family, 20, 7, history=40, weights="random")
    hedged, built = initial_population(
        "interview", family, 20, 7, history=40, hedge=0.25, weights="random"
    )
    assert hedged.shape == plain.shape == (20, 3)
    assert built["hedge"] == 0.25
    np.testing.assert_array_equal(hedged[:15], plain[:15])
    # The hedged members are the cold arm's own draw at that size, not the walk's.
    assert not np.array_equal(hedged[15:], plain[15:])
    with pytest.raises(ValueError, match="hedge must be"):
        initial_population("interview", family, 20, 7, history=40, hedge=1.0)
