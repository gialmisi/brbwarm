"""The stage commands chain into a full cell without an orchestrator."""

import json

import numpy as np
import polars as pl
import pytest
import yaml

from brbwarm.harness.artifacts import load_initial_population
from brbwarm.harness.cli import main

CONFIG = {
    "arms": ["cold", "informed"],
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
}
CELL = "n-4_k-2_lam-0.1_epsilon-0.01_quality-1.0_regions-1_addressed-2_population-21_budget-3"


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    return path


def _cell_args(config_path, out, arm="cold", seed=1):
    return [
        "--config",
        str(config_path),
        "--problem",
        "needle",
        "--algorithm",
        "nsga3",
        "--arm",
        arm,
        "--cell",
        CELL,
        "--seed",
        str(seed),
        "--out",
        str(out),
    ]


def _run_cell(config_path, directory, arm="cold", seed=1):
    """Drive one cell through all three stages and return its artifact paths."""
    population = directory / "initial_population.npz"
    record = directory / "run_record.parquet"
    provenance = directory / "run_provenance.json"
    metrics = directory / "metrics.json"
    assert main(["initial-population", *_cell_args(config_path, population, arm, seed)]) == 0
    assert (
        main(
            [
                "run",
                *_cell_args(config_path, record, arm, seed),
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
                *_cell_args(config_path, metrics, arm, seed),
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


@pytest.mark.parametrize(("arm", "seed"), [("informed", 1), ("cold", 2)])
def test_arms_and_seeds_get_distinct_populations(config_path, tmp_path, arm, seed):
    baseline = load_initial_population(_run_cell(config_path, tmp_path / "base")[0])[0]
    other = load_initial_population(_run_cell(config_path, tmp_path / "other", arm, seed)[0])[0]
    assert not np.array_equal(baseline, other)


def test_a_population_built_for_another_arm_is_refused(config_path, tmp_path):
    population = _run_cell(config_path, tmp_path)[0]
    with pytest.raises(ValueError, match="built for arm 'cold', not 'informed'"):
        main(
            [
                "run",
                *_cell_args(config_path, tmp_path / "x.parquet", arm="informed"),
                "--initial-population",
                str(population),
                "--provenance",
                str(tmp_path / "x.json"),
            ]
        )


def test_summarise_collects_every_cell(config_path, tmp_path):
    paths = [
        _run_cell(config_path, tmp_path / f"{arm}-{seed}", arm, seed)[2]
        for arm in ("cold", "informed")
        for seed in (1, 2)
    ]
    out = tmp_path / "summary.parquet"
    assert main(["summarise", "--out", str(out), "--metrics", *[str(p) for p in paths]]) == 0

    summary = pl.read_parquet(out)
    assert summary.height == 4
    assert summary["arm"].to_list() == ["cold", "cold", "informed", "informed"]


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


@pytest.mark.parametrize("arm", ["informed", "clueless"])
def test_prior_arms_build_a_population_from_a_rule_set(config_path, tmp_path, arm):
    _real_config(config_path)
    out = tmp_path / "initial_population.npz"
    assert main(["initial-population", *_cell_args(config_path, out, arm=arm)]) == 0

    population, provenance = load_initial_population(out)
    assert population.shape[1] == 4
    assert provenance["source"].startswith(f"prior:simulated:{arm}")
    # What the prior demonstrably knows travels with the population it produced.
    assert 0.0 <= provenance["precision"] <= 1.0
    assert 0.0 <= provenance["measured_coverage"] <= 1.0


def test_prior_quality_reaches_the_metrics(config_path, tmp_path):
    """It is measured at the first stage and needed at the last."""
    _real_config(config_path)
    metrics_path = _run_cell(config_path, tmp_path, arm="informed")[2]
    computed = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "precision" in computed
    assert "measured_coverage" in computed
    assert computed["algorithm"] == "nsga3"


def test_a_stale_provenance_is_not_written_when_the_arm_mismatches(config_path, tmp_path):
    """The arm is checked before the run, so a mismatch leaves nothing behind."""
    _real_config(config_path)
    population = _run_cell(config_path, tmp_path)[0]
    provenance = tmp_path / "stale.json"
    with pytest.raises(ValueError, match="built for arm 'cold', not 'informed'"):
        main(
            [
                "run",
                *_cell_args(config_path, tmp_path / "x.parquet", arm="informed"),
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
