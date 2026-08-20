"""Persisted artifacts round-trip and carry their provenance."""

import numpy as np
import polars as pl
import pytest

from brbwarm.harness.artifacts import (
    load_initial_population,
    load_metrics,
    load_run_record,
    save_initial_population,
    save_metrics,
    save_run_record,
)


def test_initial_population_round_trips_with_metadata(tmp_path):
    population = np.random.default_rng(0).random((10, 4))
    metadata = {"arm": "cold", "cell": "n-4", "seed": 1}
    path = save_initial_population(
        tmp_path / "nested" / "initial_population.npz", population, metadata
    )
    loaded, loaded_metadata = load_initial_population(path)
    np.testing.assert_allclose(loaded, population)
    assert loaded_metadata == metadata


def test_run_record_round_trips(tmp_path):
    record = pl.DataFrame({"x_1": [0.1, 0.2], "f_1": [1.0, 2.0], "generation": [1, 2]})
    path = save_run_record(tmp_path / "run_record.parquet", record)
    assert load_run_record(path).equals(record)


def test_run_record_without_generations_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="generation"):
        save_run_record(tmp_path / "bad.parquet", pl.DataFrame({"x_1": [0.1]}))


def test_metrics_round_trip(tmp_path):
    metrics = {"igd_final": 0.25, "arm": "cold"}
    path = save_metrics(tmp_path / "metrics.json", metrics)
    assert load_metrics(path) == metrics


def test_empty_population_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        save_initial_population(tmp_path / "x.npz", np.zeros((0, 3)))
