"""The numpy <-> DESDEO population boundary is lossless."""

import numpy as np
import polars as pl
import pytest

from brbwarm.glue.population import frame_to_population, population_to_frame, variable_symbols


def test_round_trip_preserves_values():
    population = np.random.default_rng(0).random((7, 4))
    frame = population_to_frame(population)
    np.testing.assert_allclose(frame_to_population(frame), population)


def test_columns_follow_the_desdeo_convention():
    assert variable_symbols(3) == ["x_1", "x_2", "x_3"]
    assert population_to_frame(np.zeros((2, 3))).columns == ["x_1", "x_2", "x_3"]


def test_extra_columns_are_ignored_on_the_way_back():
    frame = population_to_frame(np.zeros((2, 2))).with_columns(
        f_1=pl.Series([1.0, 2.0]), generation=pl.Series([1, 1])
    )
    assert frame_to_population(frame, ["x_1", "x_2"]).shape == (2, 2)


@pytest.mark.parametrize(
    ("population", "match"),
    [
        (np.zeros(3), "2-dimensional"),
        (np.zeros((0, 3)), "at least one"),
    ],
)
def test_malformed_populations_are_rejected(population, match):
    with pytest.raises(ValueError, match=match):
        population_to_frame(population)


def test_symbol_count_must_match_width():
    with pytest.raises(ValueError, match="2 symbols for 3"):
        population_to_frame(np.zeros((2, 3)), ["x_1", "x_2"])


def test_missing_columns_are_reported():
    with pytest.raises(ValueError, match="missing variable columns"):
        frame_to_population(population_to_frame(np.zeros((2, 2))), ["x_1", "x_9"])
