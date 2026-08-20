"""Reading and writing the persisted artifacts of a cell.

The workflow's DAG is file-based: ``config -> initial_population.npz ->
run_record.parquet -> metrics.json``. Every stage persists so a cell
is re-runnable in isolation easing reproduction.
Each file carries the origin information of the cell that produced it.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

# Key under which origin metadata is stored inside an ``.npz`` archive.
_METADATA_KEY = "metadata_json"
# Key under which the population array is stored inside an ``.npz`` archive.
_POPULATION_KEY = "population"


def _ensure_parent(path: str | Path) -> Path:
    """Return *path* as a :class:`Path`, creating its parent directory."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def save_initial_population(
    path: str | Path, population: np.ndarray, metadata: dict[str, Any] | None = None
) -> Path:
    """Write an initial population and its origin info to an ``.npz`` archive.

    Args:
        path: Destination file.
        population: Array of shape ``(population_size, n)`` with entries in ``[0, 1]``.
        metadata: Provenance: arm, cell id, seed, and how the population was built.

    Returns:
        The path written.

    Raises:
        ValueError: If *population* is not a two-dimensional, non-empty array.
    """
    array = np.asarray(population, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(f"population must be a non-empty 2D array, got shape {array.shape}.")
    destination = _ensure_parent(path)
    contents: dict[str, Any] = {
        _POPULATION_KEY: array,
        _METADATA_KEY: json.dumps(metadata or {}, sort_keys=True),
    }
    np.savez_compressed(destination, **contents)
    return destination


def load_initial_population(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an initial population and its origin information.

    Args:
        path: The ``.npz`` archive to read.

    Returns:
        A pair of the population array and its metadata.
    """
    with np.load(path, allow_pickle=False) as archive:
        population = np.asarray(archive[_POPULATION_KEY], dtype=float)
        metadata = json.loads(str(archive[_METADATA_KEY]))
    return population, metadata


def save_run_record(path: str | Path, record: pl.DataFrame) -> Path:
    """Write a per-generation run record to Parquet format.

    Args:
        path: Destination file.
        record: Decision vectors, objective vectors, and fitness, with a
            ``generation`` column.

    Returns:
        The path written.

    Raises:
        ValueError: If a record has no ``generation`` column.
    """
    if "generation" not in record.columns:
        raise ValueError("A run record must have a 'generation' column.")
    destination = _ensure_parent(path)
    record.write_parquet(destination)
    return destination


def load_run_record(path: str | Path) -> pl.DataFrame:
    """Read a per-generation run record.

    Args:
        path: The Parquet file to read.

    Returns:
        The run record.
    """
    return pl.read_parquet(path)


def save_metrics(path: str | Path, metrics: dict[str, Any]) -> Path:
    """Write a metrics dictionary as indented JSON.

    Args:
        path: Destination file.
        metrics: The metrics and their origin.

    Returns:
        The path written.
    """
    destination = _ensure_parent(path)
    destination.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def load_metrics(path: str | Path) -> dict[str, Any]:
    """Read a metrics dictionary.

    Args:
        path: The JSON file to read.

    Returns:
        The metrics.
    """
    loaded: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return loaded
