"""Discovering and loading the artifacts a results tree holds.

Kept free of any plotting or Dash import so it can be exercised in tests and
reused from a notebook. Everything here reads the same wildcard-keyed paths the
workflow writes, and a results tree is allowed to be partial: cells still
running, or never run, are simply absent rather than an error.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from brbwarm.config import FactorCell
from brbwarm.problem.family import ProblemFamily

# Objective columns every run record carries.
OBJECTIVE_COLUMNS = ("f_1", "f_2", "f_3")
# Engine whose run records are comparable with the analytic front.
REAL_ENGINE = "desdeo"


# Fields that identify a condition, in the order they read best. Every one of
# them is somewhere in the artifact path.
CONDITION_FIELDS = (
    "problem",
    "algorithm",
    "arm",
    "n",
    "k",
    "lam",
    "epsilon",
    "quality",
    "addressed",
    "budget",
)

# How each field is labelled in the interface.
FIELD_LABELS = {
    "problem": "problem",
    "algorithm": "optimizer",
    "arm": "arm",
    "n": "n",
    "k": "k",
    "lam": "lambda",
    "epsilon": "epsilon",
    "quality": "quality",
    "addressed": "variables commented on",
    "budget": "budget",
}


@dataclass(frozen=True)
class Run:
    """One completed run on disk.

    Attributes:
        problem: The problem solved.
        algorithm: The optimizer that solved it.
        arm: The experimental arm.
        cell: The factor cell.
        seed: The repetition seed.
        directory: Where the run's artifacts live.
    """

    problem: str
    algorithm: str
    arm: str
    cell: FactorCell
    seed: int
    directory: Path

    def field(self, name: str) -> object:
        """Return the value of one condition field.

        Args:
            name: A member of :data:`CONDITION_FIELDS`.

        Returns:
            The value, taken from the run or from its factor cell.

        Raises:
            ValueError: If *name* is not a condition field.
        """
        if name not in CONDITION_FIELDS:
            raise ValueError(f"Unknown field {name!r}; expected one of {CONDITION_FIELDS}.")
        if hasattr(self, name):
            return getattr(self, name)
        return getattr(self.cell, name)

    def condition(self, fields: Sequence[str] = CONDITION_FIELDS) -> tuple:
        """Return this run's values for *fields*, which identify its condition.

        Everything but the seed: runs sharing a condition are repetitions of one
        another and belong on one line.
        """
        return tuple(self.field(name) for name in fields)

    @property
    def label(self) -> str:
        """Return a short label naming the arm and seed."""
        return f"{self.arm} / seed {self.seed}"

    @property
    def run_record_path(self) -> Path:
        """Return the path of this run's record."""
        return self.directory / "run_record.parquet"

    @property
    def metrics_path(self) -> Path:
        """Return the path of this run's metrics."""
        return self.directory / "metrics.json"

    def has_run_record(self) -> bool:
        """Return whether this run's record has been written."""
        return self.run_record_path.is_file()


def discover_runs(results_dir: str | Path) -> list[Run]:
    """Find every run present under a results tree.

    Args:
        results_dir: Root the workflow wrote into.

    Returns:
        The runs found, in a deterministic order. Empty if the tree does not
        exist yet.
    """
    root = Path(results_dir)
    if not root.is_dir():
        return []

    runs: list[Run] = []
    for metrics_path in sorted(root.glob("*/*/*/*/seed-*/metrics.json")):
        directory = metrics_path.parent
        cell_directory = directory.parent
        try:
            cell = FactorCell.from_cell_id(cell_directory.name)
            seed = int(directory.name.removeprefix("seed-"))
        except ValueError:
            # A directory that does not follow the convention is not ours.
            continue
        runs.append(
            Run(
                problem=cell_directory.parent.parent.parent.name,
                algorithm=cell_directory.parent.parent.name,
                arm=cell_directory.parent.name,
                cell=cell,
                seed=seed,
                directory=directory,
            )
        )
    return sorted(runs, key=lambda run: (*run.condition(), run.seed))


def field_values(runs: Sequence[Run], name: str) -> list:
    """Return the distinct values of one field across *runs*, sorted."""
    return sorted({run.field(name) for run in runs}, key=str)


def varying_fields(runs: Sequence[Run]) -> tuple[str, ...]:
    """Return the condition fields that take more than one value across *runs*.

    What varies is what there is to compare; the rest is context and is better
    stated once than offered as a control with a single option.
    """
    return tuple(name for name in CONDITION_FIELDS if len(field_values(runs, name)) > 1)


def describe_condition(fields: Sequence[str], values: Sequence[object]) -> str:
    """Return a readable label for one condition.

    Args:
        fields: The field names the condition is over.
        values: Their values, in the same order.

    Returns:
        A compact label naming only what distinguishes this condition.
    """
    parts = []
    for name, value in zip(fields, values, strict=True):
        parts.append(
            str(value)
            if name in ("problem", "algorithm", "arm")
            else f"{FIELD_LABELS[name]}={value}"
        )
    return ", ".join(parts) if parts else "all runs"


def group_by_condition(runs: Sequence[Run], fields: Sequence[str]) -> dict[tuple, list[Run]]:
    """Group runs by their values for *fields*, keeping seeds together.

    Args:
        runs: The runs to group.
        fields: The fields that distinguish one condition from another.

    Returns:
        Mapping from condition values to the runs sharing them, in a stable order.
    """
    grouped: dict[tuple, list[Run]] = {}
    for run in runs:
        grouped.setdefault(run.condition(fields), []).append(run)
    return grouped


def load_metrics(runs: list[Run]) -> pl.DataFrame:
    """Load every run's metrics into one table.

    Args:
        runs: The runs to load.

    Returns:
        One row per run, or an empty frame if *runs* is empty.
    """
    rows = [json.loads(run.metrics_path.read_text(encoding="utf-8")) for run in runs]
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, infer_schema_length=None)


def _as_int(value: object) -> int:
    """Narrow a polars aggregate, whose static type is a wide union, to an int."""
    assert isinstance(value, int)  # noqa: S101 - a schema guarantee, not a check
    return value


@lru_cache(maxsize=64)
def _read_objectives(path: Path) -> pl.DataFrame:
    """Read and cache one run record's objective columns.

    Playing a cell asks for the same records once per frame, so reading them
    from disk every time makes playback stutter on exactly the long runs it is
    most useful for. The frames are only ever filtered and selected from, never
    mutated, so sharing one is safe.
    """
    return pl.read_parquet(path).select(*OBJECTIVE_COLUMNS, "generation")


def load_objectives(run: Run) -> pl.DataFrame:
    """Load a run's objective vectors, generation by generation.

    Args:
        run: The run to load.

    Returns:
        The objective columns plus ``generation``.

    Raises:
        FileNotFoundError: If the run has no record on disk.
    """
    if not run.has_run_record():
        raise FileNotFoundError(f"No run record at {run.run_record_path}.")
    return _read_objectives(run.run_record_path)


def generation_range(run: Run) -> tuple[int, int]:
    """Return the first and last generation a run recorded.

    Args:
        run: The run to inspect.

    Returns:
        The inclusive bounds.
    """
    generations = load_objectives(run)["generation"]
    return _as_int(generations.min()), _as_int(generations.max())


def objectives_at(run: Run, generation: int | None = None) -> np.ndarray:
    """Return a run's objective vectors at one generation.

    Args:
        run: The run to read.
        generation: Which generation to take. Defaults to the last recorded.

    Returns:
        Array of shape ``(n_individuals, 3)``.
    """
    frame = load_objectives(run)
    wanted = _as_int(frame["generation"].max()) if generation is None else generation
    return frame.filter(pl.col("generation") == wanted).select(*OBJECTIVE_COLUMNS).to_numpy()


def objective_bounds(
    runs: list[Run],
    front: np.ndarray | None = None,
    quantile: float = 0.995,
    margin: float = 0.04,
) -> list[tuple[float, float]]:
    """Return per-objective limits spanning every generation of every run.

    Axes left to scale themselves redraw against different limits on every
    frame, so a population that is converging appears to sit still while the
    axes shrink around it. Fixing the limits across the whole run makes the
    motion the thing that moves.

    The limits are quantile-clipped rather than taken from the extremes. A
    scattered initial population can sit several times further out than
    anything that follows, and letting those few points set the scale would
    squeeze the whole of the interesting behaviour into a corner. The front's
    own extent is always included, so it is never clipped.

    Args:
        runs: The runs to be drawn together.
        front: The front drawn alongside them, always inside the limits.
        quantile: Upper quantile of the observed values to keep in view; the
            matching lower quantile bounds the other end. ``1.0`` keeps
            everything.
        margin: Fraction of each span to add as padding.

    Returns:
        One ``(low, high)`` pair per objective. Empty if no run has a record.

    Raises:
        ValueError: If *quantile* is not in ``[0.5, 1]``.
    """
    if not 0.5 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0.5, 1], got {quantile}.")

    blocks = [
        load_objectives(run).select(*OBJECTIVE_COLUMNS).to_numpy()
        for run in runs
        if run.has_run_record()
    ]
    if not blocks:
        return []

    stacked = np.vstack(blocks)
    low = np.quantile(stacked, 1.0 - quantile, axis=0)
    high = np.quantile(stacked, quantile, axis=0)

    if front is not None:
        reference = np.asarray(front, dtype=float)
        low = np.minimum(low, reference.min(axis=0))
        high = np.maximum(high, reference.max(axis=0))

    # A degenerate axis would collapse to a single line without this.
    span = np.where(high > low, high - low, 1.0)
    return [
        (float(lo - margin * width), float(hi + margin * width))
        for lo, hi, width in zip(low, high, span, strict=True)
    ]


def reference_front(
    run: Run, metrics: dict[str, object], num_points: int = 200
) -> np.ndarray | None:
    """Return the analytic front to overlay on a run, when one applies.

    The front describes the real problem family. A run produced by the
    stand-in engine optimises a different function, so overlaying the front on
    it would invite a comparison that means nothing; in that case this returns
    ``None`` and the caller should say so rather than draw it.

    Args:
        run: The run being plotted.
        metrics: That run's metrics, read for the engine that produced it.
        num_points: How many points to place along the front.

    Returns:
        Objective vectors of shape ``(num_points, 3)``, or ``None`` if the run
        is not comparable with the front.
    """
    if metrics.get("engine") != REAL_ENGINE:
        return None
    return ProblemFamily.from_cell(run.cell).analytic_front(num_points)
