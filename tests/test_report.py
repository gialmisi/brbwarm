"""The calibration report renders from artifacts and states its own criterion."""

import numpy as np
import polars as pl
import pytest

from brbwarm.metrics.calibration import Criterion
from brbwarm.metrics.report import FINAL_IGD_FIGURE, TRAJECTORY_FIGURE, write_report

pytest.importorskip("matplotlib")


def _row(n, k, lam, budget, seed, trajectory):
    return {
        "n": n,
        "k": k,
        "lambda": lam,
        "budget": budget,
        "seed": seed,
        "igd_initial": trajectory[0],
        "igd_final": trajectory[-1],
        "igd_auc": float(np.trapezoid(trajectory)),
        "igd_trajectory": list(trajectory),
        "algorithm": "nsga3",
        "template": "Template1",
        "population_size": 91,
    }


def _sweep(include_candidate=True):
    rows = []
    for seed in (1, 2, 3):
        rows.append(_row(10, 3, 0.5, 50, seed, np.linspace(0.5, 0.01, 50)))
        rows.append(
            _row(
                20, 8, 20.0, 50, seed, np.concatenate([np.linspace(1.0, 0.6, 10), np.full(40, 0.6)])
            )
        )
        if include_candidate:
            rows.append(_row(20, 5, 2.0, 50, seed, np.linspace(1.0, 0.08, 50)))
    return pl.DataFrame(rows)


def test_the_report_and_its_figures_are_written(tmp_path):
    path = write_report(_sweep(), tmp_path)
    assert path.name == "calibration_report.md"
    assert (tmp_path / "figures" / TRAJECTORY_FIGURE).stat().st_size > 0
    assert (tmp_path / "figures" / FINAL_IGD_FIGURE).stat().st_size > 0


def test_the_report_states_the_criterion_and_lists_candidates(tmp_path):
    text = write_report(_sweep(), tmp_path).read_text(encoding="utf-8")
    assert "## Criterion" in text
    assert "## Candidates" in text
    assert "Converged" in text and "Stalled" in text
    assert "1 of 3 cells qualify" in text


def test_the_report_recommends_a_cell_when_one_qualifies(tmp_path):
    text = write_report(_sweep(), tmp_path).read_text(encoding="utf-8")
    assert "### Recommendation" in text
    assert "**n = 20, k = 5, lambda = 2, budget = 50.**" in text


def test_the_report_makes_no_recommendation_when_nothing_qualifies(tmp_path):
    text = write_report(_sweep(include_candidate=False), tmp_path).read_text(encoding="utf-8")
    assert "### Recommendation" not in text


def test_the_report_says_plainly_when_nothing_qualifies(tmp_path):
    """A sweep that finds nothing must say so, not quietly present a best-of."""
    text = write_report(_sweep(include_candidate=False), tmp_path).read_text(encoding="utf-8")
    assert "**No cell in the swept range met the criterion.**" in text


def test_every_cell_is_reported_not_only_the_candidates(tmp_path):
    text = write_report(_sweep(), tmp_path).read_text(encoding="utf-8")
    assert "## Every cell" in text
    assert (
        text.count("| converged |") + text.count("| stalled |") + text.count("| candidate |") >= 3
    )


def test_provenance_is_recorded_when_supplied(tmp_path):
    text = write_report(_sweep(), tmp_path, provenance={"algorithm": "nsga3"}).read_text(
        encoding="utf-8"
    )
    assert "## Provenance" in text
    assert "**algorithm**: nsga3" in text


def test_a_stricter_criterion_narrows_the_shortlist(tmp_path):
    lenient = write_report(_sweep(), tmp_path / "a", Criterion(converged_multiple=2.0))
    strict = write_report(_sweep(), tmp_path / "b", Criterion(converged_multiple=50.0))
    assert "1 of 3 cells qualify" in lenient.read_text(encoding="utf-8")
    assert "**No cell in the swept range met the criterion.**" in strict.read_text(encoding="utf-8")
