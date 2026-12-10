"""Tests for the supplement document's LaTeX fragments and the walk's trace."""

import numpy as np

from brbwarm.harness.supplement_latex import _signs, _tex, markdown_table_rows, markdown_to_latex
from brbwarm.prior.walk import walk_population


def test_tex_escapes_and_typesets_igd_plus() -> None:
    assert _tex("30% of IGD+ & a_b") == r"30\% of IGD$^+$ \& a\_b"


def test_signs_are_typeset() -> None:
    assert _signs("+=-") == r"+$\cdot$$-$"


def test_markdown_table_rows_skips_the_rule() -> None:
    head, rows = markdown_table_rows(["| a | b |", "|---|---|", "| 1 | 2 |", "| 3 | 4 |"])
    assert head == ["a", "b"]
    assert rows == [["1", "2"], ["3", "4"]]


def test_markdown_to_latex_converts_headings_tables_and_quotes() -> None:
    text = "# Title\n\n## Part\n\n| x | y |\n|---|---|\n| -0.5 | 5% |\n\n> one\n> two\n"
    out = markdown_to_latex(text, label_prefix="t")
    assert "Title" not in out
    assert r"\paragraph{Part.}" in out
    assert r"$-$0.5 & 5\% \\" in out
    assert r"\begin{quote}" in out and r"one\\ two" in out


def test_walk_trace_records_every_member_and_changes_nothing() -> None:
    def directions(design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sign = np.array([[1.0, 1.0], [1.0, -1.0]])
        return sign, np.full((2, 2), 0.5)

    def feasibility(designs: np.ndarray) -> np.ndarray:
        return np.maximum(designs.sum(axis=1) - 1.2, 0.0)

    weights = np.array([[1.0]])
    plain = walk_population(directions, 2, feasibility, 6, seed=3, weights=weights)
    trace: list = []
    traced = walk_population(directions, 2, feasibility, 6, seed=3, weights=weights, trace=trace)
    np.testing.assert_array_equal(plain, traced)
    assert len(trace) == 6
    for start, seat, landed in trace:
        assert feasibility(seat[None, :])[0] == 0.0
        assert feasibility(landed[None, :])[0] == 0.0
        assert start.shape == seat.shape == landed.shape == (2,)
