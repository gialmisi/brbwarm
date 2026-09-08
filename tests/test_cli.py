"""The three stages chain from the shell: a front, a sweep, a report."""

import json

import pytest
import yaml

from brbwarm.harness.cli import main
from brbwarm.harness.sweep import cell_path

SWEEP = {
    "problems": ["truss"],
    "algorithms": ["nsga2"],
    "populations": [10],
    "evaluations": 30,
    "seeds": [1, 2],
    "arms": ["cold", "interview", "bluffing"],
    "engineer": {"history": 40, "surprises": 2},
}


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(SWEEP), encoding="utf-8")
    return path


def test_no_subcommand_prints_help(capsys):
    assert main([]) == 1
    assert "reference-front" in capsys.readouterr().out


def test_a_sweep_writes_one_result_file_per_cell(config_path, tmp_path):
    out = tmp_path / "results"
    assert main(["sweep", "--config", str(config_path), "--out", str(out)]) == 0
    path = cell_path(out, "nsga2", 10, "truss")
    assert path.is_file()
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["population"] == 10
    for arm in SWEEP["arms"]:
        assert len(record[arm]["igd"]) == 2
        assert len(record[arm]["igd"][0]) == 3
        assert len(record[arm]["feasible"][0]) == 3
    # The warm arms carry a rule count and coverage against cold; the cold arm does not.
    assert record["interview"]["rules"][0] > 0
    assert len(record["interview"]["cover"][0]) == 3
    assert record["cold"]["cover"] == [[], []]
    assert record["_provenance"]["algorithm"] == "nsga2"
    assert record["_provenance"]["config"]["evaluations"] == 30
    assert "desdeo_version" in record["_provenance"]


def test_a_sweep_can_be_restricted_to_some_problems_and_refuses_unknown_ones(config_path, tmp_path):
    out = tmp_path / "results"
    with pytest.raises(ValueError, match="not in the sweep"):
        main(["sweep", "--config", str(config_path), "--out", str(out), "--problems", "rocket"])
    assert (
        main(["sweep", "--config", str(config_path), "--out", str(out), "--problems", "truss"]) == 0
    )


def test_a_report_tabulates_and_plots_a_sweep(config_path, tmp_path):
    out = tmp_path / "results"
    assert main(["sweep", "--config", str(config_path), "--out", str(out)]) == 0
    report = tmp_path / "report"
    assert main(["report", "--results", str(out), "--out", str(report)]) == 0
    table = (report / "tables.md").read_text(encoding="utf-8")
    assert "interview vs cold" in table and "bluffing vs cold" in table
    assert "interview vs bluffing" in table
    assert (report / "nsga2_p10.png").is_file()


def test_a_report_needs_results(tmp_path):
    with pytest.raises(ValueError, match="No result files"):
        main(["report", "--results", str(tmp_path), "--out", str(tmp_path / "r")])


def test_an_unknown_problem_in_the_configuration_is_refused(tmp_path):
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump({**SWEEP, "problems": ["needle"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown problems"):
        main(["sweep", "--config", str(path), "--out", str(tmp_path / "r")])


def test_an_existing_front_is_not_overwritten_by_accident(tmp_path):
    """Generating a front is slow and changes every measurement; refuse unless asked."""
    from brbwarm.problem.reference import ReferenceFront, front_path, save_reference_front

    save_reference_front(
        front_path("truss", "n3", tmp_path),
        ReferenceFront(objectives=[[0.0, 1.0, 1.0]], provenance={}),
    )
    with pytest.raises(ValueError, match="already exists"):
        main(["reference-front", "--problem", "truss", "--directory", str(tmp_path)])


def test_explain_writes_the_engineers_reading_of_one_cell(config_path, tmp_path):
    out = tmp_path / "explain.md"
    assert (
        main(
            [
                "explain",
                "--config",
                str(config_path),
                "--problem",
                "truss",
                "--seed",
                "1",
                "--out",
                str(out),
                "--algorithm",
                "nsga2",
                "--population",
                "10",
            ]
        )
        == 0
    )
    text = out.read_text(encoding="utf-8")
    assert "## Which stated effects hold among the good designs" in text
    assert "Bluffer" in text


def test_transcript_writes_the_interview_as_a_latex_table(config_path, tmp_path):
    out = tmp_path / "transcript.tex"
    assert (
        main(
            [
                "transcript",
                "--config",
                str(config_path),
                "--problem",
                "truss",
                "--seed",
                "1",
                "--out",
                str(out),
                "--variables",
                "a,b,c",
                "--outputs",
                "mass,stress,deflection",
                "--output-unit",
                "kg,,mm",
                "--output-scale",
                "1,1,1000",
            ]
        )
        == 0
    )
    text = out.read_text(encoding="utf-8")
    assert text.startswith("% Generated by `brbwarm transcript`")
    assert r"\begin{table}" in text and r"\label{tab:transcript-truss-1}" in text
    assert "Single effects & " in text and "Rules & " in text
    assert " kg" in text and " mm" in text
