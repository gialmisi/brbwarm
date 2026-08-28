"""The shipped configuration is valid and the workflow plans the expected DAG."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from brbwarm.config import ExperimentConfig, FactorCell

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "config" / "config.yaml"
DATA = Path(__file__).resolve().parent / "data"
SNAKEFILE = REPO / "workflow" / "Snakefile"
ENV = REPO / "workflow" / "envs" / "brbwarm.yaml"


def test_the_shipped_configuration_is_valid():
    config = ExperimentConfig.from_yaml(CONFIG)
    assert config.arms
    assert config.seeds
    assert config.cell_ids()


def test_every_shipped_cell_id_round_trips():
    for cell_id in ExperimentConfig.from_yaml(CONFIG).cell_ids():
        assert FactorCell.from_cell_id(cell_id).cell_id == cell_id


def test_the_pinned_environment_pins_both_libraries_by_commit():
    spec = yaml.safe_load(ENV.read_text(encoding="utf-8"))
    pips = next(entry for entry in spec["dependencies"] if isinstance(entry, dict))["pip"]
    pinned = [entry for entry in pips if entry.startswith("git+")]
    assert len(pinned) == 2
    for entry in pinned:
        _, _, revision = entry.rpartition("@")
        assert len(revision) == 40, f"{entry} is not pinned to a full commit SHA"
        assert all(character in "0123456789abcdef" for character in revision)


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("snakemake") is None, reason="snakemake is not on PATH")
def test_the_workflow_plans_one_job_per_stage_per_cell(tmp_path):
    config = ExperimentConfig.from_yaml(CONFIG)
    expected_cells = len(config.arms) * len(config.cell_ids()) * len(config.seeds)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "--dry-run",
            "--quiet",
            "rules",
            "--snakefile",
            str(SNAKEFILE),
            "--directory",
            str(REPO),
            "--config",
            f"results_dir={tmp_path}",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    assert completed.returncode == 0, completed.stderr

    counts = _job_counts(completed.stdout)
    assert counts["initial_population"] == expected_cells
    assert counts["run_cell"] == expected_cells
    assert counts["cell_metrics"] == expected_cells
    assert counts["summary"] == 1


def _job_counts(output: str) -> dict[str, int]:
    """Parse the job-stats table Snakemake prints in its dry run."""
    counts: dict[str, int] = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit():
            counts[fields[0]] = int(fields[1])
    return counts


def test_the_rules_are_handed_the_resolved_configuration(tmp_path):
    """A configuration passed on the command line must reach the CLI.

    Snakemake merges a command-line configuration over the one the workflow
    declares, and lists the command-line file *first* in ``workflow.configfiles``.
    Handing a rule either file by position is therefore wrong; the workflow
    writes the merged result out and passes that.
    """
    override = tmp_path / "override.yaml"
    override.write_text(
        yaml.safe_dump({"results_dir": str(tmp_path / "out"), "emo": {"engine": "desdeo"}}),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "--dry-run",
            "--quiet",
            "rules",
            "--snakefile",
            str(SNAKEFILE),
            "--directory",
            str(REPO),
            "--configfile",
            str(override),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    assert completed.returncode == 0, completed.stderr

    resolved = tmp_path / "out" / "resolved_config.yaml"
    assert resolved.is_file(), "the workflow did not write the configuration it resolved"
    assert yaml.safe_load(resolved.read_text())["emo"]["engine"] == "desdeo"


def test_the_problem_and_optimizer_are_part_of_the_artifact_path(tmp_path):
    """Two problems or two optimizers must not overwrite one another's results."""
    override = tmp_path / "override.yaml"
    override.write_text(
        yaml.safe_dump(
            {
                "results_dir": str(tmp_path / "out"),
                "problems": ["needle"],
                "algorithms": ["nsga3", "rvea"],
            }
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "--dry-run",
            "--quiet",
            "rules",
            "--snakefile",
            str(SNAKEFILE),
            "--directory",
            str(REPO),
            "--configfile",
            str(override),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    assert completed.returncode == 0, completed.stderr

    config = ExperimentConfig.from_yaml(CONFIG)
    expected = len(config.arms) * len(config.cell_ids()) * len(config.seeds)
    counts = _job_counts(completed.stdout)
    # One set of runs per optimizer, not one set shared between them.
    assert counts["initial_population"] == 2 * expected


def test_a_size_off_the_lattice_is_refused(tmp_path):
    """The size follows from the study, not from which optimizers are present.

    NSGA-II would accept 100, but a sweep of it alone must still land where a
    sweep of NSGA-III alone lands, or the two could never be compared.

    Population is a factor now, so it names the artifact path. Silently running
    105 for a cell whose path says 100 would make the path lie about what was
    run, so a size off the lattice is refused rather than resolved.
    """
    grid = yaml.safe_load((DATA / "problem_grid.yaml").read_text())
    grid["population"] = [100]
    override = tmp_path / "override.yaml"
    override.write_text(
        yaml.safe_dump(
            {
                "results_dir": str(tmp_path / "out"),
                # nsga2 takes the size as given; the reference-vector methods
                # realise only certain counts.
                "algorithms": ["nsga2"],
                "factors": grid,
                "emo": {"engine": "desdeo"},
            }
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "--dry-run",
            "--quiet",
            "rules",
            "--snakefile",
            str(SNAKEFILE),
            "--directory",
            str(REPO),
            "--configfile",
            str(override),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    assert completed.returncode != 0
    # 105 is nearer to 100 than 91 is, and every algorithm realises it exactly.
    assert "the nearest that is, is 105" in completed.stdout + completed.stderr
