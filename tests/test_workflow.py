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
