"""The shipped configuration is valid and the workflow plans one job per cell."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from brbwarm.config import SweepConfig

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "config" / "paper.yaml"
SNAKEFILE = REPO / "workflow" / "Snakefile"
ENV = REPO / "workflow" / "envs" / "brbwarm.yaml"


def test_the_shipped_configuration_is_valid():
    config = SweepConfig.from_yaml(CONFIG)
    assert config.arms == ["cold", "interview", "bluffing"]
    assert len(config.problems) == 12


def test_the_pinned_environment_pins_both_libraries_by_commit():
    spec = yaml.safe_load(ENV.read_text(encoding="utf-8"))
    pips = next(entry for entry in spec["dependencies"] if isinstance(entry, dict))["pip"]
    pinned = [entry for entry in pips if entry.startswith("git+")]
    assert len(pinned) == 2
    for entry in pinned:
        _, _, revision = entry.rpartition("@")
        assert len(revision) == 40, f"{entry} is not pinned to a full commit SHA"
        assert all(character in "0123456789abcdef" for character in revision)


@pytest.mark.skipif(shutil.which("snakemake") is None, reason="snakemake is not on PATH")
def test_the_workflow_plans_one_job_per_cell_and_a_report(tmp_path):
    config = SweepConfig.from_yaml(CONFIG)
    cells = len(config.problems) * len(config.algorithms) * len(config.populations)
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
    counts = {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            counts[parts[0]] = int(parts[1])
    assert counts.get("cell") == cells
    assert counts.get("report") == 1
    exhibits = yaml.safe_load((REPO / "config" / "exhibits.yaml").read_text(encoding="utf-8"))
    assert counts.get("transcript") == len(exhibits["transcripts"])
    assert counts.get("paper_table") == 1
    assert counts.get("paper_figure") == len(exhibits["figures"])
    assert counts.get("supplement") == 1
    checks = SweepConfig.from_yaml(REPO / "config" / "checks.yaml")
    assert "seeded" in checks.arms
    assert counts.get("check_cell") == len(checks.problems) * len(checks.algorithms) * len(
        checks.populations
    )
    assert counts.get("check_report") == 1
    assert counts.get("supplement_pdf") == (1 if shutil.which("pandoc") else None)
