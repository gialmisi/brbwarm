"""Warm-starting an EMO population from a belief-rule-base prior.

The package is importable
and runnable without Snakemake; the workflow in ``workflow/`` only invokes
CLI entry points from `brbwarm.harness.cli`.
"""

from brbwarm.config import ExperimentConfig, FactorCell

__all__ = ["ExperimentConfig", "FactorCell", "__version__"]

__version__ = "0.1.0"
