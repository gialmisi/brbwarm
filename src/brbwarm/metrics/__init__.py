"""Convergence indicators and the measures that compare two runs.

IGD, IGD+ and hypervolume come from ``desdeo.tools.indicators_unary``; the additive
epsilon indicator, the feasible share, the per-generation trajectories and the
head-start-sensitive scalars are computed here, as are set coverage between two
runs and design novelty against the reference designs.
"""

from brbwarm.metrics.convergence import (
    DEFAULT_REFERENCE_POINT,
    area_under_curve,
    budget_to_target,
    epsilon_at,
    epsilon_trajectory,
    feasible_share_trajectory,
    hypervolume_at,
    hypervolume_trajectory,
    igd_at,
    igd_plus_at,
    igd_plus_trajectory,
    igd_trajectory,
    normalise,
    summarise_convergence,
)
from brbwarm.metrics.coverage import coverage_trajectory, design_novelty, dominates, set_coverage

__all__ = [
    "DEFAULT_REFERENCE_POINT",
    "area_under_curve",
    "budget_to_target",
    "coverage_trajectory",
    "design_novelty",
    "dominates",
    "epsilon_at",
    "epsilon_trajectory",
    "feasible_share_trajectory",
    "hypervolume_at",
    "hypervolume_trajectory",
    "igd_at",
    "igd_plus_at",
    "igd_plus_trajectory",
    "igd_trajectory",
    "normalise",
    "set_coverage",
    "summarise_convergence",
]
