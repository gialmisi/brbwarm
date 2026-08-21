"""Convergence and prior-quality metrics.

Unary indicators come from ``desdeo.tools.indicators_unary``; this module adds
the head-start-sensitive scalars and the overlap measures DESDEO does not
provide.
"""

from brbwarm.metrics.convergence import (
    area_under_curve,
    budget_to_target,
    igd_at,
    igd_trajectory,
    summarise_convergence,
)
from brbwarm.metrics.quality import cell_overlap, project_all, score_prior

__all__ = [
    "area_under_curve",
    "cell_overlap",
    "project_all",
    "score_prior",
    "budget_to_target",
    "igd_at",
    "igd_trajectory",
    "summarise_convergence",
]
