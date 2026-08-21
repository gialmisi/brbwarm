"""Figure builders over plain arrays, independent of any web framework.

The dashboard and the sandbox draw the same things from different sources (one
from artifacts on disk, the other from populations held in memory) so the
drawing lives here and each caller supplies its own data.
"""

from brbwarm.viz.figures import (
    OBJECTIVE_PLANES,
    Series,
    empty_figure,
    objective_cloud,
    objective_planes,
    palette_colour,
    trajectories,
)

__all__ = [
    "OBJECTIVE_PLANES",
    "Series",
    "empty_figure",
    "objective_cloud",
    "objective_planes",
    "palette_colour",
    "trajectories",
]
