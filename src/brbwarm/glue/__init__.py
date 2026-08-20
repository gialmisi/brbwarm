"""Utilities to connect plain-numpy and DESDEO objects.

`desdeo-brb` handles plain numpy objects. Needed conversions into
a DESDEO ``Problem``, ``pl.DataFrame`` population, or ``EMOOptions`` happens
exclusively here.
"""

from brbwarm.glue.population import frame_to_population, population_to_frame
from brbwarm.glue.problem_adapter import as_desdeo_problem

__all__ = ["as_desdeo_problem", "frame_to_population", "population_to_frame"]
