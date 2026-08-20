"""The tunable three-objective family and its analytic ground truth.

Everything here is a plain callable over numpy arrays; wrapping into a DESDEO
problem lives in `brbwarm.glue.problem_adapter`.
"""

from brbwarm.problem.family import ProblemFamily
from brbwarm.problem.oracle import Cell, classify, enumerate_cells, referential_anchoring

__all__ = ["Cell", "ProblemFamily", "classify", "enumerate_cells", "referential_anchoring"]
