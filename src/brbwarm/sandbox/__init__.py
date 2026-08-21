"""An interactive sandbox for authoring priors and watching what they do.

Requires the optional ``viz`` extra. The logic lives in
:mod:`brbwarm.sandbox.model` and has no Streamlit dependency, so it can be
exercised from tests or a notebook; :mod:`brbwarm.sandbox.app` is the interface
over it.
"""

from brbwarm.sandbox.model import (
    SILENT,
    Scenario,
    initial_populations,
    oracle_rows,
    population_diagnostics,
    rule_set_from_rows,
)

__all__ = [
    "SILENT",
    "Scenario",
    "initial_populations",
    "oracle_rows",
    "population_diagnostics",
    "rule_set_from_rows",
]
