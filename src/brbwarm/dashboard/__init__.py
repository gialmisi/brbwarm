"""An interactive view over a results tree.

Requires the optional ``viz`` extra. The data layer in
:mod:`brbwarm.dashboard.data` has no Dash or Plotly dependency and can be used
on its own from a notebook; importing `build_app` pulls in Dash.
"""

from brbwarm.dashboard.data import Run, discover_runs, load_metrics, objectives_at

__all__ = ["Run", "discover_runs", "load_metrics", "objectives_at"]
