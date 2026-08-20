"""An interactive view over a results tree.

Two questions the dashboard is built to answer: where a population sits in
objective space relative to the front it is chasing, and how fast each arm got
there. Everything is read from the persisted artifacts, so the dashboard never
runs anything and can be pointed at a partially complete sweep.
"""

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from brbwarm.dashboard.data import (
    OBJECTIVE_COLUMNS,
    Run,
    discover_runs,
    generation_range,
    load_metrics,
    objectives_at,
    reference_front,
)

# Colour cycle for arms, chosen to stay distinguishable in both orders.
_ARM_COLOURS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
# Metric plotted against generation when a run records a trajectory.
_TRAJECTORY_KEY = "best_fitness_trajectory"


def _arm_colour(arm: str, arms: list[str]) -> str:
    """Return a stable colour for *arm* within *arms*."""
    return _ARM_COLOURS[arms.index(arm) % len(_ARM_COLOURS)]


def _empty_figure(message: str) -> go.Figure:
    """Return a figure that displays *message* instead of axes."""
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, font={"size": 14})
    figure.update_layout(
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    return figure


def objective_space_figure(
    runs: list[Run], metrics_by_run: dict[str, dict[str, Any]], generation: int | None
) -> go.Figure:
    """Plot the populations of several runs in objective space.

    Args:
        runs: The runs to draw, expected to share a factor cell.
        metrics_by_run: Metrics keyed by run label, used to decide whether the
            analytic front applies.
        generation: Which generation to draw. ``None`` draws the last recorded.

    Returns:
        A three-dimensional scatter, with the analytic front overlaid when the
        runs are comparable with it.
    """
    drawable = [run for run in runs if run.has_run_record()]
    if not drawable:
        return _empty_figure("No run records for this selection.")

    arms = sorted({run.arm for run in drawable})
    figure = go.Figure()

    front = reference_front(drawable[0], metrics_by_run.get(drawable[0].label, {}))
    if front is not None:
        figure.add_trace(
            go.Scatter3d(
                x=front[:, 0],
                y=front[:, 1],
                z=front[:, 2],
                mode="lines",
                name="analytic front",
                line={"color": "#333333", "width": 6},
            )
        )

    for run in drawable:
        points = objectives_at(run, generation)
        figure.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                name=run.label,
                marker={"size": 4, "opacity": 0.75, "color": _arm_colour(run.arm, arms)},
            )
        )

    title = "Objective space" if front is not None else "Objective space (front not comparable)"
    figure.update_layout(
        title=title,
        scene={
            "xaxis_title": OBJECTIVE_COLUMNS[0],
            "yaxis_title": OBJECTIVE_COLUMNS[1],
            "zaxis_title": OBJECTIVE_COLUMNS[2],
        },
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h", "y": -0.05},
    )
    return figure


def convergence_figure(runs: list[Run], metrics_by_run: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot each run's recorded trajectory against generation.

    Args:
        runs: The runs to draw.
        metrics_by_run: Metrics keyed by run label.

    Returns:
        One line per run, coloured by arm.
    """
    arms = sorted({run.arm for run in runs})
    figure = go.Figure()
    drawn = False

    for run in runs:
        trajectory = metrics_by_run.get(run.label, {}).get(_TRAJECTORY_KEY)
        if not trajectory:
            continue
        drawn = True
        figure.add_trace(
            go.Scatter(
                x=list(range(1, len(trajectory) + 1)),
                y=trajectory,
                mode="lines+markers",
                name=run.label,
                line={"color": _arm_colour(run.arm, arms)},
            )
        )

    if not drawn:
        return _empty_figure("No trajectories recorded for this selection.")

    figure.update_layout(
        title="Convergence",
        xaxis_title="generation",
        yaxis_title=_TRAJECTORY_KEY.replace("_", " "),
        margin={"l": 60, "r": 20, "t": 40, "b": 50},
        legend={"orientation": "h", "y": -0.2},
    )
    return figure


def build_app(results_dir: str | Path) -> Dash:
    """Build the dashboard over a results tree.

    The tree is read once at construction, so restart the app after a sweep
    finishes rather than expecting it to notice new cells.

    Args:
        results_dir: Root the workflow wrote into.

    Returns:
        A Dash application, not yet running.
    """
    runs = discover_runs(results_dir)
    metrics = load_metrics(runs)
    metrics_by_run = {
        run.label: row
        for run, row in zip(
            runs, metrics.to_dicts() if not metrics.is_empty() else [], strict=False
        )
    }
    cell_ids = sorted({run.cell.cell_id for run in runs})

    app = Dash(__name__, title="brbwarm")
    app.layout = html.Div(
        style={"fontFamily": "system-ui, sans-serif", "margin": "1.5rem", "maxWidth": "1100px"},
        children=[
            html.H1("brbwarm results", style={"fontSize": "1.4rem"}),
            html.P(
                f"{len(runs)} run(s) under {Path(results_dir).resolve()}",
                style={"color": "#666", "fontSize": "0.9rem"},
            ),
            html.Label("Factor cell"),
            dcc.Dropdown(
                id="cell",
                options=[{"label": cell_id, "value": cell_id} for cell_id in cell_ids],
                value=cell_ids[0] if cell_ids else None,
                clearable=False,
            ),
            html.Label("Generation", style={"marginTop": "1rem", "display": "block"}),
            dcc.Slider(
                id="generation", min=1, max=1, step=1, value=1, tooltip={"placement": "bottom"}
            ),
            dcc.Graph(id="objective-space", style={"height": "560px"}),
            dcc.Graph(id="convergence", style={"height": "360px"}),
        ],
    )

    def _runs_for(cell_id: str | None) -> list[Run]:
        return [run for run in runs if run.cell.cell_id == cell_id]

    @app.callback(
        Output("generation", "min"),
        Output("generation", "max"),
        Output("generation", "value"),
        Input("cell", "value"),
    )
    def _bound_slider(cell_id: str | None) -> tuple[int, int, int]:
        """Fit the generation slider to the selected cell's recorded range."""
        available = [run for run in _runs_for(cell_id) if run.has_run_record()]
        if not available:
            return 1, 1, 1
        bounds = [generation_range(run) for run in available]
        first = min(low for low, _ in bounds)
        last = max(high for _, high in bounds)
        return first, last, last

    @app.callback(
        Output("objective-space", "figure"),
        Input("cell", "value"),
        Input("generation", "value"),
    )
    def _objective_space(cell_id: str | None, generation: int) -> go.Figure:
        """Redraw objective space for the selected cell and generation."""
        return objective_space_figure(_runs_for(cell_id), metrics_by_run, generation)

    @app.callback(Output("convergence", "figure"), Input("cell", "value"))
    def _convergence(cell_id: str | None) -> go.Figure:
        """Redraw the convergence panel for the selected cell."""
        return convergence_figure(_runs_for(cell_id), metrics_by_run)

    return app


def serve(results_dir: str | Path, host: str = "127.0.0.1", port: int = 8050) -> None:
    """Build and serve the dashboard.

    Args:
        results_dir: Root the workflow wrote into.
        host: Interface to bind.
        port: Port to bind.
    """
    build_app(results_dir).run(host=host, port=port)
