"""An interactive view over a results tree.

Two questions the dashboard is built to answer: where a population sits in
objective space relative to the front it is chasing, and how fast each arm got
there. Everything is read from the persisted artifacts, so the dashboard never
runs anything and can be pointed at a partially complete sweep.
"""

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html
from plotly.subplots import make_subplots

from brbwarm.dashboard.data import (
    OBJECTIVE_COLUMNS,
    Run,
    discover_runs,
    generation_range,
    load_metrics,
    objective_bounds,
    objectives_at,
    reference_front,
)

# Colour cycle for arms, chosen to stay distinguishable in both orders.
_ARM_COLOURS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
# Trajectory keys a run might carry, best first. A real run records IGD against
# the analytic front; the stand-in engine records only its own fitness.
_TRAJECTORY_KEYS = ("igd_trajectory", "best_fitness_trajectory")


def _trajectory(metrics: dict[str, Any]) -> tuple[str, list[float]] | None:
    """Return the name and values of whichever trajectory a run recorded."""
    for key in _TRAJECTORY_KEYS:
        values = metrics.get(key)
        if values:
            return key, list(values)
    return None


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


# The three coordinate planes of a three-objective space, as index pairs.
OBJECTIVE_PLANES = ((0, 1), (0, 2), (1, 2))

# How long each generation is shown while playing, in milliseconds.
FRAME_MILLISECONDS = 350

# View modes offered for objective space.
PROJECTIONS = "projections"
SCATTER_3D = "scatter3d"


def next_generation(current: int, first: int, last: int) -> int:
    """Return the generation playback should show after *current*.

    Wraps at the end so playback loops rather than stopping unnoticed on the
    final frame.

    Args:
        current: The generation on screen.
        first: The first generation recorded.
        last: The last generation recorded.

    Returns:
        The generation to show next.
    """
    return first if current >= last else current + 1


def playback_state(n_clicks: int | None, paused: bool) -> tuple[bool, str]:
    """Return the playback state and button label after a click.

    Args:
        n_clicks: How many times the button has been pressed; ``None`` or zero
            means the app has just loaded and playback has not been asked for.
        paused: Whether playback is currently stopped.

    Returns:
        Whether playback should now be stopped, and the button's label.
    """
    if not n_clicks:
        return True, "Play"
    now_paused = not paused
    return now_paused, "Play" if now_paused else "Pause"


def _front_and_arms(
    runs: list[Run], metrics_by_run: dict[str, dict[str, Any]]
) -> tuple[list[Run], np.ndarray | None, list[str]]:
    """Return the drawable runs, the front that applies to them, and their arms."""
    drawable = [run for run in runs if run.has_run_record()]
    if not drawable:
        return [], None, []
    front = reference_front(drawable[0], metrics_by_run.get(drawable[0].label, {}))
    return drawable, front, sorted({run.arm for run in drawable})


def _title(front: np.ndarray | None, generation: int | None) -> str:
    """Return a title naming the generation drawn and flagging a withheld front."""
    when = "last generation" if generation is None else f"generation {generation}"
    suffix = "" if front is not None else " -- front not comparable"
    return f"Objective space, {when}{suffix}"


def projection_figure(
    runs: list[Run], metrics_by_run: dict[str, dict[str, Any]], generation: int | None
) -> go.Figure:
    """Plot the populations on each of the three objective planes.

    The default view. A rotatable three-dimensional cloud is good for grasping
    the shape of a front, but judging whether a population has reached it is
    easier on a flat plane where distance is not confounded by perspective.

    Args:
        runs: The runs to draw, expected to share a factor cell.
        metrics_by_run: Metrics keyed by run label.
        generation: Which generation to draw. ``None`` draws the last recorded.

    Returns:
        Three panels, one per plane, with the front's projection overlaid when
        the runs are comparable with it.
    """
    drawable, front, arms = _front_and_arms(runs, metrics_by_run)
    if not drawable:
        return _empty_figure("No run records for this selection.")

    figure = make_subplots(
        rows=1,
        cols=len(OBJECTIVE_PLANES),
        horizontal_spacing=0.07,
        subplot_titles=[
            f"{OBJECTIVE_COLUMNS[a]} vs {OBJECTIVE_COLUMNS[b]}" for a, b in OBJECTIVE_PLANES
        ],
    )

    # Read each run once rather than once per panel.
    populations = [(run, objectives_at(run, generation)) for run in drawable]
    bounds = objective_bounds(drawable, front)

    for column, (a, b) in enumerate(OBJECTIVE_PLANES, start=1):
        if front is not None:
            figure.add_trace(
                go.Scatter(
                    x=front[:, a],
                    y=front[:, b],
                    mode="lines",
                    name="analytic front",
                    legendgroup="front",
                    # One legend entry, not one per panel.
                    showlegend=column == 1,
                    line={"color": "#333333", "width": 2},
                ),
                row=1,
                col=column,
            )
        for run, points in populations:
            figure.add_trace(
                go.Scatter(
                    x=points[:, a],
                    y=points[:, b],
                    mode="markers",
                    name=run.label,
                    legendgroup=run.label,
                    showlegend=column == 1,
                    marker={"size": 5, "opacity": 0.7, "color": _arm_colour(run.arm, arms)},
                ),
                row=1,
                col=column,
            )
        figure.update_xaxes(
            title_text=OBJECTIVE_COLUMNS[a],
            range=list(bounds[a]) if bounds else None,
            row=1,
            col=column,
        )
        figure.update_yaxes(
            title_text=OBJECTIVE_COLUMNS[b],
            range=list(bounds[b]) if bounds else None,
            row=1,
            col=column,
        )

    figure.update_layout(
        title=_title(front, generation),
        margin={"l": 50, "r": 20, "t": 80, "b": 50},
        legend={"orientation": "h", "y": -0.18},
        # With the ranges above pinned, this keeps any zoom or pan the reader
        # applies from being undone by the next frame.
        uirevision="objective-space",
    )
    return figure


def scatter3d_figure(
    runs: list[Run], metrics_by_run: dict[str, dict[str, Any]], generation: int | None
) -> go.Figure:
    """Plot the populations of several runs as a three-dimensional cloud.

    Args:
        runs: The runs to draw, expected to share a factor cell.
        metrics_by_run: Metrics keyed by run label.
        generation: Which generation to draw. ``None`` draws the last recorded.

    Returns:
        A three-dimensional scatter, with the analytic front overlaid when the
        runs are comparable with it.
    """
    drawable, front, arms = _front_and_arms(runs, metrics_by_run)
    if not drawable:
        return _empty_figure("No run records for this selection.")

    figure = go.Figure()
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

    bounds = objective_bounds(drawable, front)
    figure.update_layout(
        title=_title(front, generation),
        scene={
            "xaxis": {"title": OBJECTIVE_COLUMNS[0], "range": list(bounds[0]) if bounds else None},
            "yaxis": {"title": OBJECTIVE_COLUMNS[1], "range": list(bounds[1]) if bounds else None},
            "zaxis": {"title": OBJECTIVE_COLUMNS[2], "range": list(bounds[2]) if bounds else None},
            "aspectmode": "cube",
        },
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h", "y": -0.05},
        # Keeps the camera where the reader put it across redraws, which
        # would otherwise reset the viewpoint on every frame while playing.
        uirevision="objective-space-3d",
    )
    return figure


def objective_space_figure(
    runs: list[Run],
    metrics_by_run: dict[str, dict[str, Any]],
    generation: int | None,
    view: str = PROJECTIONS,
) -> go.Figure:
    """Draw objective space in the requested view.

    Args:
        runs: The runs to draw.
        metrics_by_run: Metrics keyed by run label.
        generation: Which generation to draw.
        view: :data:`PROJECTIONS` or :data:`SCATTER_3D`.

    Returns:
        The requested figure.
    """
    if view == SCATTER_3D:
        return scatter3d_figure(runs, metrics_by_run, generation)
    return projection_figure(runs, metrics_by_run, generation)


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

    label = ""
    for run in runs:
        found = _trajectory(metrics_by_run.get(run.label, {}))
        if found is None:
            continue
        label, trajectory = found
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
        yaxis_title=label.replace("_", " "),
        # IGD spans orders of magnitude across the difficulty range, so a linear
        # axis would flatten every converged run onto the same line.
        yaxis_type="log" if label == "igd_trajectory" else "linear",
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
            html.Label("View", style={"marginTop": "1rem", "display": "block"}),
            dcc.RadioItems(
                id="view",
                options=[
                    {"label": " Objective planes", "value": PROJECTIONS},
                    {"label": " 3D scatter", "value": SCATTER_3D},
                ],
                value=PROJECTIONS,
                inline=True,
                inputStyle={"marginRight": "0.3rem"},
                labelStyle={"marginRight": "1.2rem"},
            ),
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "gap": "0.75rem",
                    "marginTop": "1rem",
                },
                children=[
                    html.Button(
                        "Play",
                        id="play",
                        n_clicks=0,
                        style={"minWidth": "5.5rem", "padding": "0.35rem 0.75rem"},
                    ),
                    html.Label("Generation", style={"whiteSpace": "nowrap"}),
                    html.Div(
                        dcc.Slider(
                            id="generation",
                            min=1,
                            max=1,
                            step=1,
                            value=1,
                            tooltip={"placement": "bottom", "always_visible": True},
                        ),
                        style={"flex": "1"},
                    ),
                ],
            ),
            dcc.Interval(id="ticker", interval=FRAME_MILLISECONDS, disabled=True),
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
        Input("ticker", "n_intervals"),
        State("generation", "value"),
    )
    def _bound_slider(
        cell_id: str | None, _ticks: int | None, current: int | None
    ) -> tuple[int, int, int]:
        """Fit the slider to the cell's range, and advance it while playing.

        Both jobs live in one callback because Dash allows a property only one
        writer, and both the cell selection and the playback ticker need to move
        the generation.
        """
        available = [run for run in _runs_for(cell_id) if run.has_run_record()]
        if not available:
            return 1, 1, 1
        bounds = [generation_range(run) for run in available]
        first = min(low for low, _ in bounds)
        last = max(high for _, high in bounds)

        if ctx.triggered_id == "ticker" and current is not None:
            return first, last, next_generation(current, first, last)
        return first, last, last

    @app.callback(
        Output("ticker", "disabled"),
        Output("play", "children"),
        Input("play", "n_clicks"),
        State("ticker", "disabled"),
    )
    def _toggle_playback(n_clicks: int | None, paused: bool) -> tuple[bool, str]:
        """Start or stop advancing the generation automatically."""
        return playback_state(n_clicks, paused)

    @app.callback(
        Output("objective-space", "figure"),
        Input("cell", "value"),
        Input("generation", "value"),
        Input("view", "value"),
    )
    def _objective_space(cell_id: str | None, generation: int, view: str) -> go.Figure:
        """Redraw objective space for the selected cell, generation, and view."""
        return objective_space_figure(_runs_for(cell_id), metrics_by_run, generation, view)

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
