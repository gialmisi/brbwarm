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

from brbwarm.dashboard.data import (
    Run,
    discover_runs,
    generation_range,
    load_metrics,
    objective_bounds,
    objectives_at,
    reference_front,
)
from brbwarm.viz import (
    Series,
    empty_figure,
    objective_cloud,
    objective_planes,
    trajectories,
)

# Colour cycle for arms, chosen to stay distinguishable in both orders.
_ARM_COLOURS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
# How long each generation is shown while playing, in milliseconds.
FRAME_MILLISECONDS = 350

# View modes offered for objective space.
PROJECTIONS = "projections"
SCATTER_3D = "scatter3d"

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


def _series_for(runs: list[Run], generation: int | None) -> list[Series]:
    """Turn runs into labelled point sets, reading each record once."""
    arms = sorted({run.arm for run in runs})
    return [
        Series(run.label, objectives_at(run, generation), _arm_colour(run.arm, arms))
        for run in runs
    ]


def _title(front: np.ndarray | None, generation: int | None) -> str:
    """Return a title naming the generation drawn and flagging a withheld front."""
    when = "last generation" if generation is None else f"generation {generation}"
    suffix = "" if front is not None else " -- front not comparable"
    return f"Objective space, {when}{suffix}"


def objective_space_figure(
    runs: list[Run],
    metrics_by_run: dict[str, dict[str, Any]],
    generation: int | None,
    view: str = PROJECTIONS,
) -> go.Figure:
    """Draw objective space for a set of runs in the requested view.

    Args:
        runs: The runs to draw, expected to share a factor cell.
        metrics_by_run: Metrics keyed by run label, used to decide whether the
            analytic front applies.
        generation: Which generation to draw. ``None`` draws the last recorded.
        view: :data:`PROJECTIONS` or :data:`SCATTER_3D`.

    Returns:
        The requested figure, with the analytic front overlaid when the runs are
        comparable with it.
    """
    drawable = [run for run in runs if run.has_run_record()]
    if not drawable:
        return empty_figure("No run records for this selection.")

    front = reference_front(drawable[0], metrics_by_run.get(drawable[0].label, {}))
    series = _series_for(drawable, generation)
    # Bounds span every generation, not just the one drawn, so playing a cell
    # shows the population moving rather than the axes rescaling around it.
    bounds = objective_bounds(drawable, front)
    title = _title(front, generation)

    draw = objective_cloud if view == SCATTER_3D else objective_planes
    return draw(series, front, bounds, title)


def projection_figure(
    runs: list[Run], metrics_by_run: dict[str, dict[str, Any]], generation: int | None
) -> go.Figure:
    """Draw the populations on each of the three objective planes."""
    return objective_space_figure(runs, metrics_by_run, generation, PROJECTIONS)


def scatter3d_figure(
    runs: list[Run], metrics_by_run: dict[str, dict[str, Any]], generation: int | None
) -> go.Figure:
    """Draw the populations as a three-dimensional cloud."""
    return objective_space_figure(runs, metrics_by_run, generation, SCATTER_3D)


def convergence_figure(runs: list[Run], metrics_by_run: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot each run's recorded trajectory against generation.

    Args:
        runs: The runs to draw.
        metrics_by_run: Metrics keyed by run label.

    Returns:
        One line per run, coloured by arm.
    """
    arms = sorted({run.arm for run in runs})
    series: list[tuple[str, list[float]]] = []
    colours: list[str] = []
    label = ""
    for run in runs:
        found = _trajectory(metrics_by_run.get(run.label, {}))
        if found is None:
            continue
        label, values = found
        series.append((run.label, values))
        colours.append(_arm_colour(run.arm, arms))

    if not series:
        return empty_figure("No trajectories recorded for this selection.")
    return trajectories(
        series,
        ylabel=label.replace("_", " "),
        title="Convergence",
        log=label == "igd_trajectory",
        colours=colours,
    )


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
