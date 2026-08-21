"""An interactive view over a results tree.

Built for comparison. A sweep varies several things at once: the problem, the
optimizer, the arm, how much the expert said, and the question is usually what
one of them does while the others are held still. So the controls are one per
field that actually varies, the problem is fixed to keep comparisons meaningful,
and runs that differ only by seed are drawn as one line rather than five.

Everything is read from the persisted artifacts, so the dashboard never runs
anything and can be pointed at a partially complete sweep.
"""

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html

from brbwarm.dashboard.data import (
    FIELD_LABELS,
    Run,
    describe_condition,
    discover_runs,
    field_values,
    generation_range,
    group_by_condition,
    load_metrics,
    objective_bounds,
    objectives_at,
    reference_front,
    varying_fields,
)
from brbwarm.viz import (
    Series,
    empty_figure,
    objective_cloud,
    objective_planes,
    palette_colour,
    trajectories,
)

# How long each generation is shown while playing, in milliseconds.
FRAME_MILLISECONDS = 350

# View modes offered for objective space.
PROJECTIONS = "projections"
SCATTER_3D = "scatter3d"

# Indicators a run records, and whether smaller is better.
INDICATORS = {
    "igd_trajectory": ("IGD to the analytic front", True),
    "hv_trajectory": ("hypervolume", False),
    "best_fitness_trajectory": ("best fitness", True),
}

# The field the problem is fixed by; comparisons across problems are not
# meaningful, since each has its own front and its own oracle.
FIXED_FIELD = "problem"


def next_generation(current: int, first: int, last: int) -> int:
    """Return the generation playback should show after *current*.

    Wraps at the end so playback loops rather than stopping unnoticed.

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
        n_clicks: How many times the button has been pressed.
        paused: Whether playback is currently stopped.

    Returns:
        Whether playback should now be stopped, and the button's label.
    """
    if not n_clicks:
        return True, "Play"
    now_paused = not paused
    return now_paused, "Play" if now_paused else "Pause"


def matching(runs: list[Run], selections: dict[str, list]) -> list[Run]:
    """Return the runs whose fields all appear in *selections*.

    Args:
        runs: Every run discovered.
        selections: Mapping from field name to the values chosen for it. A field
            with nothing chosen excludes everything, which is what an empty
            control should mean.

    Returns:
        The runs that match.
    """
    return [
        run
        for run in runs
        if all(run.field(name) in set(values or []) for name, values in selections.items())
    ]


def distinguishing_fields(selections: dict[str, list]) -> tuple[str, ...]:
    """Return the fields the current selection actually compares across.

    A field pinned to one value is context rather than a comparison, so naming it
    on every line would be noise.
    """
    return tuple(name for name, values in selections.items() if len(values or []) > 1)


def trajectory_series(
    runs: list[Run],
    metrics_by_directory: dict[Path, dict[str, Any]],
    fields: tuple[str, ...],
    indicator: str,
) -> tuple[list[tuple[str, list[float]]], list[str], str]:
    """Reduce runs to one median trajectory per condition.

    Seeds are repetitions of one condition, so they are summarised rather than
    drawn separately: five lines per condition would bury the comparison the
    dashboard exists for.

    Args:
        runs: The runs to draw.
        metrics_by_directory: Metrics keyed by the run's directory.
        fields: The fields distinguishing one condition from another.
        indicator: Which recorded trajectory to read.

    Returns:
        Labelled median trajectories, their colours, and the axis label.
    """
    label, _ = INDICATORS.get(indicator, (indicator.replace("_", " "), True))
    grouped = group_by_condition(runs, fields)

    series: list[tuple[str, list[float]]] = []
    colours: list[str] = []
    for index, (values, members) in enumerate(grouped.items()):
        curves = [metrics_by_directory.get(run.directory, {}).get(indicator) for run in members]
        usable = [np.asarray(curve, dtype=float) for curve in curves if curve]
        if not usable:
            continue
        shortest = min(curve.size for curve in usable)
        median = np.median(np.stack([curve[:shortest] for curve in usable]), axis=0)
        series.append((describe_condition(fields, values), [float(v) for v in median]))
        colours.append(palette_colour(index))
    return series, colours, label


def objective_series(
    runs: list[Run],
    fields: tuple[str, ...],
    generation: int | None,
) -> list[Series]:
    """Pool each condition's seeds into one set of points.

    Args:
        runs: The runs to draw.
        fields: The fields distinguishing one condition from another.
        generation: Which generation to take. ``None`` takes the last recorded.

    Returns:
        One labelled series per condition.
    """
    grouped = group_by_condition([run for run in runs if run.has_run_record()], fields)
    series = []
    for index, (values, members) in enumerate(grouped.items()):
        points = np.vstack([objectives_at(run, generation) for run in members])
        series.append(Series(describe_condition(fields, values), points, palette_colour(index)))
    return series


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
    rows = metrics.to_dicts() if not metrics.is_empty() else []
    metrics_by_directory = {run.directory: row for run, row in zip(runs, rows, strict=False)}
    varying = varying_fields(runs)
    controls = [name for name in varying if name != FIXED_FIELD]

    app = Dash(__name__, title="brbwarm")
    app.layout = html.Div(
        style={"fontFamily": "system-ui, sans-serif", "margin": "1.5rem", "maxWidth": "1200px"},
        children=[
            html.H1("brbwarm results", style={"fontSize": "1.4rem"}),
            html.P(
                f"{len(runs)} run(s) under {Path(results_dir).resolve()}",
                style={"color": "#666", "fontSize": "0.9rem"},
            ),
            _selector_row(runs, varying, controls),
            html.Div(
                style={
                    "display": "flex",
                    "gap": "1.5rem",
                    "alignItems": "center",
                    "marginTop": "1rem",
                    "flexWrap": "wrap",
                },
                children=[
                    _radio("indicator", "Indicator", _indicator_options(rows), width="18rem"),
                    _radio(
                        "view",
                        "Objective space",
                        [
                            {"label": " planes", "value": PROJECTIONS},
                            {"label": " 3D", "value": SCATTER_3D},
                        ],
                        width="12rem",
                    ),
                ],
            ),
            dcc.Graph(id="convergence", style={"height": "420px"}),
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "gap": "0.75rem",
                    "marginTop": "0.5rem",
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
            dcc.Graph(id="objective-space", style={"height": "520px"}),
        ],
    )

    filter_inputs = [Input(f"filter-{name}", "value") for name in controls]

    def _selections(problem: str | None, values: list) -> dict[str, list]:
        chosen = {FIXED_FIELD: [problem] if problem else []}
        chosen.update(dict(zip(controls, values, strict=True)))
        return chosen

    @app.callback(
        Output("generation", "min"),
        Output("generation", "max"),
        Output("generation", "value"),
        Input(f"filter-{FIXED_FIELD}", "value"),
        Input("ticker", "n_intervals"),
        State("generation", "value"),
        *[State(f"filter-{name}", "value") for name in controls],
    )
    def _bound_slider(
        problem: str | None, _ticks: int | None, current: int | None, *values: list
    ) -> tuple[int, int, int]:
        """Fit the slider to what is selected, and advance it while playing."""
        available = [
            run
            for run in matching(runs, _selections(problem, list(values)))
            if run.has_run_record()
        ]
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
        Output("convergence", "figure"),
        Input(f"filter-{FIXED_FIELD}", "value"),
        Input("indicator", "value"),
        *filter_inputs,
    )
    def _convergence(problem: str | None, indicator: str, *values: list) -> go.Figure:
        """Draw one median line per condition."""
        selections = _selections(problem, list(values))
        selected = matching(runs, selections)
        if not selected:
            return empty_figure("Nothing selected.")
        fields = distinguishing_fields(selections)
        series, colours, label = trajectory_series(
            selected, metrics_by_directory, fields, indicator
        )
        if not series:
            return empty_figure(f"No {label} recorded for this selection.")
        _, smaller_is_better = INDICATORS.get(indicator, (label, True))
        return trajectories(
            series,
            ylabel=label,
            title=f"{label} by generation, median over seeds",
            log=smaller_is_better,
            colours=colours,
        )

    @app.callback(
        Output("objective-space", "figure"),
        Input(f"filter-{FIXED_FIELD}", "value"),
        Input("generation", "value"),
        Input("view", "value"),
        *filter_inputs,
    )
    def _objective_space(
        problem: str | None, generation: int | None, view: str, *values: list
    ) -> go.Figure:
        """Draw each condition's populations, seeds pooled."""
        selections = _selections(problem, list(values))
        selected = [run for run in matching(runs, selections) if run.has_run_record()]
        if not selected:
            return empty_figure("Nothing selected.")

        fields = distinguishing_fields(selections)
        front = reference_front(selected[0], metrics_by_directory.get(selected[0].directory, {}))
        series = objective_series(selected, fields, generation)
        bounds = objective_bounds(selected, front)
        when = "last generation" if generation is None else f"generation {generation}"
        suffix = "" if front is not None else " -- front not comparable"
        title = f"Objective space, {when}{suffix}"
        draw = objective_cloud if view == SCATTER_3D else objective_planes
        return draw(series, front, bounds, title)

    return app


def _indicator_options(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return the indicators the loaded runs actually recorded."""
    present = {key for row in rows for key, value in row.items() if key in INDICATORS and value}
    ordered = [key for key in INDICATORS if key in present] or ["igd_trajectory"]
    return [{"label": f" {INDICATORS[key][0]}", "value": key} for key in ordered]


def _radio(identifier: str, label: str, options: list[dict[str, str]], width: str) -> html.Div:
    """Return a labelled inline radio group."""
    return html.Div(
        style={"minWidth": width},
        children=[
            html.Label(label, style={"fontSize": "0.85rem", "color": "#555"}),
            dcc.RadioItems(
                id=identifier,
                options=options,
                value=options[0]["value"],
                inline=True,
                inputStyle={"marginRight": "0.3rem"},
                labelStyle={"marginRight": "1rem"},
            ),
        ],
    )


def _selector_row(runs: list[Run], varying: tuple[str, ...], controls: list[str]) -> html.Div:
    """Return one control per field that varies, plus a note on what does not."""
    if not runs:
        return html.Div("No runs found.", style={"color": "#a00"})

    problems = field_values(runs, FIXED_FIELD)
    children = [
        html.Div(
            style={"minWidth": "12rem"},
            children=[
                html.Label(
                    FIELD_LABELS[FIXED_FIELD], style={"fontSize": "0.85rem", "color": "#555"}
                ),
                dcc.Dropdown(
                    id=f"filter-{FIXED_FIELD}",
                    options=[{"label": str(value), "value": value} for value in problems],
                    value=problems[0],
                    clearable=False,
                ),
            ],
        )
    ]
    for name in controls:
        values = field_values(runs, name)
        # Arms are what a run is usually compared across, so they all start on;
        # anything else starts pinned, to keep the first view readable.
        default = values if name == "arm" else values[:1]
        children.append(
            html.Div(
                style={"minWidth": "12rem", "flex": "1"},
                children=[
                    html.Label(FIELD_LABELS[name], style={"fontSize": "0.85rem", "color": "#555"}),
                    dcc.Dropdown(
                        id=f"filter-{name}",
                        options=[{"label": str(value), "value": value} for value in values],
                        value=default,
                        multi=True,
                    ),
                ],
            )
        )

    fixed = [name for name in ("k", "lam", "epsilon", "quality", "budget") if name not in varying]
    note = ", ".join(f"{FIELD_LABELS[name]}={field_values(runs, name)[0]}" for name in fixed)
    return html.Div(
        children=[
            html.Div(
                style={"display": "flex", "gap": "1rem", "flexWrap": "wrap"},
                children=children,
            ),
            html.P(
                f"Held fixed across every run: {note}." if note else "",
                style={"color": "#666", "fontSize": "0.8rem", "marginTop": "0.4rem"},
            ),
        ]
    )


def serve(results_dir: str | Path, host: str = "127.0.0.1", port: int = 8050) -> None:
    """Build and serve the dashboard.

    Args:
        results_dir: Root the workflow wrote into.
        host: Interface to bind.
        port: Port to bind.
    """
    build_app(results_dir).run(host=host, port=port)
