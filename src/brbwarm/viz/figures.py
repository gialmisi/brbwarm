"""Plotly figures over plain arrays.

Nothing here knows where its data came from or what will display it. Callers
pass labelled arrays and get a figure back.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# The three coordinate planes of a three-objective space, as index pairs.
OBJECTIVE_PLANES = ((0, 1), (0, 2), (1, 2))

# Default objective names.
OBJECTIVE_NAMES = ("f_1", "f_2", "f_3")

# Colour cycle, chosen to stay distinguishable in both light and dark themes.
PALETTE = ("#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2", "#72B7B2")


@dataclass(frozen=True)
class Series:
    """One labelled set of points to draw.

    Attributes:
        label: Name shown in the legend.
        points: Objective vectors of shape ``(n_points, 3)``.
        colour: Any Plotly colour. Assigned from :data:`PALETTE` when omitted.
    """

    label: str
    points: np.ndarray
    colour: str | None = None


def palette_colour(index: int) -> str:
    """Return a stable colour for the *index*-th series."""
    return PALETTE[index % len(PALETTE)]


def empty_figure(message: str) -> go.Figure:
    """Return a figure that displays *message* instead of axes.

    Args:
        message: What to say in place of a plot.

    Returns:
        A figure carrying only the message.
    """
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False, font={"size": 14})
    figure.update_layout(
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    return figure


def bounds_for(
    series: Sequence[Series],
    front: np.ndarray | None = None,
    quantile: float = 0.995,
    margin: float = 0.04,
) -> list[tuple[float, float]]:
    """Return per-objective limits covering *series*, clipped at a quantile.

    A scattered population can sit several times further out than anything of
    interest, and letting those few points set the scale squeezes everything
    worth seeing into a corner. The front's own extent is always included.

    Args:
        series: The sets of points to cover.
        front: A front to keep inside the limits.
        quantile: Upper quantile of observed values to keep in view.
        margin: Fraction of each span to add as padding.

    Returns:
        One ``(low, high)`` pair per objective, or empty if there are no points.

    Raises:
        ValueError: If *quantile* is not in ``[0.5, 1]``.
    """
    if not 0.5 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0.5, 1], got {quantile}.")

    blocks = [np.asarray(item.points, dtype=float) for item in series if len(item.points)]
    if not blocks:
        return []

    stacked = np.vstack(blocks)
    low = np.quantile(stacked, 1.0 - quantile, axis=0)
    high = np.quantile(stacked, quantile, axis=0)
    if front is not None:
        reference = np.asarray(front, dtype=float)
        low = np.minimum(low, reference.min(axis=0))
        high = np.maximum(high, reference.max(axis=0))

    span = np.where(high > low, high - low, 1.0)
    return [
        (float(lo - margin * width), float(hi + margin * width))
        for lo, hi, width in zip(low, high, span, strict=True)
    ]


def objective_planes(
    series: Sequence[Series],
    front: np.ndarray | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
    title: str = "Objective space",
    names: Sequence[str] = OBJECTIVE_NAMES,
) -> go.Figure:
    """Draw the populations on each of the three objective planes.

    Args:
        series: The sets of points to draw.
        front: A front to overlay, or ``None`` to omit it.
        bounds: Fixed axis limits per objective. Computed from the data when
            omitted; pass the same value across redraws to keep axes still.
        title: Figure title.
        names: Objective names for the axes.

    Returns:
        Three panels, one per plane.
    """
    if not series:
        return empty_figure("Nothing to draw.")

    limits = list(bounds) if bounds is not None else bounds_for(series, front)
    figure = make_subplots(
        rows=1,
        cols=len(OBJECTIVE_PLANES),
        horizontal_spacing=0.07,
        subplot_titles=[f"{names[a]} vs {names[b]}" for a, b in OBJECTIVE_PLANES],
    )

    for column, (a, b) in enumerate(OBJECTIVE_PLANES, start=1):
        if front is not None:
            figure.add_trace(
                go.Scatter(
                    x=front[:, a],
                    y=front[:, b],
                    mode="lines",
                    name="analytic front",
                    legendgroup="front",
                    showlegend=column == 1,
                    line={"color": "#333333", "width": 2},
                ),
                row=1,
                col=column,
            )
        for index, item in enumerate(series):
            points = np.asarray(item.points, dtype=float)
            figure.add_trace(
                go.Scatter(
                    x=points[:, a],
                    y=points[:, b],
                    mode="markers",
                    name=item.label,
                    legendgroup=item.label,
                    # One legend entry per series, not one per panel.
                    showlegend=column == 1,
                    marker={
                        "size": 5,
                        "opacity": 0.7,
                        "color": item.colour or palette_colour(index),
                    },
                ),
                row=1,
                col=column,
            )
        figure.update_xaxes(
            title_text=names[a], range=list(limits[a]) if limits else None, row=1, col=column
        )
        figure.update_yaxes(
            title_text=names[b], range=list(limits[b]) if limits else None, row=1, col=column
        )

    figure.update_layout(
        title=title,
        margin={"l": 50, "r": 20, "t": 80, "b": 50},
        legend={"orientation": "h", "y": -0.18},
        uirevision="objective-space",
    )
    return figure


def objective_cloud(
    series: Sequence[Series],
    front: np.ndarray | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
    title: str = "Objective space",
    names: Sequence[str] = OBJECTIVE_NAMES,
) -> go.Figure:
    """Draw the populations as a rotatable three-dimensional cloud.

    Args:
        series: The sets of points to draw.
        front: A front to overlay, or ``None`` to omit it.
        bounds: Fixed axis limits per objective.
        title: Figure title.
        names: Objective names for the axes.

    Returns:
        A three-dimensional scatter.
    """
    if not series:
        return empty_figure("Nothing to draw.")

    limits = list(bounds) if bounds is not None else bounds_for(series, front)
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
    for index, item in enumerate(series):
        points = np.asarray(item.points, dtype=float)
        figure.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                name=item.label,
                marker={
                    "size": 4,
                    "opacity": 0.75,
                    "color": item.colour or palette_colour(index),
                },
            )
        )

    figure.update_layout(
        title=title,
        scene={
            "xaxis": {"title": names[0], "range": list(limits[0]) if limits else None},
            "yaxis": {"title": names[1], "range": list(limits[1]) if limits else None},
            "zaxis": {"title": names[2], "range": list(limits[2]) if limits else None},
            "aspectmode": "cube",
        },
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h", "y": -0.05},
        uirevision="objective-space-3d",
    )
    return figure


def trajectories(
    series: Sequence[tuple[str, Sequence[float]]],
    xlabel: str = "generation",
    ylabel: str = "IGD",
    title: str = "Convergence",
    log: bool = True,
    colours: Sequence[str] | None = None,
) -> go.Figure:
    """Draw one line per labelled trajectory.

    Args:
        series: ``(label, values)`` pairs, the values indexed from one.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        title: Figure title.
        log: Whether to use a logarithmic y-axis. IGD spans orders of magnitude,
            and a linear axis flattens every converged run onto one line.
        colours: One colour per series. Assigned from the palette when omitted.

    Returns:
        A line figure, or a message when nothing has a trajectory.
    """
    drawable = [(label, list(values)) for label, values in series if len(values)]
    if not drawable:
        return empty_figure("No trajectories to draw.")

    figure = go.Figure()
    for index, (label, values) in enumerate(drawable):
        colour = colours[index] if colours is not None else palette_colour(index)
        figure.add_trace(
            go.Scatter(
                x=list(range(1, len(values) + 1)),
                y=values,
                mode="lines",
                name=label,
                line={"color": colour, "width": 2},
            )
        )
    figure.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        yaxis_type="log" if log else "linear",
        margin={"l": 60, "r": 20, "t": 40, "b": 50},
        legend={"orientation": "h", "y": -0.2},
    )
    return figure
