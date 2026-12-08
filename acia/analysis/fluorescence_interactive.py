"""Interactive (Plotly) twins of the fluorescence views.

The matplotlib figures of :mod:`acia.analysis.fluorescence` are what gets saved
and published. These draw the same numbers -- from the same compute functions --
for exploring: hovering tells which cell, when and how bright. Both take the same
``schedule=`` and ``style=``, so the interactive view and the paper figure match.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import pandas as pd

from acia.analysis.fluorescence import (
    _cell_rows,
    _cell_span,
    _condition_colors,
    _limits,
    _lineage_x_range,
    _time_factor,
    _time_range,
    _value_column,
    ancestor_trace,
    ancestors,
    class_edges,
    class_labels,
    class_shares,
    descendant_band,
    descendants,
    distribution_bins,
    frame_times,
    lineage_layout,
    population_median,
)
from acia.analysis.plot_style import (
    AXIS,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    SURFACE,
    PlotStyle,
    class_colors,
    fluorescence_at,
    plotly_colorscale,
    resolve_style,
    selection_color,
    selection_label,
    selection_name,
    warn_color_clashes,
)
from acia.analysis.schedule import add_schedule

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _figure(
    title: str, x_title: str, y_title: str, height: int, x_range: tuple[float, float]
) -> go.Figure:
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(
        title={
            "text": title,
            "x": 0.01,
            "xanchor": "left",
            "yref": "container",
            "y": 0.99,
            "yanchor": "top",
        },
        template="plotly_white",
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": INK_SECONDARY, "size": 12},
        margin={"l": 70, "r": 200, "t": 40, "b": 45},
        xaxis={
            "title": x_title,
            "range": list(x_range),
            "gridcolor": GRID,
            "linecolor": AXIS,
            "zeroline": False,
        },
        yaxis={
            "title": y_title,
            "gridcolor": GRID,
            "linecolor": AXIS,
            "zeroline": False,
        },
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": AXIS, "font": {"color": INK}},
        legend={"x": 1.02, "y": 1, "xanchor": "left", "yanchor": "top"},
    )
    return fig


def _finish(
    fig: go.Figure, schedule: Any, style: PlotStyle, time_unit: str, x_range
) -> go.Figure:
    return add_schedule(
        fig, schedule, style, time_unit=time_unit, x_range=tuple(x_range)
    )


def lineage_segments(
    fl: pd.DataFrame,
    tracklet_graph: nx.DiGraph,
    *,
    channel: str | None = None,
    time_unit: str = "h",
) -> dict[str, Any]:
    """Everything needed to draw a fluorescence lineage, as plain lists.

    Shared by the Plotly view and the explorer widget: ``points`` (x, y, value,
    tracklet, role per measured frame), ``connectors`` (mother -> daughter
    polylines and each cell's life line, with ``None`` breaks), ``collapsed``
    markers, the layout ``y`` and each cell's ``span`` (start, end) in
    ``time_unit``.
    """
    col = _value_column(fl, channel)
    f = _time_factor(fl, time_unit)
    g = tracklet_graph
    y = lineage_layout(g)
    rows = _cell_rows(fl, g)
    pts: dict[str, list] = {"x": [], "y": [], "value": [], "tracklet": [], "role": []}
    for n, r in rows.items():
        role = g.nodes[n].get("role", "")
        if role == "collapsed" or not len(r):
            continue
        t = r["time"].to_numpy(dtype=float) * f
        pts["x"] += t.tolist()
        pts["y"] += [y[n]] * len(t)
        pts["value"] += r[col].to_numpy(dtype=float).tolist()
        pts["tracklet"] += [n] * len(t)
        pts["role"] += [role] * len(t)
    span = {n: _cell_span(fl, g, n, rows) for n in g}
    cx: list = []
    cy: list = []
    for m, d in g.edges:
        if span[m] is not None and span[d] is not None:
            tm, td = span[m][1] * f, span[d][0] * f  # type: ignore[index]
            cx += [tm, tm, td, None]
            cy += [y[m], y[d], y[d], None]
    # a thin line over each cell's whole life, also where it has no measurement
    for n in g:
        if span[n] is not None and g.nodes[n].get("role") != "collapsed":
            cx += [span[n][0] * f, span[n][1] * f, None]  # type: ignore[index]
            cy += [y[n], y[n], None]
    collapsed = []
    for n, a in g.nodes(data=True):
        if a.get("role") == "collapsed":
            collapsed.append(
                {
                    "x": float(frame_times(fl, [a.get("start_frame", 0)])[0]) * f,
                    "y": y[n],
                    "n_hidden": int(a.get("n_hidden", 0)),
                    "tracklet": n,
                }
            )
    return {
        "points": pts,
        "connectors": {"x": cx, "y": cy},
        "collapsed": collapsed,
        "y": y,
        "span": {n: (sp[0] * f, sp[1] * f) for n, sp in span.items() if sp},
    }


def plot_fluorescence_lineage_interactive(
    fl: pd.DataFrame,
    tracklet_graph: nx.DiGraph,
    *,
    channel: str | None = None,
    schedule: Any = None,
    style: PlotStyle | None = None,
    highlight: Iterable[Any] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    time_unit: str = "h",
    title: str = "Lineage, coloured by fluorescence",
    **style_overrides: Any,
) -> go.Figure:
    """Plotly twin of :func:`~acia.analysis.fluorescence.plot_fluorescence_lineage`."""
    import plotly.graph_objects as go

    style = resolve_style(style, **style_overrides)
    col = _value_column(fl, channel)
    g = tracklet_graph
    seg = lineage_segments(fl, g, channel=channel, time_unit=time_unit)
    pts, y = seg["points"], seg["y"]
    if highlight is None:
        highlight = sorted(
            (n for n, a in g.nodes(data=True) if a.get("role") == "kept"),
            key=lambda n: g.nodes[n].get("slot", 0),
        )
    highlight = list(highlight)
    warn_color_clashes(
        style, _condition_colors(schedule, style), n_selections=len(highlight)
    )
    f = _time_factor(fl, time_unit)
    x_range = _lineage_x_range(fl, g, f)
    n_rows = (max(y.values()) + 1) if y else 1
    fig = _figure(
        title,
        f"time ({time_unit})",
        "",
        int(np.clip(140 + n_rows * 6, 380, 1600)),
        x_range,
    )
    fig.update_yaxes(visible=False, autorange="reversed")
    fig.update_layout(hovermode="closest", showlegend=False)

    for slot, cell in enumerate(highlight):
        if cell not in g:
            continue
        hx: list = []
        hy: list = []
        for n in ancestors(g, cell):
            if n in seg["span"]:
                a, b = seg["span"][n]
                if hx:
                    hx.append(a)
                    hy.append(hy[-1])
                hx += [a, b]
                hy += [y[n], y[n]]
        fig.add_trace(
            go.Scatter(
                x=hx,
                y=hy,
                mode="lines",
                hoverinfo="skip",
                line={"color": selection_color(style, slot), "width": 9},
                opacity=0.8,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=seg["connectors"]["x"],
            y=seg["connectors"]["y"],
            mode="lines",
            hoverinfo="skip",
            line={"color": INK_MUTED, "width": 1},
        )
    )
    lo, hi = _limits(np.asarray(pts["value"], dtype=float), vmin, vmax)
    stub = np.asarray(pts["role"]) == "stub"
    for sel, opacity in ((~stub, 1.0), (stub, 0.35)):
        if not sel.any():
            continue
        fig.add_trace(
            go.Scatter(
                x=np.asarray(pts["x"])[sel],
                y=np.asarray(pts["y"])[sel],
                mode="markers",
                customdata=np.asarray(pts["tracklet"])[sel],
                opacity=opacity,
                marker={
                    "symbol": "square",
                    "size": 4,
                    "color": np.asarray(pts["value"])[sel],
                    "colorscale": plotly_colorscale(style),
                    "cmin": lo,
                    "cmax": hi,
                    "showscale": opacity == 1.0,
                    "colorbar": {
                        "title": {"text": f"{col}<br>(a.u.)"},
                        "thickness": 10,
                        "len": 0.6,
                    },
                },
                hovertemplate=f"cell %{{customdata}}<br>%{{x:.2f}} {time_unit} · {col} %{{marker.color:.0f}}<extra></extra>",
            )
        )
    for c in seg["collapsed"]:
        n = c["n_hidden"]
        fig.add_annotation(
            x=c["x"],
            y=c["y"],
            text=f"▸ +{n} cell{'s' if n != 1 else ''}",
            showarrow=False,
            xanchor="left",
            font={"size": 10, "color": INK_SECONDARY},
        )
    for slot, cell in enumerate(highlight):
        if cell in y:
            fig.add_annotation(
                x=x_range[1],
                y=y[cell],
                text=selection_label(style, slot, cell),
                showarrow=False,
                xanchor="left",
                xshift=6,
                font={"color": INK},
            )
    return _finish(fig, schedule, style, time_unit, x_range)


def plot_selected_traces_interactive(
    fl: pd.DataFrame,
    tracklet_graph: nx.DiGraph,
    cells: Iterable[Any],
    *,
    mode: str = "ancestors",
    individual: bool = False,
    band: tuple[float, float] = (10, 90),
    reference: bool = True,
    channel: str | None = None,
    schedule: Any = None,
    style: PlotStyle | None = None,
    time_unit: str = "h",
    title: str | None = None,
    **style_overrides: Any,
) -> go.Figure:
    """Plotly twin of :func:`~acia.analysis.fluorescence.plot_selected_traces`."""
    import plotly.graph_objects as go

    if mode not in ("ancestors", "descendants"):
        raise ValueError(f"mode must be 'ancestors' or 'descendants'; got {mode!r}")
    style = resolve_style(style, **style_overrides)
    cells = list(cells)
    col = _value_column(fl, channel)
    f = _time_factor(fl, time_unit)
    x_range = _time_range(fl, f)
    warn_color_clashes(
        style, _condition_colors(schedule, style), n_selections=len(cells)
    )
    if title is None:
        title = (
            "Selected cells — the line from the founder to each cell"
            if mode == "ancestors"
            else f"Selected cells — descendants: median and {band[0]:g}–{band[1]:g} % band"
        )
    fig = _figure(title, f"time ({time_unit})", f"{col} (a.u.)", 360, x_range)
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    if reference:
        pm = population_median(fl, channel=channel)
        fig.add_trace(
            go.Scatter(
                x=pm["time"] * f,
                y=pm["median"],
                mode="lines",
                name="all cells (median)",
                line={"color": INK_MUTED, "width": 1.5, "dash": "dot"},
            )
        )
    rows = _cell_rows(fl, tracklet_graph) if individual else {}
    for slot, cell in enumerate(cells):
        color = selection_color(style, slot)
        name = (
            f"{selection_name(slot)} · cell {cell}"
            if slot < len(style.selection_colors)
            else f"cell {cell}"
        )
        if mode == "ancestors":
            tr = ancestor_trace(fl, tracklet_graph, cell, channel=channel)
            fig.add_trace(
                go.Scatter(
                    x=tr["time"] * f,
                    y=tr["value"],
                    mode="lines",
                    name=name,
                    customdata=tr["tracklet"],
                    line={"color": color, "width": 2},
                    hovertemplate=f"{name}: %{{y:.0f}} (cell %{{customdata}})<extra></extra>",
                )
            )
            continue
        if individual:
            for n in descendants(tracklet_graph, cell):
                if n in rows and len(rows[n]):
                    fig.add_trace(
                        go.Scatter(
                            x=rows[n]["time"] * f,
                            y=rows[n][col],
                            mode="lines",
                            opacity=0.35,
                            line={"color": color, "width": 0.8},
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
        bd = descendant_band(fl, tracklet_graph, cell, channel=channel, band=band)
        fig.add_trace(
            go.Scatter(
                x=bd["time"] * f,
                y=bd["lo"],
                mode="lines",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bd["time"] * f,
                y=bd["hi"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=_rgba(color, 0.18),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bd["time"] * f,
                y=bd["median"],
                mode="lines",
                name=f"{name} descendants",
                customdata=bd["n"],
                line={"color": color, "width": 2},
                hovertemplate=f"{name}: median %{{y:.0f}} · %{{customdata}} cells<extra></extra>",
            )
        )
    return _finish(fig, schedule, style, time_unit, x_range)


def _rgba(color: str, alpha: float) -> str:
    from matplotlib.colors import to_rgb

    r, g, b = (round(v * 255) for v in to_rgb(color))
    return f"rgba({r},{g},{b},{alpha})"


def plot_class_shares_interactive(
    fl: pd.DataFrame,
    *,
    bin: Any = None,
    classes: int = 5,
    edges: str | Sequence[float] = "width",
    percentile_range: tuple[float, float] = (1, 99),
    channel: str | None = None,
    schedule: Any = None,
    style: PlotStyle | None = None,
    time_unit: str = "h",
    title: str | None = None,
    **style_overrides: Any,
) -> go.Figure:
    """Plotly twin of :func:`~acia.analysis.fluorescence.plot_class_shares`."""
    import plotly.graph_objects as go

    style = resolve_style(style, **style_overrides)
    col = _value_column(fl, channel)
    e = class_edges(
        fl, classes, edges, channel=channel, percentile_range=percentile_range
    )
    shares = class_shares(fl, bin, e, channel=channel)
    k = len(e) + 1
    colors = class_colors(style, k)
    labels = class_labels(e)
    f = _time_factor(fl, time_unit)
    x_range = _time_range(fl, f)
    warn_color_clashes(style, _condition_colors(schedule, style), n_selections=0)
    width = shares.attrs["bin"] * f
    fig = _figure(
        title
        or f"Share of cells per {col} class, {shares.attrs['bin']:g}-{fl.attrs['time_unit']} bins",
        f"time ({time_unit})",
        "share of cells",
        340,
        x_range,
    )
    fig.update_layout(
        barmode="stack",
        bargap=0,
        legend_title_text=f"{col} class",
        legend_traceorder="reversed",
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    for j in range(k):
        fig.add_trace(
            go.Bar(
                x=shares["center"] * f,
                y=shares[f"class_{j + 1}"],
                width=width * (0.88 if len(shares) <= 40 else 1.0),
                name=f"{j + 1}: {labels[j]}",
                marker={"color": colors[j], "line": {"width": 0}},
                customdata=shares["n"],
                hovertemplate=f"class {j + 1} ({labels[j]})<br>%{{x:.2f}} {time_unit} · %{{y:.0%}} "
                "of the measurements · %{customdata} cells<extra></extra>",
            )
        )
    fig.layout.meta = {"class_edges": list(map(float, e))}
    return _finish(fig, schedule, style, time_unit, x_range)


def plot_fluorescence_distribution_interactive(
    fl: pd.DataFrame,
    *,
    bin: Any = None,
    kind: str = "violin",
    min_n: int = 10,
    channel: str | None = None,
    schedule: Any = None,
    style: PlotStyle | None = None,
    time_unit: str = "h",
    title: str | None = None,
    **style_overrides: Any,
) -> go.Figure:
    """Plotly twin of :func:`~acia.analysis.fluorescence.plot_fluorescence_distribution`."""
    import plotly.graph_objects as go

    if kind not in ("violin", "box", "both"):
        raise ValueError(f"kind must be 'violin', 'box' or 'both'; got {kind!r}")
    style = resolve_style(style, **style_overrides)
    col = _value_column(fl, channel)
    bins = distribution_bins(fl, bin, channel=channel, min_n=min_n)
    f = _time_factor(fl, time_unit)
    x_range = _time_range(fl, f)
    warn_color_clashes(style, _condition_colors(schedule, style), n_selections=0)
    width = bins.attrs["bin"] * f
    xs, ys = [], []
    for _, r in bins.iterrows():
        xs += [r["center"] * f] * len(r["values"])
        ys += list(r["values"])
    fig = _figure(
        title
        or f"{col} distribution, {bins.attrs['bin']:g}-{fl.attrs['time_unit']} bins",
        f"time ({time_unit})",
        f"{col} (a.u.)",
        360,
        x_range,
    )
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(showlegend=False)
    fill, edge = fluorescence_at(style, 0.4), fluorescence_at(style, 0.85)
    if kind == "box":
        fig.add_trace(
            go.Box(
                x=xs,
                y=ys,
                width=width * 0.6,
                boxpoints=False,
                fillcolor=fill,
                line={"color": edge, "width": 1},
                name="all cells",
            )
        )
    else:
        fig.add_trace(
            go.Violin(
                x=xs,
                y=ys,
                width=width * 0.9,
                spanmode="hard",
                points=False,
                fillcolor=fill,
                line={"color": edge, "width": 1},
                name="all cells",
                hoveron="violins",
                box={
                    "visible": kind == "both",
                    "width": 0.3,
                    "fillcolor": SURFACE,
                    "line": {"color": edge},
                },
            )
        )
    return _finish(fig, schedule, style, time_unit, x_range)
