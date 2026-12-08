"""Per-cell fluorescence over the lineage, and its distribution over time.

The pipeline is: measure once (:func:`cell_fluorescence`, one row per tracked cell
per imaged frame), compute the views' numbers (:func:`ancestor_trace`,
:func:`descendant_band`, :func:`class_shares`, :func:`distribution_bins`), then
draw them. Every view exists twice, from the same numbers:

* matplotlib -- the paper figures here (:func:`plot_fluorescence_lineage`,
  :func:`plot_selected_traces`, :func:`plot_class_shares`,
  :func:`plot_fluorescence_distribution`);
* Plotly -- the interactive twins in
  :mod:`acia.analysis.fluorescence_interactive`.

Everything is plain Python and needs no notebook or widget; the
:class:`~acia.notebook.FluorescenceExplorer` widget only helps to *find* cell ids
(``explorer.selected``) and tune a :class:`~acia.analysis.plot_style.PlotStyle`
(``explorer.style``), both of which can be written by hand instead.

Counting rule for the population views (class shares, distributions, and the
descendant band): every cell alive in a frame counts once -- a cross-section of
the population at that time.

Fluorescence is the per-cell median (by default) of the raw channel inside the
cell outline; no background is subtracted yet (``background=None``, recorded in
the table's ``attrs``), so a later background method only changes the
measurement, not the views.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

import networkx as nx
import numpy as np
import pandas as pd

from acia.analysis.plot_style import (
    INK,
    INK_MUTED,
    INK_SECONDARY,
    SURFACE,
    PlotStyle,
    class_colors,
    figure_size,
    fluorescence_at,
    fluorescence_cmap,
    rc_params,
    resolve_style,
    selection_color,
    selection_label,
    selection_name,
    warn_color_clashes,
)
from acia.analysis.schedule import as_schedule, draw_schedule

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from acia.base import ImageSequenceSource, Overlay

#: Columns of a fluorescence table that are not measurements.
META_COLUMNS = ("tracklet", "frame", "time")


# =================================================================================
# measurement
# =================================================================================


def cell_fluorescence(
    tracked_overlay: Overlay,
    source: ImageSequenceSource,
    channels: Sequence[int | str] | None = None,
    channel_names: Sequence[str] | None = None,
    *,
    summarize_operator: Callable[[np.ndarray], float] = np.median,
    background: None = None,
) -> pd.DataFrame:
    """Fluorescence of every tracked cell in every imaged frame.

    Measures on the **tracked** overlay, so each value is keyed by the stable
    tracklet label (tracking renumbers detection ids, so values measured before
    tracking cannot be joined to the lineage).

    Args:
        tracked_overlay: the tracking result's overlay; each contour's
            ``label`` is its tracklet.
        source: the time-calibrated image sequence the overlay was made on.
        channels: channel names (``["GFP"]``, matched case-insensitively) or
            0-based indices to measure. ``None``: every channel the source has
            data for (:func:`acia.base.acquired_channels`).
        channel_names: one column name per channel (default: the source's own
            channel names, ``ch0``, ``ch1``, ... if it has none).
        summarize_operator: per-cell summary of the pixel values (default
            median, robust against bright specks).
        background: background subtraction method. Only ``None`` (no
            subtraction) is implemented; reserved for a later method.

    Returns:
        One row per (tracklet, imaged frame): ``tracklet``, ``frame``, ``time``
        (from ``source.timepoints``, in the source's time unit, recorded in
        ``attrs["time_unit"]``) and one column per channel. A frame where a
        channel was not imaged gets ``NaN`` for it; frames where none of the
        requested channels was imaged are dropped, never imputed.
        ``attrs["channels"]`` lists the value columns, ``attrs["background"]`` the
        method used.

    Raises:
        ValueError: the source has no time calibration, or an unknown channel.
        NotImplementedError: a ``background`` method is requested.
    """
    from acia.analysis import FluorescenceEx
    from acia.base import Overlay, channels_present

    if background is not None:
        raise NotImplementedError(
            "background subtraction is not implemented yet; use background=None"
        )
    timepoints = source.timepoints
    if timepoints is None:
        raise ValueError("cell_fluorescence needs a time-calibrated source")
    if channels is not None and not len(channels):
        raise ValueError("give at least one channel to measure")
    if (
        channels is not None
        and channel_names is not None
        and len(channel_names) != len(channels)
    ):
        raise ValueError("channel_names must have one name per channel")
    # the same channel resolution as FluorescenceEx (names, acquired channels)
    channels, names = FluorescenceEx(channels, channel_names).resolve(source)
    t = np.asarray(timepoints.magnitude, dtype=float)

    by_frame: dict[int, list] = {}
    for cont in tracked_overlay:
        by_frame.setdefault(int(cont.frame), []).append(cont)

    parts = []
    beyond = [f for f in by_frame if f >= len(t)]
    if beyond:
        raise ValueError(
            f"the overlay has frames up to {max(beyond)} but the source only "
            f"{len(t)} timepoints -- overlay and source do not belong together"
        )
    for frame in sorted(by_frame):
        present = channels_present(source, frame)
        measured = [
            i for i, c in enumerate(channels) if c >= len(present) or present[c]
        ]
        if not measured:
            continue
        conts = by_frame[frame]
        values = FluorescenceEx.extract_fluorescence(
            Overlay(conts),
            source.get_frame(frame),
            [channels[i] for i in measured],
            [names[i] for i in measured],
            summarize_operator,
        )
        label_of = {c.id: c.label for c in conts}
        part = pd.DataFrame(
            {
                "tracklet": [label_of[i] for i in values.index],
                "frame": frame,
                "time": t[frame],
            }
        )
        for name in names:
            part[name] = (
                values[name].to_numpy(dtype=float) if name in values else np.nan
            )
        parts.append(part)

    columns = [*META_COLUMNS, *names]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    df = (
        df[columns]
        .sort_values(["tracklet", "frame"], kind="stable")
        .reset_index(drop=True)
    )
    df.attrs["time_unit"] = str(timepoints.units)
    df.attrs["channels"] = names
    df.attrs["background"] = None
    return df


def _value_column(fl: pd.DataFrame, channel: str | None) -> str:
    if channel is not None:
        if channel not in fl.columns:
            raise KeyError(
                f"no fluorescence column {channel!r}; have {value_columns(fl)}"
            )
        return channel
    cols = value_columns(fl)
    if not cols:
        raise ValueError("the fluorescence table has no value column")
    return cols[0]


def value_columns(fl: pd.DataFrame) -> list[str]:
    """The measurement columns of a fluorescence table."""
    names = fl.attrs.get("channels")
    if names:
        return [c for c in names if c in fl.columns]
    return [c for c in fl.columns if c not in META_COLUMNS]


def _time_factor(fl: pd.DataFrame, time_unit: str) -> float:
    from acia import Q_

    unit = fl.attrs.get("time_unit")
    if unit is None:
        raise ValueError("fluorescence table has no attrs['time_unit']")
    return float(Q_(1.0, unit).to(time_unit).magnitude)


def _quantity_in(value: Any, unit: str, default_unit: str) -> float:
    """``"15 min"``, a pint quantity, or a bare number (in ``default_unit``) -> ``unit``."""
    from acia import Q_

    if isinstance(value, str):
        q = Q_(value)
    elif hasattr(value, "to") and hasattr(value, "magnitude"):
        q = value
    else:
        q = Q_(float(value), default_unit)
    return float(q.to(unit).magnitude)


def frame_interval(fl: pd.DataFrame) -> float:
    """The imaging interval in the table's time unit (median step between timepoints)."""
    times = np.unique(fl["time"].to_numpy(dtype=float))
    if len(times) < 2:
        raise ValueError("need at least two timepoints to know the imaging interval")
    return float(np.median(np.diff(times)))


def bin_width(fl: pd.DataFrame, bin: Any, default: Any = "15 min") -> float:
    """A time-bin width in the table's time unit, checked against the imaging interval.

    Args:
        bin: ``"15 min"``, a pint quantity, or a number in the table's unit.
            ``None``: ``default`` rounded up to a whole number of imaging
            intervals (so a 10-min movie gets 20-min bins for a 15-min default).
        default: the width ``None`` stands for.

    Raises:
        ValueError: the width is not a whole multiple of the imaging interval
            (bins would hold different numbers of timepoints).
    """
    unit = fl.attrs.get("time_unit", "min")
    step = frame_interval(fl)
    if bin is None:
        wanted = _quantity_in(default, unit, unit)
        return step * max(1, math.ceil(wanted / step - 1e-9))
    width = _quantity_in(bin, unit, unit)
    ratio = width / step
    if width <= 0 or abs(ratio - round(ratio)) > 1e-6 or round(ratio) < 1:
        raise ValueError(
            f"bin width {width:g} {unit} is not a whole multiple of the imaging interval "
            f"({step:g} {unit})"
        )
    return width


def _step(fl: pd.DataFrame) -> float:
    """The imaging interval, or 1 (table unit) when the table has a single timepoint."""
    return frame_interval(fl) if fl["time"].nunique() > 1 else 1.0


def frame_times(fl: pd.DataFrame, frames: Any) -> np.ndarray:
    """Time (table unit) of any frame, including frames without a measurement.

    Interpolated between the measured frames and extrapolated with the imaging
    interval beyond them -- for drawing cells and divisions that fall between
    fluorescence timepoints.
    """
    known = fl[["frame", "time"]].drop_duplicates("frame").sort_values("frame")
    fr = known["frame"].to_numpy(dtype=float)
    tm = known["time"].to_numpy(dtype=float)
    x = np.asarray(frames, dtype=float)
    if not len(fr):
        return np.full(x.shape, np.nan)
    step_per_frame = (tm[-1] - tm[0]) / (fr[-1] - fr[0]) if len(fr) > 1 else _step(fl)
    out = np.interp(x, fr, tm)
    out = np.where(x < fr[0], tm[0] - (fr[0] - x) * step_per_frame, out)
    return np.asarray(
        np.where(x > fr[-1], tm[-1] + (x - fr[-1]) * step_per_frame, out), dtype=float
    )


def _cell_span(
    fl: pd.DataFrame, graph: nx.DiGraph, n: Any, rows: dict[Any, pd.DataFrame]
) -> tuple[float, float] | None:
    """(start, end) time of a cell in the table unit: its frames, else its rows.

    The end is the end of the last frame's interval, so a mother ends where her
    daughters begin.
    """
    a = graph.nodes[n]
    s, e = a.get("start_frame"), a.get("end_frame")
    if s is not None and e is not None and len(fl):
        t0, t1 = frame_times(fl, [s, e + 1])  # ends where the next frame begins
        return float(t0), float(t1)
    r = rows.get(n)
    if r is None or not len(r):
        return None
    t = r["time"].to_numpy(dtype=float)
    return float(t[0]), float(t[-1]) + _step(fl)


def _lineage_x_range(
    fl: pd.DataFrame, graph: nx.DiGraph, f: float
) -> tuple[float, float]:
    """x-limits of a lineage: the whole movie, or the window of a cropped lineage."""
    if graph.graph.get("pruned", {}).get("time_window") is None:
        return _time_range(fl, f)
    rows = _cell_rows(fl, graph)
    spans = [sp for n in graph for sp in [_cell_span(fl, graph, n, rows)] if sp]
    if not spans:
        return _time_range(fl, f)
    return min(a for a, _ in spans) * f, max(b for _, b in spans) * f


# =================================================================================
# lineage helpers (work on full and pruned tracklet graphs alike)
# =================================================================================


def _children(graph: nx.DiGraph, n: Any) -> list:
    return sorted(
        graph.successors(n),
        key=lambda c: (graph.nodes[c].get("start_frame", 0), str(c)),
    )


def _roots(graph: nx.DiGraph) -> list:
    return sorted(
        (n for n in graph.nodes if graph.in_degree(n) == 0),
        key=lambda n: (graph.nodes[n].get("start_frame", 0), str(n)),
    )


def ancestors(graph: nx.DiGraph, cell: Any) -> list:
    """``cell`` and its ancestors, founder first."""
    if cell not in graph:
        raise KeyError(f"cell {cell!r} is not in the lineage")
    path = [cell]
    seen = {cell}
    while True:
        preds = list(graph.predecessors(path[-1]))
        if not preds or preds[0] in seen:
            break
        path.append(preds[0])
        seen.add(preds[0])
    return path[::-1]


def descendants(graph: nx.DiGraph, cell: Any, generations: int | None = None) -> list:
    """``cell`` and its descendants (breadth-first), up to ``generations`` deep."""
    if cell not in graph:
        raise KeyError(f"cell {cell!r} is not in the lineage")
    out, frontier, depth = [cell], [cell], 0
    seen = {cell}
    while frontier and (generations is None or depth < generations):
        nxt = [c for n in frontier for c in _children(graph, n) if c not in seen]
        seen.update(nxt)
        out += nxt
        frontier, depth = nxt, depth + 1
    return out


def lineage_layout(graph: nx.DiGraph, founder_gap: float = 1.5) -> dict[Any, float]:
    """Vertical position of every cell: leaves in depth-first order, mothers centred.

    Founder trees are separated by ``founder_gap`` rows. Recomputed for whatever
    graph is passed, so a pruned lineage is laid out compactly.
    """
    y: dict[Any, float] = {}
    counter = 0.0
    for root in _roots(graph):
        stack: list[tuple[Any, bool]] = [(root, False)]
        while stack:
            n, done = stack.pop()
            kids = _children(graph, n)
            if done or not kids:
                if kids:
                    y[n] = float(np.mean([y[k] for k in kids]))
                else:
                    y[n] = counter
                    counter += 1
                continue
            stack.append((n, True))
            stack.extend((k, False) for k in reversed(kids))
        counter += founder_gap - 1
    return y


def _cell_rows(fl: pd.DataFrame, graph: nx.DiGraph) -> dict[Any, pd.DataFrame]:
    """The table rows of every cell in ``graph``, limited to its (possibly clipped) frames."""
    groups = dict(tuple(fl.groupby("tracklet", sort=False)))
    out = {}
    for n, attrs in graph.nodes(data=True):
        key = attrs.get("tracklet", n)
        rows = groups.get(key)
        if rows is None:
            continue
        lo, hi = attrs.get("start_frame"), attrs.get("end_frame")
        if lo is not None and hi is not None:
            rows = rows[(rows["frame"] >= lo) & (rows["frame"] <= hi)]
        out[n] = rows
    return out


# =================================================================================
# the views' numbers
# =================================================================================


def ancestor_trace(
    fl: pd.DataFrame, graph: nx.DiGraph, cell: Any, *, channel: str | None = None
) -> pd.DataFrame:
    """Fluorescence along the line from the founder to ``cell``, continuous across divisions.

    Returns:
        Columns ``time`` (table unit), ``value`` and ``tracklet`` (whose life
        each point belongs to), in time order.
    """
    col = _value_column(fl, channel)
    rows = _cell_rows(fl, graph)
    parts = [
        rows[n][["time", col, "tracklet"]].rename(columns={col: "value"})
        for n in ancestors(graph, cell)
        if n in rows
    ]
    out = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["time", "value", "tracklet"])
    )
    return out.sort_values("time", kind="stable").reset_index(drop=True)


def descendant_band(
    fl: pd.DataFrame,
    graph: nx.DiGraph,
    cell: Any,
    *,
    channel: str | None = None,
    band: tuple[float, float] = (10, 90),
) -> pd.DataFrame:
    """The descendants of ``cell`` alive at each time: median and a percentile band.

    Every descendant alive at a timepoint counts once. The band alone can hide
    an on/off split (the median then jumps between the groups); draw the
    individual cells too (``plot_selected_traces(..., individual=True)``) to check.

    Returns:
        Columns ``time``, ``median``, ``lo``, ``hi`` (the ``band`` percentiles) and
        ``n`` (cells alive).
    """
    col = _value_column(fl, channel)
    rows = _cell_rows(fl, graph)
    parts = [rows[n][["time", col]] for n in descendants(graph, cell) if n in rows]
    if not parts:
        return pd.DataFrame(columns=["time", "median", "lo", "hi", "n"])
    data = pd.concat(parts, ignore_index=True).dropna()
    g = data.groupby("time")[col]
    out = pd.DataFrame(
        {
            "median": g.median(),
            "lo": g.quantile(band[0] / 100),
            "hi": g.quantile(band[1] / 100),
            "n": g.size(),
        }
    )
    return out.rename_axis("time").reset_index()


def population_median(fl: pd.DataFrame, *, channel: str | None = None) -> pd.DataFrame:
    """Median over every cell alive at each time (``time``, ``median``, ``n``)."""
    col = _value_column(fl, channel)
    g = fl.dropna(subset=[col]).groupby("time")[col]
    return (
        pd.DataFrame({"median": g.median(), "n": g.size()})
        .rename_axis("time")
        .reset_index()
    )


def class_edges(
    fl: pd.DataFrame,
    classes: int = 5,
    edges: str | Sequence[float] | np.ndarray = "width",
    *,
    channel: str | None = None,
    percentile_range: tuple[float, float] = (1, 99),
) -> np.ndarray:
    """The inner boundaries between fluorescence classes (``classes - 1`` values).

    Edges are global over the whole table, never per time bin, so every bin is
    sorted into the same classes. Record them (they are plain numbers) to plot
    another run on the same classes.

    Args:
        classes: number of classes.
        edges: ``"width"`` -- equal width between the ``percentile_range``
            percentiles (default; classes keep a fixed meaning); ``"quantile"`` --
            equal counts over all data; or an explicit increasing sequence of
            inner edges (then ``classes`` is ignored).
    """
    if not isinstance(edges, str):
        arr = np.asarray(edges, dtype=float)
        if arr.ndim != 1 or len(arr) < 1 or np.any(np.diff(arr) <= 0):
            raise ValueError(
                "explicit class edges must be a strictly increasing 1-d sequence"
            )
        return arr
    if classes < 2:
        raise ValueError("need at least two classes")
    values = fl[_value_column(fl, channel)].dropna().to_numpy(dtype=float)
    if not len(values):
        raise ValueError("no fluorescence values to derive class edges from")
    if edges == "width":
        lo, hi = np.percentile(values, percentile_range)
        out = lo + (hi - lo) * np.arange(1, classes) / classes
    elif edges == "quantile":
        out = np.percentile(values, 100 * np.arange(1, classes) / classes)
    else:
        raise ValueError(
            f"edges must be 'width', 'quantile' or a sequence; got {edges!r}"
        )
    unique = np.unique(out)
    if len(unique) < len(out):
        # tied values (e.g. a population at one level): equal edges would make
        # empty classes, so they merge and fewer classes remain
        warnings.warn(
            f"the {edges!r} class edges coincide on these values; using "
            f"{len(unique) + 1} classes instead of {classes}",
            UserWarning,
            stacklevel=2,
        )
    return np.asarray(unique, dtype=float)


def _bin_index(fl: pd.DataFrame, width: float) -> np.ndarray:
    # bins aligned to the movie start; tiny epsilon so a timepoint exactly on an
    # edge lands in the bin it opens despite float noise
    return np.asarray(
        np.floor(fl["time"].to_numpy(dtype=float) / width + 1e-9), dtype=int
    )


def class_shares(
    fl: pd.DataFrame,
    bin: Any = None,
    edges: Sequence[float] | np.ndarray | None = None,
    *,
    channel: str | None = None,
    classes: int = 5,
) -> pd.DataFrame:
    """Share of cells per fluorescence class in each time bin.

    Args:
        bin: bin width (``"15 min"``, a quantity, or a number in the table unit);
            must be a whole multiple of the imaging interval. ``None``: 15 min
            rounded up to the imaging interval.
        edges: inner class edges (see :func:`class_edges`); derived with the
            defaults when ``None``.

    Returns:
        One row per bin: ``start``, ``center`` (table unit), ``n`` (cells seen
        in the bin), ``n_obs`` (measurements: a cell counts once per frame) and
        ``class_1`` ... ``class_k`` fractions of the measurements (summing to
        1). ``attrs["edges"]`` holds the edges used, ``attrs["bin"]`` the width.
    """
    col = _value_column(fl, channel)
    width = bin_width(fl, bin, "15 min")
    e = class_edges(fl, classes, "width" if edges is None else edges, channel=channel)
    data = fl.dropna(subset=[col])
    k = len(e) + 1
    cls = np.searchsorted(e, data[col].to_numpy(dtype=float), side="right")
    b = _bin_index(data, width)
    counts = pd.crosstab(b, cls).reindex(columns=range(k), fill_value=0)
    n_obs = counts.sum(axis=1)
    out = counts.div(n_obs, axis=0)
    out.columns = [f"class_{j + 1}" for j in range(k)]
    out.insert(0, "n_obs", n_obs)
    out.insert(0, "n", data.groupby(b)["tracklet"].nunique().reindex(out.index))
    out.insert(0, "center", (out.index.to_numpy() + 0.5) * width)
    out.insert(0, "start", out.index.to_numpy() * width)
    out = out.reset_index(drop=True)
    out.attrs["edges"] = list(map(float, e))
    out.attrs["bin"] = width
    out.attrs["time_unit"] = fl.attrs.get("time_unit")
    return out


def class_labels(edges: Sequence[float] | np.ndarray) -> list[str]:
    """Human-readable range of every class, low to high."""
    e = [f"{v:.4g}" for v in edges]
    k = len(e) + 1
    return [
        f"< {e[0]}" if j == 0 else f"≥ {e[-1]}" if j == k - 1 else f"{e[j - 1]}–{e[j]}"
        for j in range(k)
    ]


def distribution_bins(
    fl: pd.DataFrame,
    bin: Any = None,
    *,
    channel: str | None = None,
    min_n: int = 10,
) -> pd.DataFrame:
    """The fluorescence values of every time bin, for violins or boxes.

    Args:
        bin: bin width; ``None``: 60 min rounded up to the imaging interval.
        min_n: bins with fewer *cells* stay blank.

    Returns:
        One row per bin: ``start``, ``center`` (table unit), ``n`` (cells seen
        in the bin) and ``values`` (every measurement of the bin, a cell once per
        frame; empty when the bin has fewer than ``min_n`` cells -- such bins
        are left blank, not drawn from too few cells).
    """
    col = _value_column(fl, channel)
    width = bin_width(fl, bin, "60 min")
    data = fl.dropna(subset=[col])
    b = _bin_index(data, width)
    rows = []
    for idx, part in data.groupby(b):
        v = part[col].to_numpy(dtype=float)
        n = int(part["tracklet"].nunique())
        rows.append(
            {
                "start": idx * width,
                "center": (idx + 0.5) * width,
                "n": n,
                "values": v if n >= min_n else np.array([], dtype=float),
            }
        )
    out = pd.DataFrame(rows, columns=["start", "center", "n", "values"])
    out.attrs["bin"] = width
    out.attrs["min_n"] = min_n
    out.attrs["time_unit"] = fl.attrs.get("time_unit")
    return out


# =================================================================================
# matplotlib (paper figures)
# =================================================================================


def _new_axes(
    ax: Axes | None,
    style: PlotStyle,
    height_ratio: float = 0.62,
    height: float | None = None,
):
    import matplotlib.pyplot as plt

    if ax is not None:
        return cast("Figure", ax.figure), ax
    w, h = figure_size(style, height_ratio)
    if height is not None and isinstance(style.size, str):
        h = height
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def _finish(
    fig: Figure,
    ax: Axes,
    schedule: Any,
    style: PlotStyle,
    time_unit: str,
    own_fig: bool,
) -> None:
    """Lay out, then add the condition bars above the axes and make room for them."""
    if own_fig:
        fig.tight_layout()
    strip = draw_schedule(ax, schedule, style, time_unit=time_unit)
    if strip is not None and own_fig:
        # the bars sit above the axes; shrink the axes until they fit the figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        bbox = strip.get_tightbbox(renderer)
        top = bbox.y1 / fig.bbox.height if bbox is not None else 0.0
        if top > 0.99:
            pos = ax.get_position()
            over = top - 0.99
            ax.set_position((pos.x0, pos.y0, pos.width, pos.height - over))


def _condition_colors(schedule: Any, style: PlotStyle) -> dict[str, str]:
    sched = as_schedule(schedule)
    return sched.colors(style) if sched else {}


def _limits(
    values: np.ndarray, vmin: float | None, vmax: float | None
) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    lo = (
        vmin
        if vmin is not None
        else (float(np.percentile(finite, 1)) if len(finite) else 0.0)
    )
    hi = (
        vmax
        if vmax is not None
        else (float(np.percentile(finite, 99)) if len(finite) else 1.0)
    )
    return lo, hi if hi > lo else lo + 1.0


def _time_range(fl: pd.DataFrame, f: float) -> tuple[float, float]:
    """x-limits shared by every time plot of one table, so stacked panels line up."""
    t = fl["time"].to_numpy(dtype=float)
    return float(t.min() * f), float((t.max() + _step(fl)) * f)


def _legend_right(ax: Axes, **kwargs: Any) -> None:
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0,
        handlelength=1.4,
        alignment="left",
        **kwargs,
    )


def plot_fluorescence_lineage(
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
    colorbar: bool = True,
    ax: Axes | None = None,
    **style_overrides: Any,
) -> Figure:
    """The lineage tree over time, each cell coloured frame by frame by its fluorescence.

    Works on the full tracklet graph and on a pruned one
    (:func:`acia.tracking.utils.prune_lineage`): stub cells are drawn faded, a
    collapsed branch as a ``+n cells`` marker, and the kept cells are outlined in
    their selection colours unless ``highlight`` says otherwise.

    Args:
        fl: table from :func:`cell_fluorescence`.
        tracklet_graph: tracklet graph (nodes = tracklet labels with
            ``start_frame``/``end_frame``; edges = mother -> daughter).
        channel: value column (default: the first).
        schedule: conditions to draw above the plot (``None``: none).
        style: colours and options; keyword overrides apply on top.
        highlight: cells to outline in selection colours A, B, C, ... (default:
            the ``kept`` cells of a pruned graph; none for a full graph).
        vmin, vmax: colour-scale limits (default: 1st / 99th percentile).
        time_unit: x-axis unit.
        colorbar: draw the colour bar.
        ax: axes to draw into; a new figure (``style.size``) when ``None``.

    Returns:
        The matplotlib figure (not shown).
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    style = resolve_style(style, **style_overrides)
    col = _value_column(fl, channel)
    f = _time_factor(fl, time_unit)
    g = tracklet_graph
    y = lineage_layout(g)
    rows = _cell_rows(fl, g)
    n_rows = (max(y.values()) + 1) if y else 1
    if highlight is None:
        kept = sorted(
            (n for n, a in g.nodes(data=True) if a.get("role") == "kept"),
            key=lambda n: g.nodes[n].get("slot", 0),
        )
        highlight = kept
    highlight = list(highlight)
    warn_color_clashes(
        style, _condition_colors(schedule, style), n_selections=len(highlight)
    )

    with plt.rc_context(rc_params(style)):
        own = ax is None
        fig, ax = _new_axes(
            ax, style, height=float(np.clip(0.9 + n_rows * 0.11, 1.6, 9.0))
        )
        all_vals = (
            np.concatenate([r[col].to_numpy(dtype=float) for r in rows.values()])
            if rows
            else np.array([])
        )
        lo, hi = _limits(all_vals, vmin, vmax)
        norm = Normalize(lo, hi)
        cmap = fluorescence_cmap(style)
        ax_h_pt = (fig.get_figheight() * 0.75) * 72
        lw = float(np.clip(ax_h_pt / max(n_rows, 1) * 0.6, 0.6, 2.5))

        step = _step(fl)
        span = {n: _cell_span(fl, g, n, rows) for n in g}

        # halos behind each selected cell and its line back to the founder
        for slot, cell in enumerate(highlight):
            if cell not in g:
                continue
            pts: list[tuple[float, float]] = []
            for n in ancestors(g, cell):
                if span[n] is None:
                    continue
                a, b = (v * f for v in span[n])  # type: ignore[union-attr]
                if pts:
                    pts.append((a, pts[-1][1]))  # down/up the division connector
                pts += [(a, y[n]), (b, y[n])]
            if pts:
                xs, ys = zip(*pts, strict=True)
                ax.plot(
                    xs,
                    ys,
                    color=selection_color(style, slot),
                    lw=lw + 1.8,
                    alpha=0.75,
                    solid_capstyle="butt",
                    solid_joinstyle="miter",
                    zorder=1,
                )
        # mother -> daughter connectors, and a thin line over each cell's whole
        # life (also where it has no measurement -- nothing is imputed)
        conn = []
        life = []
        for m, d in g.edges:
            if span[m] is not None and span[d] is not None:
                tm, td = span[m][1] * f, span[d][0] * f  # type: ignore[index]
                conn.append([(tm, y[m]), (tm, y[d]), (td, y[d])])
        for n in g:
            if span[n] is not None and g.nodes[n].get("role") != "collapsed":
                life.append([(span[n][0] * f, y[n]), (span[n][1] * f, y[n])])  # type: ignore[index]
        ax.add_collection(
            LineCollection(conn + life, colors=INK_MUTED, linewidths=0.5, zorder=1.5)
        )
        # each cell, coloured frame by frame: frame i spans until the next measured
        # frame (or one imaging interval for the last), so no frame is left out
        for n, r in rows.items():
            role = g.nodes[n].get("role")
            if role == "collapsed" or len(r) == 0:
                continue
            t = r["time"].to_numpy(dtype=float)
            v = r[col].to_numpy(dtype=float)
            ends = np.append(t[1:], t[-1] + step)
            if (
                span[n] is not None
            ):  # a sparse last measurement holds no longer than the cell
                ends[-1] = min(ends[-1], max(span[n][1], t[-1]))  # type: ignore[index]
            segs = [
                [(a * f, y[n]), (b * f, y[n])] for a, b in zip(t, ends, strict=True)
            ]
            lc = LineCollection(
                segs,
                cmap=cmap,
                norm=norm,
                linewidths=lw,
                zorder=2,
                alpha=0.35 if role == "stub" else 1.0,
                capstyle="butt",
            )
            lc.set_array(v)
            ax.add_collection(lc)
        # collapsed branches: "+n cells"
        collapsed_labels = []
        for n, a in g.nodes(data=True):
            if a.get("role") != "collapsed":
                continue
            tx = float(frame_times(fl, [a.get("start_frame", 0)])[0]) * f
            ax.plot(
                [tx], [y[n]], marker=">", color=INK_SECONDARY, markersize=3.5, zorder=3
            )
            collapsed_labels.append(
                ax.annotate(
                    f"+{a.get('n_hidden', 0)} cell{'s' if a.get('n_hidden', 0) != 1 else ''}",
                    (tx, y[n]),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=style.font_size - 1,
                    color=INK_SECONDARY,
                )
            )

        ax.set_xlim(*_lineage_x_range(fl, g, f))
        # a label near the right edge would run into the colorbar: put it left of its marker
        x0, x1 = ax.get_xlim()
        for label in collapsed_labels:
            if label.xy[0] > x0 + 0.8 * (x1 - x0):
                label.set_horizontalalignment("right")
                label.xyann = (-4, 0)
                label.set_bbox({"fc": SURFACE, "ec": "none", "alpha": 0.85, "pad": 0.4})
        ax.set_ylim(n_rows, -1)  # founders at the top
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"time ({time_unit})")
        if colorbar:
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            cb = fig.colorbar(
                sm, ax=ax, fraction=0.04, pad=0.02 if not highlight else 0.07, aspect=25
            )
            cb.set_label(f"{col} (a.u.)")
            cb.outline.set_visible(False)
        for slot, cell in enumerate(highlight):
            if cell in y:
                ax.annotate(
                    selection_label(style, slot, cell),
                    (ax.get_xlim()[1], y[cell]),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=style.font_size - 0.5,
                    color=INK,
                    annotation_clip=False,
                )
        _finish(fig, ax, schedule, style, time_unit, own)
    return cast("Figure", fig)


def plot_selected_traces(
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
    legend: bool = True,
    ax: Axes | None = None,
    **style_overrides: Any,
) -> Figure:
    """Fluorescence of selected cells over time, in selection colours A, B, C, ...

    Args:
        cells: tracklet labels (e.g. ``explorer.selected`` or typed by hand).
        mode: ``"ancestors"`` -- one line per cell from its founder through its
            ancestors to the cell; ``"descendants"`` -- the cell's descendants
            alive at each time as a median line with a ``band`` percentile band.
        individual: in descendants mode, also draw every descendant as a thin
            line -- the band alone can hide an on/off split.
        band: percentiles of the descendants band.
        reference: draw the whole population's median (dotted grey).
        schedule, style, time_unit, ax: as in :func:`plot_fluorescence_lineage`.

    Returns:
        The matplotlib figure (not shown).
    """
    import matplotlib.pyplot as plt

    if mode not in ("ancestors", "descendants"):
        raise ValueError(f"mode must be 'ancestors' or 'descendants'; got {mode!r}")
    style = resolve_style(style, **style_overrides)
    cells = list(cells)
    col = _value_column(fl, channel)
    f = _time_factor(fl, time_unit)
    warn_color_clashes(
        style, _condition_colors(schedule, style), n_selections=len(cells)
    )
    rows = _cell_rows(fl, tracklet_graph) if individual else {}

    with plt.rc_context(rc_params(style)):
        own = ax is None
        fig, ax = _new_axes(ax, style)
        if reference:
            pm = population_median(fl, channel=channel)
            ax.plot(
                pm["time"] * f,
                pm["median"],
                color=INK_MUTED,
                lw=0.9,
                ls=(0, (1.5, 1.5)),
                label="all cells\n(median)",
                zorder=2,
            )
        for slot, cell in enumerate(cells):
            color = selection_color(style, slot)
            name = (
                f"{selection_name(slot)} · {cell}"
                if slot < len(style.selection_colors)
                else str(cell)
            )
            if mode == "ancestors":
                tr = ancestor_trace(fl, tracklet_graph, cell, channel=channel)
                ax.plot(
                    tr["time"] * f,
                    tr["value"],
                    color=color,
                    lw=1.2,
                    label=name,
                    zorder=3,
                )
            else:
                if individual:
                    for n in descendants(tracklet_graph, cell):
                        if n in rows and len(rows[n]):
                            ax.plot(
                                rows[n]["time"] * f,
                                rows[n][col],
                                color=color,
                                lw=0.4,
                                alpha=0.35,
                                zorder=2,
                            )
                bd = descendant_band(
                    fl, tracklet_graph, cell, channel=channel, band=band
                )
                ax.fill_between(
                    bd["time"] * f,
                    bd["lo"],
                    bd["hi"],
                    color=color,
                    alpha=0.18,
                    lw=0,
                    zorder=2,
                )
                ax.plot(
                    bd["time"] * f,
                    bd["median"],
                    color=color,
                    lw=1.2,
                    zorder=3,
                    label=name,
                )
        ax.set_xlabel(f"time ({time_unit})")
        ax.set_ylabel(f"{col} (a.u.)")
        ax.set_xlim(*_time_range(fl, f))
        ax.set_ylim(bottom=0)
        if legend and (cells or reference):
            title = (
                f"descendants:\nmedian, {band[0]:g}–{band[1]:g} %"
                if mode == "descendants"
                else None
            )
            _legend_right(ax, title=title)
        _finish(fig, ax, schedule, style, time_unit, own)
    return cast("Figure", fig)


def plot_class_shares(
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
    legend: bool = True,
    ax: Axes | None = None,
    **style_overrides: Any,
) -> Figure:
    """Share of cells per fluorescence class over time, one stacked bar per time bin.

    Args:
        bin: time-bin width; a whole multiple of the imaging interval. ``None``:
            15 min rounded up to the imaging interval.
        classes, edges, percentile_range: see :func:`class_edges`. The edges
            used are in ``fig.acia_class_edges`` for re-use on another run.

    Returns:
        The matplotlib figure (not shown).
    """
    import matplotlib.pyplot as plt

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
    warn_color_clashes(style, _condition_colors(schedule, style), n_selections=0)

    with plt.rc_context(rc_params(style)):
        own = ax is None
        fig, ax = _new_axes(ax, style)
        width = shares.attrs["bin"] * f
        bottom = np.zeros(len(shares))
        for j in range(k):
            h = shares[f"class_{j + 1}"].to_numpy()
            ax.bar(
                shares["start"] * f,
                h,
                width=width,
                bottom=bottom,
                align="edge",
                color=colors[j],
                edgecolor=SURFACE,
                linewidth=0.3 if len(shares) <= 40 else 0,
                label=f"{j + 1}: {labels[j]}",
                zorder=2,
            )
            bottom += h
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_ylabel("share of cells")
        ax.set_xlabel(f"time ({time_unit})")
        ax.set_xlim(*_time_range(fl, f))
        ax.grid(axis="x", visible=False)
        if legend:
            handles, lab = ax.get_legend_handles_labels()
            _legend_right(
                ax, handles=handles[::-1], labels=lab[::-1], title=f"{col} class"
            )
        fig.acia_class_edges = list(map(float, e))  # type: ignore[attr-defined]
        _finish(fig, ax, schedule, style, time_unit, own)
    return cast("Figure", fig)


def plot_fluorescence_distribution(
    fl: pd.DataFrame,
    *,
    bin: Any = None,
    kind: str = "violin",
    min_n: int = 10,
    channel: str | None = None,
    schedule: Any = None,
    style: PlotStyle | None = None,
    time_unit: str = "h",
    ax: Axes | None = None,
    **style_overrides: Any,
) -> Figure:
    """Fluorescence distribution per time bin, as violins, boxes, or both.

    Args:
        bin: time-bin width; a whole multiple of the imaging interval. ``None``:
            60 min rounded up to the imaging interval (narrower violins collapse
            to hairlines when the population splits).
        kind: ``"violin"`` (default), ``"box"`` (median, quartiles, whiskers at
            1.5 IQR) or ``"both"``.
        min_n: bins with fewer cells are left blank.

    Returns:
        The matplotlib figure (not shown).
    """
    import matplotlib.pyplot as plt

    if kind not in ("violin", "box", "both"):
        raise ValueError(f"kind must be 'violin', 'box' or 'both'; got {kind!r}")
    style = resolve_style(style, **style_overrides)
    col = _value_column(fl, channel)
    bins = distribution_bins(fl, bin, channel=channel, min_n=min_n)
    f = _time_factor(fl, time_unit)
    warn_color_clashes(style, _condition_colors(schedule, style), n_selections=0)
    fill, edge = fluorescence_at(style, 0.4), fluorescence_at(style, 0.85)

    with plt.rc_context(rc_params(style)):
        own = ax is None
        fig, ax = _new_axes(ax, style)
        width = bins.attrs["bin"] * f
        drawn = bins[bins["values"].map(len) > 0]
        pos = (drawn["center"] * f).to_numpy()
        data = list(drawn["values"])
        if len(data) and kind in ("violin", "both"):
            parts = ax.violinplot(
                data,
                positions=pos,
                widths=width * 0.9,
                showextrema=False,
                bw_method="silverman",  # as Plotly's violins
            )
            for body in parts["bodies"]:  # type: ignore[union-attr]
                body.set_facecolor(fill)
                body.set_edgecolor(edge)
                body.set_linewidth(0.5)
                body.set_alpha(1)
        if len(data) and kind in ("box", "both"):
            ax.boxplot(
                data,
                positions=pos,
                widths=width * (0.6 if kind == "box" else 0.25),
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={
                    "facecolor": fill if kind == "box" else SURFACE,
                    "edgecolor": edge,
                    "linewidth": 0.6,
                },
                medianprops={"color": INK, "linewidth": 0.8},
                whiskerprops={"color": edge, "linewidth": 0.6},
                capprops={"color": edge, "linewidth": 0.6},
            )
        ax.set_xlabel(f"time ({time_unit})")
        ax.set_ylabel(f"{col} (a.u.)")
        ax.set_xlim(*_time_range(fl, f))
        ax.set_ylim(bottom=0)
        _finish(fig, ax, schedule, style, time_unit, own)
    return cast("Figure", fig)
