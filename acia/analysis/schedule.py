"""Conditions over time: what was applied when during a run.

Experiments often change conditions during a time-lapse -- a carbon-source
shift, an inducer pulse, a temperature step. A :class:`ConditionSchedule` holds
them once and every time plot draws them the same way (as coloured bars above
the plot, see :func:`draw_schedule` / :func:`add_schedule`).

Two kinds of entry:

* :class:`Condition` -- a **time span** (``start`` to ``end``), e.g. a medium;
* :class:`Event` -- a **one-time event** at a single time, e.g. an IPTG
  addition, a valve switch, a sampling.

Times are relative to the movie start, in the schedule's ``unit`` (hours by
default). Gaps are allowed (nothing is drawn there); overlapping spans stack into
a second bar ("lane") below the first.

Three equivalent ways to build one::

    ConditionSchedule([Condition("glc", 0, 6), Condition("lac", 6, 21), Event("IPTG", 12)])
    ConditionSchedule([("glc", 0, 6), ("lac", 6, 21), ("IPTG", 12)])
    parse_schedule('''
        glc: 0-6
        lac: 6-21
        IPTG: 12
    ''')

Not to be confused with :mod:`acia.analysis.conditions`, which assigns
*microscope positions* to experimental groups.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from acia.analysis.plot_style import (
    AXIS,
    CONDITION_COLORS,
    INK,
    INK_SECONDARY,
    PlotStyle,
    ink_for,
    resolve_style,
)

if TYPE_CHECKING:
    import plotly.graph_objects as go
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class Condition:
    """A condition applied over a time span (e.g. a medium).

    Attributes:
        label: what was applied; the same label always gets the same colour.
        start: start time, relative to the movie start: a number in the
            schedule's unit, or a pint quantity (converted by the schedule).
        end: end time; must be after ``start``.
        color: optional fixed colour for this label.
    """

    label: str
    start: Any
    end: Any
    color: str | None = None

    def __post_init__(self):
        if not self.label:
            raise ValueError("a condition needs a label")
        if _is_quantity(self.start) != _is_quantity(self.end):
            raise ValueError(
                f"condition {self.label!r}: give start and end both as numbers or both "
                "as quantities"
            )
        if not self.end > self.start:
            raise ValueError(
                f"condition {self.label!r}: end ({self.end}) must be after start ({self.start})"
            )


@dataclass(frozen=True)
class Event:
    """A one-time event at a single time (e.g. an inducer addition).

    Events are drawn as a marker with their label, never with a colour, so they
    neither take a condition colour nor compete with data colours.
    """

    label: str
    at: Any

    def __post_init__(self):
        if not self.label:
            raise ValueError("an event needs a label")


def _is_quantity(value: Any) -> bool:
    return hasattr(value, "to") and hasattr(value, "magnitude")


def _in_unit(value: Any, unit: str) -> float:
    return float(value.to(unit).magnitude) if _is_quantity(value) else float(value)


def _normalized(entry: Entry, unit: str) -> Entry:
    """``entry`` with pint quantities converted to plain numbers in ``unit``."""
    if isinstance(entry, Event):
        return (
            entry
            if not _is_quantity(entry.at)
            else Event(entry.label, _in_unit(entry.at, unit))
        )
    if not _is_quantity(entry.start):
        return entry
    return Condition(
        entry.label, _in_unit(entry.start, unit), _in_unit(entry.end, unit), entry.color
    )


Entry = Condition | Event

_LINE = re.compile(
    r"^(?P<label>.+?)\s*:\s*(?P<a>[-+]?\d*\.?\d+)\s*(?:[-–]\s*(?P<b>[-+]?\d*\.?\d+))?\s*$"
)


def _num(value: Any) -> Any:
    return value if _is_quantity(value) else float(value)


def _to_entry(item: Any) -> Entry:
    if isinstance(item, (Condition, Event)):
        return item
    if isinstance(item, Mapping):
        if "at" in item:
            return Event(str(item["label"]), _num(item["at"]))
        return Condition(
            str(item["label"]),
            _num(item["start"]),
            _num(item["end"]),
            item.get("color"),
        )
    if isinstance(item, tuple | list):
        if len(item) == 2:
            return Event(str(item[0]), _num(item[1]))
        if len(item) in (3, 4):
            return Condition(
                str(item[0]), _num(item[1]), _num(item[2]), *(item[3:] or [])
            )
    raise TypeError(
        f"cannot make a condition or event from {item!r}: use Condition/Event, "
        "(label, start, end) or (label, at)"
    )


@dataclass(frozen=True)
class ConditionSchedule:
    """Conditions (time spans) and one-time events over a run.

    Args:
        entries: :class:`Condition` / :class:`Event` objects, ``(label, start,
            end[, color])`` / ``(label, at)`` tuples, or dicts as written by
            :meth:`to_dict`.
        unit: time unit of every entry (``"h"``, ``"min"``, ``"s"``, any pint
            unit), relative to the movie start. Entries given as pint quantities
            (``Condition("glc", Q_(0, "h"), Q_(6, "h"))``) are converted to it.
    """

    entries: tuple[Entry, ...] = field(default_factory=tuple)
    unit: str = "h"

    def __init__(self, entries: Iterable[Any] = (), unit: str = "h"):
        unit = str(unit)
        _unit_factor(unit, "h")  # fail early on an unknown unit
        object.__setattr__(
            self, "entries", tuple(_normalized(_to_entry(e), unit) for e in entries)
        )
        object.__setattr__(self, "unit", unit)

    # ---- views ---------------------------------------------------------------
    @property
    def conditions(self) -> list[Condition]:
        """The time spans, by start time (stable for ties)."""
        return sorted(
            (e for e in self.entries if isinstance(e, Condition)), key=lambda c: c.start
        )

    @property
    def events(self) -> list[Event]:
        """The one-time events, by time."""
        return sorted(
            (e for e in self.entries if isinstance(e, Event)), key=lambda e: e.at
        )

    @property
    def labels(self) -> list[str]:
        """Distinct condition labels in order of first appearance (by start time)."""
        out: list[str] = []
        for c in self.conditions:
            if c.label not in out:
                out.append(c.label)
        return out

    def lanes(self) -> list[int]:
        """Lane (bar row) of each entry of :attr:`conditions`.

        Each span takes the first lane that is free at its start, so
        overlapping spans (an inducer pulse during a medium) stack into a second
        lane; touching spans (``end == next start``) share a lane.
        """
        lane_end: list[float] = []
        lanes = []
        for c in self.conditions:
            lane = next((i for i, e in enumerate(lane_end) if e <= c.start), None)
            if lane is None:
                lane = len(lane_end)
                lane_end.append(c.start)
            lane_end[lane] = c.end
            lanes.append(lane)
        return lanes

    def colors(self, style: PlotStyle | None = None) -> dict[str, str]:
        """label -> fill colour.

        Order of precedence: ``style.conditions.colors``, the condition's own
        ``color``, then the default pale palette in order of first appearance.

        Raises:
            ValueError: more labels need a default colour than the palette has.
        """
        style = resolve_style(style)
        overrides = dict(style.conditions.colors)
        own = {}
        for c in self.conditions:
            if c.color and c.label not in own:
                own[c.label] = c.color
        out: dict[str, str] = {}
        needing = [
            lab for lab in self.labels if lab not in overrides and lab not in own
        ]
        if len(needing) > len(CONDITION_COLORS):
            raise ValueError(
                f"{len(needing)} condition labels need a default colour but the palette has "
                f"{len(CONDITION_COLORS)}; set colours explicitly for the extra labels "
                "(Condition(color=...) or ConditionStyle(colors={...}))"
            )
        palette = iter(CONDITION_COLORS)
        for lab in self.labels:
            out[lab] = overrides.get(lab) or own.get(lab) or next(palette)
        return out

    def in_unit(self, unit: str) -> ConditionSchedule:
        """The same schedule with every time converted to ``unit``."""
        f = _unit_factor(self.unit, unit)
        out: list[Entry] = []
        for e in self.entries:
            if isinstance(e, Condition):
                out.append(Condition(e.label, e.start * f, e.end * f, e.color))
            else:
                out.append(Event(e.label, e.at * f))
        return ConditionSchedule(out, unit)

    # ---- editing (each returns a new schedule) -------------------------------
    def add(self, *entries: Any) -> ConditionSchedule:
        """A copy with ``entries`` added."""
        return ConditionSchedule([*self.entries, *entries], self.unit)

    def remove(self, label: str) -> ConditionSchedule:
        """A copy without any condition or event called ``label``."""
        return ConditionSchedule(
            [e for e in self.entries if e.label != label], self.unit
        )

    def recolor(self, label: str, color: str) -> ConditionSchedule:
        """A copy where every span called ``label`` has ``color``."""
        out = [
            Condition(e.label, e.start, e.end, color)
            if isinstance(e, Condition) and e.label == label
            else e
            for e in self.entries
        ]
        return ConditionSchedule(out, self.unit)

    # ---- serialisation -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Plain-JSON form (for a config file or the run log); see :meth:`from_dict`."""
        rows: list[dict[str, Any]] = []
        for e in self.entries:
            if isinstance(e, Condition):
                row: dict[str, Any] = {"label": e.label, "start": e.start, "end": e.end}
                if e.color:
                    row["color"] = e.color
            else:
                row = {"label": e.label, "at": e.at}
            rows.append(row)
        return {"unit": self.unit, "entries": rows}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConditionSchedule:
        """Inverse of :meth:`to_dict`."""
        return cls(data.get("entries", ()), data.get("unit", "h"))

    def check_range(
        self, start: float, end: float, unit: str | None = None
    ) -> list[str]:
        """Entries reaching outside ``[start, end]`` (e.g. the movie), with a warning each.

        Args:
            start, end: the covered time range, in ``unit`` (default: the
                schedule's own unit).

        Returns:
            One message per entry that is partly or entirely outside.
        """
        f = _unit_factor(unit, self.unit) if unit else 1.0
        lo, hi = start * f, end * f
        msgs = []
        for c in self.conditions:
            if c.start < lo or c.end > hi:
                msgs.append(
                    f"condition {c.label!r} ({_fmt(c.start)}-{_fmt(c.end)} {self.unit}) "
                    f"reaches outside {_fmt(lo)}-{_fmt(hi)} {self.unit}"
                )
        for e in self.events:
            if not lo <= e.at <= hi:
                msgs.append(
                    f"event {e.label!r} at {_fmt(e.at)} {self.unit} lies outside "
                    f"{_fmt(lo)}-{_fmt(hi)} {self.unit}"
                )
        for m in msgs:
            warnings.warn(m, UserWarning, stacklevel=2)
        return msgs

    def __bool__(self) -> bool:
        return bool(self.entries)


def parse_schedule(text: str, unit: str = "h") -> ConditionSchedule:
    """Build a schedule from text, one entry per line.

    ``label: start-end`` is a time span, ``label: time`` a one-time event. Blank
    lines and ``#`` comments are ignored::

        glc: 0-6
        lac: 6-21
        IPTG: 12      # one-time event
        glc: 21-27

    Raises:
        ValueError: naming the line that cannot be read, or whose end is not
            after its start.
    """
    entries: list[Entry] = []
    for no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(
                f'line {no}: expected "label: start-end" (time span) or "label: time" '
                f"(one-time event), got {raw.strip()!r}"
            )
        label = m["label"].strip()
        try:
            if m["b"] is None:
                entries.append(Event(label, float(m["a"])))
            else:
                entries.append(Condition(label, float(m["a"]), float(m["b"])))
        except ValueError as e:
            raise ValueError(f"line {no}: {e}") from None
    return ConditionSchedule(entries, unit)


def as_schedule(schedule: Any, unit: str = "h") -> ConditionSchedule | None:
    """Accept a schedule, text, a list of entries, or ``None``."""
    if schedule is None or isinstance(schedule, ConditionSchedule):
        return schedule
    if isinstance(schedule, str):
        return parse_schedule(schedule, unit)
    if isinstance(schedule, Mapping):
        return ConditionSchedule.from_dict(schedule)
    return ConditionSchedule(schedule, unit)


def _unit_factor(from_unit: str, to_unit: str) -> float:
    from acia import Q_

    return float(Q_(1.0, from_unit).to(to_unit).magnitude)


def _fmt(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _span_text(c: Condition, unit: str, durations: bool) -> str:
    return f"{c.label} · {_fmt(c.end - c.start)} {unit}" if durations else c.label


def _event_text(e: Event, unit: str, durations: bool) -> str:
    return f"{e.label} · {_fmt(e.at)} {unit}" if durations else e.label


def _place_span_label(
    c: Condition,
    a: float,
    b: float,
    lane_spans: list[tuple[float, float]],
    unit: str,
    durations: bool,
    width_of: Callable[[str], float],
) -> tuple[str, str]:
    """Where a span's label goes: ``(text, "inside" | "right")``.

    Tries the full label inside the bar, then the label without duration; when
    neither fits, it goes right of the bar if that space in the same row is free,
    otherwise the short label stays inside (overflowing beats colliding with a
    neighbour's label).
    """
    full = _span_text(c, unit, durations)
    candidates = [full] if not durations else [full, c.label]
    for text in candidates:
        if width_of(text) <= (b - a):
            return text, "inside"
    right_free = all(not (b < s0 < b + width_of(full) * 1.1) for s0, _ in lane_spans)
    if right_free:
        return full, "right"
    return c.label, "inside"


def _event_rows(
    events: list[Event], texts: list[str], units_per_char: float, marker_units: float
) -> list[int]:
    """Row per event so that no label runs into the previous one's in its row."""
    row_end: list[float] = []
    rows = []
    for e, text in zip(events, texts, strict=True):
        width = marker_units + len(text) * units_per_char
        row = next(
            (i for i, end in enumerate(row_end) if end <= e.at - marker_units / 2), None
        )
        if row is None:
            row = len(row_end)
            row_end.append(0.0)
        row_end[row] = e.at + width
        rows.append(row)
    return rows


_WARNED: set[str] = set()


def _clip(
    schedule: ConditionSchedule, lo: float, hi: float
) -> tuple[list, list[int], list[Event]]:
    """Spans clipped to ``[lo, hi]`` (with their lanes) and the events inside it.

    A span partly outside is clipped quietly (a cropped plot expects that); an
    entry entirely outside is left out with one warning naming it, since that
    usually means a wrong unit or a schedule from another movie.
    """
    spans, lanes, outside = [], [], []
    for c, lane in zip(schedule.conditions, schedule.lanes(), strict=True):
        a, b = max(c.start, lo), min(c.end, hi)
        if b > a:
            spans.append((c, a, b))
            lanes.append(lane)
        else:
            outside.append(f"{c.label} {_fmt(c.start)}–{_fmt(c.end)}")
    events = [e for e in schedule.events if lo <= e.at <= hi]
    outside += [f"{e.label} {_fmt(e.at)}" for e in schedule.events if e not in events]
    message = (
        f"not shown, outside the plotted time range {_fmt(lo)}–{_fmt(hi)} "
        f"{schedule.unit}: {', '.join(outside)}"
    )
    if outside and message not in _WARNED:
        # once per schedule and range: a notebook draws the same one on every figure
        _WARNED.add(message)
        warnings.warn(message, UserWarning, stacklevel=3)
    return spans, lanes, events


# ---- matplotlib -------------------------------------------------------------------


def draw_schedule(
    ax: Axes,
    schedule: Any,
    style: PlotStyle | None = None,
    *,
    time_unit: str = "h",
    **style_overrides: Any,
) -> Axes | None:
    """Draw a schedule on a matplotlib time axis: bars above, tint and lines inside.

    Call it after the data is plotted and the x-limits are final: entries are
    clipped to them (anything fully outside is skipped with a warning). Works on
    any axes whose x is time in ``time_unit``, including the caller's own plots.
    Calling it again on the same axes replaces the earlier drawing.

    Args:
        ax: the time axes.
        schedule: a :class:`ConditionSchedule` (or anything :func:`as_schedule`
            accepts); ``None`` draws nothing.
        style: colours and switches (:class:`~acia.analysis.plot_style.ConditionStyle`
            fields can also be passed as keywords, e.g. ``tint=False``).
        time_unit: unit of the axes' x values.

    Returns:
        The strip axes holding the bars (above ``ax``), or ``None`` when no bar
        is drawn.
    """
    from matplotlib.patches import Rectangle

    schedule = as_schedule(schedule)
    style = resolve_style(style, **style_overrides)
    cs = style.conditions
    # a second call replaces the first instead of stacking strips and callbacks
    previous = getattr(ax, "_acia_schedule", None)
    if previous is not None:
        artists, cid = previous
        for artist in artists:
            artist.remove()
        if cid is not None:
            ax.callbacks.disconnect(cid)
        ax._acia_schedule = None  # type: ignore[attr-defined]
    if not schedule:
        return None
    sched = schedule.in_unit(time_unit)
    colors = sched.colors(style)
    x0, x1 = ax.get_xlim()
    spans, lanes, events = _clip(sched, min(x0, x1), max(x0, x1))
    if not cs.events:
        events = []

    drawn: list = []
    for c, a, b in spans:
        if cs.tint:
            drawn.append(
                ax.axvspan(
                    a, b, color=colors[c.label], alpha=cs.tint_alpha, lw=0, zorder=0
                )
            )
        if cs.boundaries:
            for x in (a, b):
                drawn.append(ax.axvline(x, color=AXIS, lw=0.6, zorder=0.5))
    if cs.event_lines:
        for e in events:
            drawn.append(
                ax.axvline(
                    e.at, color=INK_SECONDARY, lw=0.6, ls=(0, (3, 2)), zorder=2.5
                )
            )
    ax._acia_schedule = (drawn, None)  # type: ignore[attr-defined]

    if not cs.bar or (not spans and not events):
        return None

    fig = cast("Figure", ax.figure)
    fs = style.font_size
    ax_w_in = ax.get_position().width * fig.get_figwidth()
    ax_h_in = ax.get_position().height * fig.get_figheight()
    span_x = abs(x1 - x0) or 1.0
    units_per_in = span_x / max(ax_w_in, 1e-6)
    char_in = fs * 0.5 / 72
    texts = [_event_text(e, time_unit, cs.durations) for e in events]
    erows = _event_rows(
        events, texts, char_in * units_per_in, 1.6 * char_in * units_per_in
    )
    n_span = (max(lanes) + 1) if lanes else 0
    n_event = (max(erows) + 1) if erows else 0
    n_rows = n_span + n_event
    row_in = fs * 1.9 / 72
    gap = 0.03
    strip = ax.inset_axes((0, 1 + gap, 1, n_rows * row_in / max(ax_h_in, 1e-6)))
    strip.set_xlim(x0, x1)
    strip.set_ylim(0, n_rows)
    strip.set_axis_off()
    cid = ax.callbacks.connect("xlim_changed", lambda a: strip.set_xlim(a.get_xlim()))
    ax._acia_schedule = ([*drawn, strip], cid)  # type: ignore[attr-defined]

    lane_spans: dict[int, list[tuple[float, float]]] = {}
    for (_, a, b), lane in zip(spans, lanes, strict=True):
        lane_spans.setdefault(lane, []).append((a, b))
    for (c, a, b), lane in zip(spans, lanes, strict=True):
        y = n_span - 1 - lane  # lane 0 is the top span row
        fill = colors[c.label]
        strip.add_patch(
            Rectangle(
                (a, y + 0.08),
                b - a,
                0.84,
                facecolor=fill,
                edgecolor=(0, 0, 0, 0.25),
                lw=0.5,
                clip_on=False,
            )
        )
        if not cs.labels:
            continue
        text, where = _place_span_label(
            c,
            a,
            b,
            lane_spans[lane],
            time_unit,
            cs.durations,
            lambda s: (len(s) + 1) * char_in * units_per_in,
        )
        fits = where == "inside"
        strip.text(
            (a + b) / 2 if fits else b + 0.5 * char_in * units_per_in,
            y + 0.5,
            text,
            ha="center" if fits else "left",
            va="center",
            fontsize=fs - 0.5,
            color=ink_for(fill) if fits else INK,
            clip_on=False,
        )
    for e, row, text in zip(events, erows, texts, strict=True):
        ey = n_span + row + 0.5
        strip.plot(
            [e.at],
            [ey],
            marker="v",
            color=INK,
            markersize=fs * 0.6,
            clip_on=False,
            ls="none",
        )
        if cs.labels:
            strip.text(
                e.at + 0.9 * char_in * units_per_in,
                ey,
                text,
                ha="left",
                va="center",
                fontsize=fs - 0.5,
                color=INK,
                clip_on=False,
            )
    return strip


# ---- plotly -----------------------------------------------------------------------

#: Plotly: px height of one bar row and the gap between plot and bars.
PLOTLY_ROW = 18
PLOTLY_GAP = 6


def schedule_rows(
    schedule: Any,
    style: PlotStyle | None = None,
    *,
    time_unit: str = "h",
    x_range: tuple[float, float] | None = None,
    plot_width_px: float = 860,
) -> int:
    """How many bar rows :func:`add_schedule` will draw (0 when no bar)."""
    schedule = as_schedule(schedule)
    style = resolve_style(style)
    if not schedule or not style.conditions.bar:
        return 0
    sched = schedule.in_unit(time_unit)
    lanes = sched.lanes()
    n_span = (max(lanes) + 1) if lanes else 0
    events = sched.events if style.conditions.events else []
    if x_range is not None:
        events = [e for e in events if x_range[0] <= e.at <= x_range[1]]
    if not events:
        return n_span
    span_x = (
        (x_range[1] - x_range[0])
        if x_range
        else max([c.end for c in sched.conditions] + [e.at for e in events] + [1.0])
    )
    upp = span_x / plot_width_px
    texts = [_event_text(e, time_unit, style.conditions.durations) for e in events]
    return n_span + max(_event_rows(events, texts, 6.2 * upp, 16 * upp)) + 1


def add_schedule(
    fig: go.Figure,
    schedule: Any,
    style: PlotStyle | None = None,
    *,
    time_unit: str = "h",
    x_range: tuple[float, float] | None = None,
    **style_overrides: Any,
) -> go.Figure:
    """Draw a schedule on a Plotly time figure (bars above, tint and lines inside).

    Reserves room for the bars by growing the top margin and the figure height
    by the same amount, so the plot area keeps its size. The figure's
    ``layout.height`` should be set (Plotly's default of 450 px is assumed
    otherwise); ``layout.width`` is estimated at 1000 px when unset, which only
    affects whether a label fits inside its bar.

    Args:
        fig: a figure whose x axis is time in ``time_unit``.
        schedule: a :class:`ConditionSchedule` (or anything :func:`as_schedule`
            accepts); ``None`` draws nothing.
        style: colours and switches (:class:`~acia.analysis.plot_style.ConditionStyle`
            fields can also be passed as keywords).
        time_unit: unit of the x values.
        x_range: the time range shown; defaults to the x axis range if set.

    Returns:
        ``fig`` (modified in place).
    """
    schedule = as_schedule(schedule)
    style = resolve_style(style, **style_overrides)
    cs = style.conditions
    if not schedule:
        return fig
    sched = schedule.in_unit(time_unit)
    colors = sched.colors(style)
    if x_range is None and fig.layout.xaxis.range is not None:
        x_range = tuple(fig.layout.xaxis.range)
    lo, hi = x_range if x_range is not None else (-float("inf"), float("inf"))
    spans, lanes, events = _clip(sched, lo, hi)
    if not cs.events:
        events = []

    height = fig.layout.height or 450
    margin = fig.layout.margin
    m_l = margin.l if margin.l is not None else 80
    m_r = margin.r if margin.r is not None else 80
    m_b = margin.b if margin.b is not None else 60
    m_t = margin.t if margin.t is not None else 60
    plot_w = (fig.layout.width or 1000) - m_l - m_r
    span_x = (
        (hi - lo)
        if x_range is not None
        else max([b for _, _, b in spans] + [e.at for e in events] + [1.0])
    )
    upp = span_x / max(plot_w, 1)
    texts = [_event_text(e, time_unit, cs.durations) for e in events]
    erows = _event_rows(events, texts, 6.2 * upp, 16 * upp)
    n_span = (max(lanes) + 1) if lanes else 0
    n_rows = (n_span + ((max(erows) + 1) if erows else 0)) if cs.bar else 0
    extra = n_rows * PLOTLY_ROW + PLOTLY_GAP if n_rows else 0
    plot_h = max(height - m_t - m_b, 1)
    fig.update_layout(
        height=height + extra, margin={"t": m_t + extra, "l": m_l, "r": m_r, "b": m_b}
    )

    def row_y(row_from_bottom: int) -> tuple[float, float]:
        y0 = 1 + (PLOTLY_GAP + row_from_bottom * PLOTLY_ROW) / plot_h
        return y0, y0 + PLOTLY_ROW / plot_h

    shapes, annotations = [], []
    lane_spans: dict[int, list[tuple[float, float]]] = {}
    for (_, a, b), lane in zip(spans, lanes, strict=True):
        lane_spans.setdefault(lane, []).append((a, b))
    for (c, a, b), lane in zip(spans, lanes, strict=True):
        fill = colors[c.label]
        top = row_y(n_span - 1 - lane)[1] if cs.bar else 1
        if cs.tint:
            shapes.append(
                {
                    "type": "rect",
                    "xref": "x",
                    "yref": "paper",
                    "x0": a,
                    "x1": b,
                    "y0": 0,
                    "y1": 1,
                    "fillcolor": fill,
                    "opacity": cs.tint_alpha,
                    "line": {"width": 0},
                    "layer": "below",
                }
            )
        if cs.boundaries:
            for x in (a, b):
                shapes.append(
                    {
                        "type": "line",
                        "xref": "x",
                        "yref": "paper",
                        "x0": x,
                        "x1": x,
                        "y0": 0,
                        "y1": top,
                        "line": {"color": AXIS, "width": 1},
                        "layer": "below",
                    }
                )
        if not cs.bar:
            continue
        y0, y1 = row_y(n_span - 1 - lane)
        shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": a,
                "x1": b,
                "y0": y0,
                "y1": y1,
                "fillcolor": fill,
                "line": {"color": "rgba(11,11,11,0.25)", "width": 1},
            }
        )
        if cs.labels:
            text, where = _place_span_label(
                c,
                a,
                b,
                lane_spans[lane],
                time_unit,
                cs.durations,
                lambda s: (len(s) * 6.2 + 10) * upp,
            )
            fits = where == "inside"
            annotations.append(
                {
                    "x": (a + b) / 2 if fits else b,
                    "y": (y0 + y1) / 2,
                    "xref": "x",
                    "yref": "paper",
                    "showarrow": False,
                    "xanchor": "center" if fits else "left",
                    "yanchor": "middle",
                    "xshift": 0 if fits else 4,
                    "text": text,
                    "font": {"size": 11, "color": ink_for(fill) if fits else INK},
                    "hovertext": f"{c.label}: {_fmt(c.start)}–{_fmt(c.end)} {time_unit}",
                }
            )
    for e, row, text in zip(events, erows, texts, strict=True):
        y0, y1 = row_y(n_span + row)
        ym = (y0 + y1) / 2
        if cs.event_lines:
            shapes.append(
                {
                    "type": "line",
                    "xref": "x",
                    "yref": "paper",
                    "x0": e.at,
                    "x1": e.at,
                    "y0": 0,
                    "y1": ym if cs.bar else 1,
                    "line": {"color": INK_SECONDARY, "width": 1, "dash": "dash"},
                }
            )
        if not cs.bar:
            continue
        annotations.append(
            {
                "x": e.at,
                "y": ym,
                "xref": "x",
                "yref": "paper",
                "showarrow": False,
                "xanchor": "center",
                "yanchor": "middle",
                "text": "▼",
                "font": {"size": 12, "color": INK},
                "hovertext": f"{e.label} at {_fmt(e.at)} {time_unit}",
            }
        )
        if cs.labels:
            annotations.append(
                {
                    "x": e.at,
                    "y": ym,
                    "xref": "x",
                    "yref": "paper",
                    "showarrow": False,
                    "xanchor": "left",
                    "yanchor": "middle",
                    "xshift": 8,
                    "text": text,
                    "font": {"size": 11, "color": INK},
                }
            )
    for s in shapes:
        fig.add_shape(s)
    for a in annotations:
        fig.add_annotation(a)
    return fig
