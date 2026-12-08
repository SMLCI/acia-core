"""One style object for every time plot: colours, condition bars, sizes.

:class:`PlotStyle` drives the matplotlib (paper) and Plotly (interactive) versions
of the fluorescence views and the condition bars of
:mod:`acia.analysis.schedule` identically, so a figure tuned interactively can be
re-drawn for the paper with the same look. Every field has a default that works
without configuration; every visual element can be switched off or recoloured.

Precedence everywhere: a keyword given to a plot call beats ``style=``, which
beats :data:`DEFAULT_STYLE`. Small changes are ``dataclasses.replace(style, ...)``.

Colour roles follow one rule: **one colour, one meaning per figure**.

* data -- the selected cells -- get strong, saturated colours (orange, aqua,
  violet);
* fluorescence is a single-hue sequential scale (light = low), from which the
  class ramp and the violin fill are derived;
* conditions are context, not data: pale fills with dark label text, from hue
  families the other two do not use.

:func:`color_clashes` names any pair that shares a hue family anyway (e.g. a
green GFP scale next to the aqua selection colour); plots warn about it when
``check_colors`` is on.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

#: Selection colours A, B, C -- validated as a set (all pairs) for colour-vision
#: deficiencies. More selections than slots are drawn in :data:`OTHER_COLOR`.
SELECTION_COLORS: tuple[str, ...] = ("#eb6834", "#1baf7a", "#6250d6")
#: Selections beyond the coloured slots: grey, labelled with their id. Darker than
#: :data:`INK_MUTED`, which draws the population reference line.
OTHER_COLOR = "#5e5c57"

#: Pale condition fills (sand-yellow, rose, slate, beige): hue families disjoint
#: from the selection colours and the default blue fluorescence scale.
CONDITION_COLORS: tuple[str, ...] = ("#f2d98d", "#f0bfd2", "#c5cbd6", "#ddcfb4")

#: Named single-hue fluorescence scales: (light/low, middle, dark/high).
FLUORESCENCE_SCALES: dict[str, tuple[str, str, str]] = {
    "blue": ("#cde2fb", "#3987e5", "#0d366b"),
    "green": ("#d3ecd3", "#2f9a3a", "#0a4a14"),
    "magenta": ("#f6d2e3", "#c8417f", "#6e1440"),
    "grey": ("#e6e5e1", "#898781", "#2b2a28"),
}

#: Ink colours (text, axes, grid) shared by both renderers.
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

#: Figure widths in inches for ``size=`` -- a journal single (89 mm) and double
#: (183 mm) column.
FIGURE_WIDTHS: dict[str, float] = {"single": 89 / 25.4, "double": 183 / 25.4}


@dataclass(frozen=True)
class ConditionStyle:
    """How a :class:`~acia.analysis.schedule.ConditionSchedule` is drawn.

    Attributes:
        bar: draw the condition bar above the plot. ``False`` also removes the
            space reserved for it (tint and boundaries can stay).
        labels: write each condition's label in (or next to) its bar.
        durations: append the duration to span labels / the time to event labels.
        boundaries: thin grey lines at every span start and end.
        tint: faint tint of the plot area behind each span.
        tint_alpha: opacity of that tint.
        events: draw one-time events (marker row above the bars).
        event_lines: dashed vertical line through the plot at each event.
        colors: per-label colour override, e.g. ``{"glc": "#f2d98d"}``; labels
            not listed keep the default palette.
    """

    bar: bool = True
    labels: bool = True
    durations: bool = True
    boundaries: bool = True
    tint: bool = True
    tint_alpha: float = 0.3
    events: bool = True
    event_lines: bool = True
    colors: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PlotStyle:
    """Colours, condition-bar options and sizes shared by every time plot.

    Attributes:
        fluorescence_cmap: a name from :data:`FLUORESCENCE_SCALES`
            (``"blue"``, ``"green"``, ``"magenta"``, ``"grey"``), a sequence of
            colours from low to high, or a single-hue matplotlib colormap name
            (``"Blues"``, ``"Greens"``, ...). Multi-hue scales such as
            ``"viridis"`` or ``"jet"`` raise: a hue change would read as a
            category, and the selections and conditions own the hues.
        selection_colors: colours of selections A, B, C, ...
        class_colors: one colour per fluorescence class, low to high; ``None``
            derives them from ``fluorescence_cmap``.
        conditions: how condition bars and events are drawn.
        font_size: base font size in points (paper figures).
        size: ``"single"`` or ``"double"`` journal column, or a ``(width,
            height)`` in inches.
        check_colors: warn when one hue would mean two things in a figure.
    """

    fluorescence_cmap: str | Sequence[str] = "blue"
    selection_colors: Sequence[str] = SELECTION_COLORS
    class_colors: Sequence[str] | None = None
    conditions: ConditionStyle = field(default_factory=ConditionStyle)
    font_size: float = 7.5
    size: str | tuple[float, float] = "single"
    check_colors: bool = True

    def __post_init__(self) -> None:
        fluorescence_colors(self)  # raises on a multi-hue scale


def resolve_style(style: PlotStyle | None = None, **overrides: Any) -> PlotStyle:
    """``style`` (or :data:`DEFAULT_STYLE`) with the non-``None`` ``overrides`` applied.

    Keys may be :class:`PlotStyle` fields or :class:`ConditionStyle` fields (the
    latter are routed into ``style.conditions``).
    """
    style = style or DEFAULT_STYLE
    plot_fields = set(PlotStyle.__dataclass_fields__)
    cond_fields = set(ConditionStyle.__dataclass_fields__)
    top = {k: v for k, v in overrides.items() if v is not None and k in plot_fields}
    cond = {k: v for k, v in overrides.items() if v is not None and k in cond_fields}
    unknown = set(overrides) - plot_fields - cond_fields
    if unknown:
        raise TypeError(f"unknown style option(s): {sorted(unknown)}")
    if cond:
        top["conditions"] = replace(style.conditions, **cond)
    return replace(style, **top) if top else style


def figure_size(style: PlotStyle, height_ratio: float = 0.62) -> tuple[float, float]:
    """``(width, height)`` in inches for ``style.size``."""
    if isinstance(style.size, str):
        if style.size not in FIGURE_WIDTHS:
            raise ValueError(
                f"size must be one of {sorted(FIGURE_WIDTHS)} or (width, height); got {style.size!r}"
            )
        width = FIGURE_WIDTHS[style.size]
        return width, width * height_ratio
    width, height = style.size
    return float(width), float(height)


def selection_color(style: PlotStyle, slot: int) -> str:
    """Colour of the ``slot``-th selection (0 = A); grey past the palette."""
    colors = list(style.selection_colors)
    return colors[slot] if slot < len(colors) else OTHER_COLOR


def selection_label(style: PlotStyle, slot: int, cell: Any) -> str:
    """Label of a selection: its letter (A, B, C) in a colour slot, else its id."""
    return selection_name(slot) if slot < len(style.selection_colors) else str(cell)


def selection_name(slot: int) -> str:
    """``A``, ``B``, ... ``Z``, ``AA``, ..."""
    name = ""
    slot += 1
    while slot:
        slot, rem = divmod(slot - 1, 26)
        name = chr(65 + rem) + name
    return name


# ---- colour maths ----------------------------------------------------------------


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    return float(r), float(g), float(b)


def _rgb_to_hex(rgb: Iterable[float]) -> str:
    return "#" + "".join(f"{round(min(max(v, 0.0), 1.0) * 255):02x}" for v in rgb)


def fluorescence_colors(style: PlotStyle) -> list[str]:
    """The fluorescence scale's anchor colours, low to high.

    Every view samples the scale through these anchors (a matplotlib colormap
    name is sampled at nine points), so the tree, the classes, the violins and
    the Plotly versions show the same colours.

    Raises:
        ValueError: the scale is not single-hue.
    """
    cmap = style.fluorescence_cmap
    if isinstance(cmap, str):
        if cmap in FLUORESCENCE_SCALES:
            return list(FLUORESCENCE_SCALES[cmap])
        import matplotlib

        mpl_cmap = matplotlib.colormaps[cmap]
        colors = [_rgb_to_hex(mpl_cmap(i / 8)[:3]) for i in range(9)]
    else:
        colors = list(cmap)
        if len(colors) < 2:
            raise ValueError("fluorescence_cmap needs at least two colours")
    spread = _hue_spread(colors)
    if spread > 45:
        raise ValueError(
            f"fluorescence_cmap {cmap!r} is not single-hue (hues span {spread:.0f}°); "
            "use 'blue', 'green', 'magenta', 'grey', a single-hue matplotlib map "
            "such as 'Blues', or a light-to-dark list of one hue"
        )
    return colors


def _hue_spread(colors: Sequence[str]) -> float:
    """Largest hue difference (degrees, OKLab) between the coloured entries."""
    hues = []
    for c in colors:
        _, a, b = _oklab(c)
        if math.hypot(a, b) >= 0.035:  # greys carry no hue
            hues.append(math.degrees(math.atan2(b, a)))
    spread = 0.0
    for i, h1 in enumerate(hues):
        for h2 in hues[i + 1 :]:
            d = abs(h1 - h2) % 360
            spread = max(spread, min(d, 360 - d))
    return spread


def fluorescence_at(style: PlotStyle, t: float) -> str:
    """Colour at ``t`` in ``[0, 1]`` along the fluorescence scale."""
    anchors = [_hex_to_rgb(c) for c in fluorescence_colors(style)]
    t = min(max(float(t), 0.0), 1.0)
    pos = t * (len(anchors) - 1)
    i = min(int(pos), len(anchors) - 2)
    u = pos - i
    a, b = anchors[i], anchors[i + 1]
    return _rgb_to_hex(a[k] + (b[k] - a[k]) * u for k in range(3))


def fluorescence_cmap(style: PlotStyle):
    """The fluorescence scale as a matplotlib colormap."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "acia_fluorescence", fluorescence_colors(style)
    )


def plotly_colorscale(style: PlotStyle, steps: int = 9) -> list[list[Any]]:
    """The fluorescence scale as a Plotly colorscale."""
    return [
        [i / (steps - 1), fluorescence_at(style, i / (steps - 1))] for i in range(steps)
    ]


def class_colors(style: PlotStyle, k: int) -> list[str]:
    """``k`` class colours, low to high.

    Derived from the fluorescence scale unless ``style.class_colors`` is set. The
    light end starts at 30 % of the scale so the lowest class stays visible on the
    page background.
    """
    if style.class_colors is not None:
        colors = list(style.class_colors)
        if len(colors) != k:
            raise ValueError(f"class_colors has {len(colors)} colours for {k} classes")
        return colors
    if k == 1:
        return [fluorescence_at(style, 0.65)]
    return [fluorescence_at(style, 0.3 + 0.7 * j / (k - 1)) for j in range(k)]


def ink_for(fill: str) -> str:
    """Dark or white text, whichever reads better on ``fill``."""
    r, g, b = (
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        for v in _hex_to_rgb(fill)
    )
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.25 else "#ffffff"


def _oklab(color: str) -> tuple[float, float, float]:
    r, g, b = (
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        for v in _hex_to_rgb(color)
    )
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995310 * g + 0.1073969710 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def same_hue_family(a: str, b: str, *, max_angle: float = 28.0) -> bool:
    """Whether two colours read as the same hue, ignoring lightness.

    A pale green bar and a strong green line both say "green", so lightness is
    ignored on purpose. Near-greys carry no hue and never clash.
    """
    _, a1, b1 = _oklab(a)
    _, a2, b2 = _oklab(b)
    if math.hypot(a1, b1) < 0.035 or math.hypot(a2, b2) < 0.035:
        return False
    d = abs(math.degrees(math.atan2(b1, a1) - math.atan2(b2, a2))) % 360
    return min(d, 360 - d) < max_angle


def color_clashes(
    style: PlotStyle,
    condition_colors: Mapping[str, str] | None = None,
    *,
    n_selections: int | None = None,
) -> list[str]:
    """Pairs of roles that share a hue family -- one colour, two meanings.

    Compares the selection colours in use, each condition colour, and the
    fluorescence scale with each other (condition vs. condition is fine: their
    labels tell them apart).

    Args:
        style: the style to check.
        condition_colors: label -> colour of the conditions in the figure.
        n_selections: how many selection colours are in use (default: all).

    Returns:
        One human-readable message per clashing pair (empty if none).
    """
    sel = list(style.selection_colors)
    if n_selections is not None:
        sel = sel[:n_selections]
    items = [(f"selection {selection_name(i)}", c, "sel") for i, c in enumerate(sel)]
    items += [
        (f'condition "{k}"', c, "cond") for k, c in (condition_colors or {}).items()
    ]
    items.append(("the fluorescence scale", fluorescence_at(style, 0.6), "fl"))
    out = []
    for i, (n1, c1, r1) in enumerate(items):
        for n2, c2, r2 in items[i + 1 :]:
            if r1 == r2 == "cond":
                continue
            if same_hue_family(c1, c2):
                out.append(
                    f"{n1} ({c1}) and {n2} ({c2}) share a hue, so that colour means two things"
                )
    return out


def warn_color_clashes(
    style: PlotStyle,
    condition_colors: Mapping[str, str] | None = None,
    *,
    n_selections: int | None = None,
) -> None:
    """Emit one :class:`UserWarning` per clash when ``style.check_colors`` is on."""
    if not style.check_colors:
        return
    for msg in color_clashes(style, condition_colors, n_selections=n_selections):
        warnings.warn(msg, UserWarning, stacklevel=3)


def rc_params(style: PlotStyle) -> dict[str, Any]:
    """matplotlib rcParams for paper figures in this style (vector-safe text)."""
    fs = style.font_size
    return {
        "font.size": fs,
        "axes.titlesize": fs + 0.5,
        "axes.labelsize": fs,
        "xtick.labelsize": fs - 0.5,
        "ytick.labelsize": fs - 0.5,
        "legend.fontsize": fs - 0.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,  # editable text in PDF/SVG, not outlines
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


#: The style used when none is given.
DEFAULT_STYLE = PlotStyle()
