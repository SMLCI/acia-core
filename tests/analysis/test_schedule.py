"""Condition schedules: parsing, lanes, colours, editing, and both renderers."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pytest

from acia.analysis.plot_style import CONDITION_COLORS, ConditionStyle, PlotStyle
from acia.analysis.schedule import (
    Condition,
    ConditionSchedule,
    Event,
    add_schedule,
    as_schedule,
    draw_schedule,
    parse_schedule,
    schedule_rows,
)

TEXT = """
glc: 0-6
lac: 6-21      # carbon shift
IPTG: 12
glc: 21-27
"""


def objects():
    return ConditionSchedule(
        [
            Condition("glc", 0, 6),
            Condition("lac", 6, 21),
            Event("IPTG", 12),
            Condition("glc", 21, 27),
        ]
    )


def test_text_tuples_and_objects_are_equal():
    tuples = ConditionSchedule(
        [("glc", 0, 6), ("lac", 6, 21), ("IPTG", 12), ("glc", 21, 27)]
    )
    assert parse_schedule(TEXT) == objects() == tuples


def test_single_time_is_an_event_and_takes_no_colour():
    s = parse_schedule(TEXT)
    assert s.events == [Event("IPTG", 12.0)]
    assert [c.label for c in s.conditions] == ["glc", "lac", "glc"]
    assert set(s.colors()) == {"glc", "lac"}


def test_repeated_label_gets_one_colour_in_order_of_appearance():
    colors = objects().colors()
    assert colors == {"glc": CONDITION_COLORS[0], "lac": CONDITION_COLORS[1]}


def test_overlap_goes_to_second_lane_and_touching_spans_share_one():
    s = parse_schedule("lac: 6-21\npulse: 12-13.5\nglc: 21-27\nglc: 0-6")
    lanes = dict(
        zip([c.label + str(c.start) for c in s.conditions], s.lanes(), strict=True)
    )
    assert lanes == {"glc0.0": 0, "lac6.0": 0, "pulse12.0": 1, "glc21.0": 0}


def test_gap_is_allowed():
    s = parse_schedule("glc: 0-6\nlac: 8-21")
    assert s.lanes() == [0, 0]


@pytest.mark.parametrize(
    "text, msg",
    [
        ("glc 0-6", "line 1"),
        ("glc: 0-6\nlac: 9-8", "line 2"),
        ("glc: abc", "line 1"),
    ],
)
def test_bad_lines_name_the_line(text, msg):
    with pytest.raises(ValueError, match=msg):
        parse_schedule(text)


def test_end_must_follow_start():
    with pytest.raises(ValueError):
        Condition("glc", 6, 6)


def test_too_many_labels_raise_but_explicit_colours_count_out():
    many = [Condition(f"c{i}", i, i + 1) for i in range(len(CONDITION_COLORS) + 1)]
    with pytest.raises(ValueError, match="palette"):
        ConditionSchedule(many).colors()
    style = PlotStyle(conditions=ConditionStyle(colors={"c0": "#123456"}))
    assert ConditionSchedule(many).colors(style)["c0"] == "#123456"


def test_colour_precedence_style_over_condition_over_palette():
    s = ConditionSchedule(
        [Condition("glc", 0, 6, color="#aaaaaa"), Condition("lac", 6, 9)]
    )
    assert s.colors()["glc"] == "#aaaaaa"
    style = PlotStyle(conditions=ConditionStyle(colors={"glc": "#bbbbbb"}))
    assert s.colors(style)["glc"] == "#bbbbbb"
    assert s.colors(style)["lac"] == CONDITION_COLORS[0]


def test_editing_returns_new_schedules():
    s = objects()
    assert len(s.add(Event("sample", 13)).events) == 2
    assert all(e.label != "IPTG" for e in s.remove("IPTG").entries)
    assert s.recolor("lac", "#010203").colors()["lac"] == "#010203"
    assert len(s.entries) == 4  # unchanged


def test_dict_round_trip_is_lossless():
    s = objects().recolor("glc", "#ffeecc")
    assert ConditionSchedule.from_dict(s.to_dict()) == s
    assert as_schedule(s.to_dict()) == s


def test_unit_conversion():
    m = objects().in_unit("min")
    assert m.unit == "min"
    assert m.conditions[1].start == pytest.approx(360)
    assert m.events[0].at == pytest.approx(720)


def test_check_range_warns_per_entry_outside():
    with pytest.warns(UserWarning):
        msgs = objects().check_range(0, 22)
    assert len(msgs) == 1 and "glc" in msgs[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert objects().check_range(0, 27 * 60, unit="min") == []


def _mpl_axes():
    fig, ax = plt.subplots(figsize=(4, 2.5))
    ax.plot([0, 27], [0, 1])
    ax.set_xlim(0, 27)
    return fig, ax


def test_matplotlib_bars_at_the_right_times():
    fig, ax = _mpl_axes()
    strip = draw_schedule(ax, objects())
    assert strip is not None
    rects = sorted((p.get_x(), p.get_x() + p.get_width()) for p in strip.patches)
    assert rects == [(0, 6), (6, 21), (21, 27)]
    texts = [t.get_text() for t in strip.texts]
    assert any(t.startswith("IPTG") for t in texts)
    plt.close(fig)


def test_matplotlib_bar_off_keeps_tint_and_lines():
    fig, ax = _mpl_axes()
    n_before = len(ax.patches) + len(ax.lines)
    assert draw_schedule(ax, objects(), bar=False) is None
    assert len(ax.patches) + len(ax.lines) > n_before
    plt.close(fig)


def test_matplotlib_none_draws_nothing():
    fig, ax = _mpl_axes()
    n = len(ax.get_children())
    assert draw_schedule(ax, None) is None
    assert len(ax.get_children()) == n
    plt.close(fig)


def _plotly_fig():
    f = go.Figure(go.Scatter(x=[0, 27], y=[0, 1]))
    f.update_layout(height=320, xaxis_range=[0, 27], margin={"t": 30})
    return f


def test_plotly_bars_at_the_same_times_and_margin_grows():
    f = add_schedule(_plotly_fig(), objects())
    bars = sorted(
        (s.x0, s.x1)
        for s in f.layout.shapes
        if s.type == "rect" and s.yref == "paper" and s.y0 > 1
    )
    assert bars == [(0, 6), (6, 21), (21, 27)]
    assert f.layout.margin.t > 30
    assert any(a.text == "▼" for a in f.layout.annotations)


def test_plotly_bar_off_reserves_no_margin():
    f = add_schedule(_plotly_fig(), objects(), bar=False, events=False)
    assert f.layout.margin.t == 30
    assert all(not (s.type == "rect" and s.y0 > 1) for s in f.layout.shapes)


def test_nearby_events_stagger_into_rows():
    s = parse_schedule("glc: 0-27\nIPTG: 12\nsample taken: 12.5")
    assert schedule_rows(s, x_range=(0, 27)) == 3
    assert schedule_rows(s, PlotStyle(conditions=ConditionStyle(bar=False))) == 0


def test_entries_fully_outside_the_plot_warn_but_partial_ones_clip_quietly():
    fig, ax = plt.subplots()
    ax.set_xlim(0, 10)
    from acia.analysis import schedule as schedule_module

    schedule_module._WARNED.clear()
    with pytest.warns(UserWarning, match=r"IPTG 50"):
        draw_schedule(ax, [("glc", 0, 6), ("lac", 6, 30), ("IPTG", 50)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the same message only once
        draw_schedule(ax, [("glc", 0, 6), ("lac", 6, 30), ("IPTG", 50)])
    ax.set_xlim(0, 27)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        draw_schedule(ax, [("glc", 0, 6), ("lac", 6, 30)])
    plt.close(fig)


def test_pint_quantities_are_converted_to_the_schedule_unit():
    from acia import Q_

    s = ConditionSchedule(
        [
            Condition("glc", Q_(0, "h"), Q_(360, "min")),
            ("lac", Q_(6, "h"), Q_(21, "h")),
            Event("IPTG", Q_(720, "min")),
        ],
        unit="h",
    )
    assert s == parse_schedule("glc: 0-6\nlac: 6-21\nIPTG: 12")


def test_drawing_twice_replaces_the_first_drawing():
    fig, ax = _mpl_axes()
    draw_schedule(ax, objects())
    n = len(ax.get_children())
    draw_schedule(ax, objects())
    assert len(ax.child_axes) == 1 and len(ax.get_children()) == n
    draw_schedule(ax, None)
    assert len(ax.child_axes) == 0
    plt.close(fig)


def test_plotly_bars_grow_the_figure_not_shrink_the_plot():
    many = parse_schedule(
        "\n".join(f"e{i}: {i * 0.1:.1f}" for i in range(12)) + "\nglc: 0-27"
    )
    f = add_schedule(_plotly_fig(), many)
    assert f.layout.height - f.layout.margin.t == 320 - 30


def _mpl_parts(**switch):
    fig, ax = _mpl_axes()
    strip = draw_schedule(ax, objects(), **switch)
    lines = [ln for ln in ax.lines if ln.get_xdata()[0] == ln.get_xdata()[-1]]
    parts = {
        "texts": len(strip.texts) if strip else 0,
        "text": " ".join(t.get_text() for t in strip.texts) if strip else "",
        "tint": len(ax.patches),
        "dashed": sum(ln.get_linestyle() != "-" for ln in lines),
        "solid": sum(ln.get_linestyle() == "-" for ln in lines),
    }
    plt.close(fig)
    return parts


def _ply_parts(**switch):
    f = add_schedule(_plotly_fig(), objects(), **switch)
    return {
        "texts": len([a for a in f.layout.annotations if a.text != "▼"]),
        "text": " ".join(a.text for a in f.layout.annotations),
        "tint": len([s for s in f.layout.shapes if s.type == "rect" and s.y0 == 0]),
        "dashed": len([s for s in f.layout.shapes if s.type == "line" and s.line.dash]),
        "solid": len(
            [s for s in f.layout.shapes if s.type == "line" and not s.line.dash]
        ),
    }


@pytest.mark.parametrize("parts", [_mpl_parts, _ply_parts])
@pytest.mark.parametrize(
    "switch, key",
    [
        ("labels", "texts"),
        ("tint", "tint"),
        ("event_lines", "dashed"),
        ("boundaries", "solid"),
    ],
)
def test_every_condition_switch_has_a_visible_effect(parts, switch, key):
    assert parts()[key] > parts(**{switch: False})[key]


@pytest.mark.parametrize("parts", [_mpl_parts, _ply_parts])
def test_durations_switch(parts):
    assert "6 h" in parts()["text"] and "6 h" not in parts(durations=False)["text"]
