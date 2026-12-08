"""Per-cell fluorescence: measurement, the views' numbers, and the paper figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from acia import Q_
from acia.analysis.fluorescence import (
    ancestor_trace,
    ancestors,
    bin_width,
    cell_fluorescence,
    class_edges,
    class_shares,
    descendant_band,
    descendants,
    distribution_bins,
    lineage_layout,
    plot_class_shares,
    plot_fluorescence_distribution,
    plot_fluorescence_lineage,
    plot_selected_traces,
    population_median,
)
from acia.analysis.schedule import parse_schedule
from acia.base import Contour, Overlay
from acia.segm.local import THWCSequenceSource
from acia.tracking.utils import prune_lineage

# ---- measurement ------------------------------------------------------------------


def _square(x, y, size, frame, cid, label):
    coords = np.array(
        [(x, y), (x + size, y), (x + size, y + size), (x, y + size)], dtype=np.float32
    )
    return Contour(coords, 0.9, frame, cid, label)


class SparseSource(THWCSequenceSource):
    """Channel 1 only imaged on even frames."""

    def channels_present(self, frame):
        return [True, frame % 2 == 0]


def _measured(
    source_cls=THWCSequenceSource, channels=(0, 1), frame_interval=Q_(5, "minute")
):
    stack = np.zeros((3, 32, 32, 2), dtype=np.uint16)
    for t in range(3):
        stack[t, :16, :, 0] = 100 + t  # tracklet 7 sits top, 9 bottom
        stack[t, 16:, :, 0] = 500 + t
        stack[t, :, :, 1] = 40
    source = source_cls(stack, frame_interval=frame_interval)
    conts = []
    for t in range(3):
        conts.append(_square(4, 2, 8, t, 10 * t + 1, 7))
        conts.append(_square(4, 20, 8, t, 10 * t + 2, 9))
    return cell_fluorescence(
        Overlay(conts), source, list(channels), ["gfp", "rfp"][: len(channels)]
    )


def test_one_row_per_tracklet_and_frame_with_median_values():
    fl = _measured()
    assert list(fl.columns) == ["tracklet", "frame", "time", "gfp", "rfp"]
    assert len(fl) == 6
    t7 = fl[fl["tracklet"] == 7]
    np.testing.assert_array_equal(t7["gfp"], [100, 101, 102])
    np.testing.assert_array_equal(fl[fl["tracklet"] == 9]["gfp"], [500, 501, 502])
    np.testing.assert_allclose(t7["time"], [0, 5, 10])
    assert fl.attrs["time_unit"] == "minute"
    assert fl.attrs["channels"] == ["gfp", "rfp"]
    assert fl.attrs["background"] is None


def test_non_imaged_channel_is_nan_not_imputed():
    fl = _measured(SparseSource)
    odd = fl[fl["frame"] == 1]
    assert odd["rfp"].isna().all() and odd["gfp"].notna().all()


def test_frame_without_any_requested_channel_is_dropped():
    fl = _measured(SparseSource, channels=(1,))
    assert sorted(fl["frame"].unique()) == [0, 2]


class NoChannelCount(THWCSequenceSource):
    """A source that cannot tell how many channels it has, nor which were imaged."""

    channels_present = None  # type: ignore[assignment]

    @property
    def size_c(self):
        raise NotImplementedError


def test_source_without_channel_count_measures_every_frame():
    fl = _measured(NoChannelCount)
    assert len(fl) == 6 and fl["rfp"].notna().all()


def test_channels_by_name_and_default_to_every_acquired_channel():
    stack = np.zeros((2, 16, 16, 2), dtype=np.uint16)
    stack[..., 1] = 70
    source = THWCSequenceSource(stack, frame_interval=Q_(5, "minute"))
    ov = Overlay([_square(2, 2, 8, f, f + 1, 7) for f in range(2)])
    by_name = cell_fluorescence(ov, source, ["CH1"])  # case-insensitive
    assert by_name.attrs["channels"] == ["ch1"] and (by_name["ch1"] == 70).all()
    assert cell_fluorescence(ov, source).attrs["channels"] == ["ch0", "ch1"]
    with pytest.raises(ValueError, match="no channel named"):
        cell_fluorescence(ov, source, ["GFP"])


def test_out_of_range_channel_raises():
    with pytest.raises(ValueError, match="out of range"):
        _measured(channels=(0, 5))


def test_background_is_reserved_and_time_is_required():
    with pytest.raises(NotImplementedError):
        cell_fluorescence(
            Overlay([]),
            THWCSequenceSource(np.zeros((1, 4, 4, 1))),
            [0],
            background="ring",
        )
    with pytest.raises(ValueError, match="time-calibrated"):
        cell_fluorescence(Overlay([]), THWCSequenceSource(np.zeros((1, 4, 4, 1))), [0])


# ---- a small lineage ----------------------------------------------------------------
#
#   1 (frames 0-3) ── 2 (4-7) ── 4 (8-11)
#                  │          └─ 5 (8-11)
#                  └─ 3 (4-11)
#
# value = 10 * tracklet + frame; one frame every 5 min


def lineage():
    g = nx.DiGraph()
    spans = {1: (0, 3), 2: (4, 7), 3: (4, 11), 4: (8, 11), 5: (8, 11)}
    for n, (s, e) in spans.items():
        g.add_node(n, start_frame=s, end_frame=e)
    g.add_edges_from([(1, 2), (1, 3), (2, 4), (2, 5)])
    rows = [
        (n, f, 5.0 * f, 10.0 * n + f)
        for n, (s, e) in spans.items()
        for f in range(s, e + 1)
    ]
    fl = pd.DataFrame(rows, columns=["tracklet", "frame", "time", "gfp"])
    fl.attrs.update(time_unit="minute", channels=["gfp"], background=None)
    return fl, g


def test_ancestors_and_descendants():
    _, g = lineage()
    assert ancestors(g, 5) == [1, 2, 5]
    assert descendants(g, 1) == [1, 2, 3, 4, 5]
    assert descendants(g, 1, generations=1) == [1, 2, 3]


def test_layout_centres_mothers_between_daughters():
    _, g = lineage()
    y = lineage_layout(g)
    assert y[2] == (y[4] + y[5]) / 2
    assert y[1] == (y[2] + y[3]) / 2


def test_ancestor_trace_is_continuous_across_divisions():
    fl, g = lineage()
    tr = ancestor_trace(fl, g, 5)
    np.testing.assert_allclose(tr["time"], 5.0 * np.arange(12))
    assert list(tr["tracklet"].unique()) == [1, 2, 5]
    assert tr["value"].iloc[0] == 10 and tr["value"].iloc[-1] == 61


def test_descendant_band_counts_cells_alive():
    fl, g = lineage()
    bd = descendant_band(fl, g, 1)
    assert list(bd["n"]) == [1] * 4 + [2] * 4 + [3] * 4
    frame8 = bd[bd["time"] == 40].iloc[0]
    assert frame8["median"] == 48  # values 38 (cell 3), 48 (4), 58 (5)


def test_population_median():
    fl, _ = lineage()
    pm = population_median(fl)
    assert pm.loc[pm["time"] == 0, "median"].iloc[0] == 10


def test_class_shares_sum_to_one_and_reuse_explicit_edges():
    fl, _ = lineage()
    shares = class_shares(fl, "15 min", [25, 45])
    cols = ["class_1", "class_2", "class_3"]
    np.testing.assert_allclose(shares[cols].sum(axis=1), 1.0)
    assert shares.attrs["edges"] == [25.0, 45.0]
    # 15-min bins hold 3 frames; n counts the cells seen, n_obs their frames
    assert list(shares["n"]) == [1, 3, 4, 3]
    assert list(shares["n_obs"]) == [3, 5, 7, 9]
    np.testing.assert_allclose(shares["start"], [0, 15, 30, 45])


def test_class_edges_modes():
    fl, _ = lineage()
    assert len(class_edges(fl, 5)) == 4
    q = class_edges(fl, 4, "quantile")
    assert np.all(np.diff(q) > 0)
    with pytest.raises(ValueError):
        class_edges(fl, 3, [5, 4])


def test_bin_must_be_a_multiple_of_the_interval():
    fl, _ = lineage()
    assert bin_width(fl, "15 min") == 15
    assert bin_width(fl, Q_(1, "hour")) == 60
    with pytest.raises(ValueError, match="multiple"):
        bin_width(fl, "7 min")


def test_distribution_bins_below_min_n_are_empty():
    fl, _ = lineage()
    bins = distribution_bins(fl, "15 min", min_n=3)
    # min_n counts cells, not measurements: the first bin has 3 values of 1 cell
    assert [len(v) for v in bins["values"]] == [0, 5, 7, 9]
    assert list(bins["n"]) == [1, 3, 4, 3]


# ---- figures --------------------------------------------------------------------------

SCHED = parse_schedule("glc: 0-0.25\nlac: 0.25-1\nIPTG: 0.5")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_all_four_figures_render_with_and_without_schedule(tmp_path):
    fl, g = lineage()
    figs = [
        plot_fluorescence_lineage(fl, g, schedule=SCHED),
        plot_selected_traces(fl, g, [4, 3], schedule=SCHED),
        plot_selected_traces(fl, g, [1], mode="descendants", individual=True),
        plot_class_shares(fl, bin="15 min", classes=3, schedule=SCHED),
        plot_fluorescence_distribution(
            fl, bin="15 min", min_n=1, kind="both", schedule=SCHED
        ),
    ]
    for i, fig in enumerate(figs):
        fig.savefig(tmp_path / f"f{i}.pdf")
        fig.savefig(tmp_path / f"f{i}.svg")
        assert (tmp_path / f"f{i}.pdf").stat().st_size > 0


@pytest.mark.parametrize("kind", ["violin", "box", "both"])
def test_distribution_kinds(kind):
    fl, _ = lineage()
    fig = plot_fluorescence_distribution(fl, bin="15 min", min_n=1, kind=kind)
    assert fig.axes


def test_figures_draw_into_a_given_axes():
    fl, g = lineage()
    fig, axes = plt.subplots(2, 1)
    assert plot_selected_traces(fl, g, [5], ax=axes[0]) is fig
    assert plot_class_shares(fl, bin="15 min", classes=3, ax=axes[1]) is fig


def test_class_figure_exposes_its_edges():
    fl, _ = lineage()
    fig = plot_class_shares(fl, bin="15 min", edges=[25, 45])
    assert fig.acia_class_edges == [25.0, 45.0]


def test_bar_switch_and_colour_overrides_reach_the_figure():
    fl, g = lineage()
    with_bar = plot_selected_traces(fl, g, [5], schedule=SCHED)
    without = plot_selected_traces(fl, g, [5], schedule=SCHED, bar=False)
    assert len(with_bar.axes[0].child_axes) == 1
    assert len(without.axes[0].child_axes) == 0


def test_unknown_mode_and_kind_raise():
    fl, g = lineage()
    with pytest.raises(ValueError):
        plot_selected_traces(fl, g, [5], mode="siblings")
    with pytest.raises(ValueError):
        plot_fluorescence_distribution(fl, kind="strip")


@pytest.mark.parametrize("siblings", ["stub", "hide", "collapse"])
def test_pruned_lineages_render(siblings):
    fl, g = lineage()
    small = prune_lineage(g, [4], siblings=siblings)
    fig = plot_fluorescence_lineage(fl, small, schedule=SCHED)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert "A" in labels
    if siblings == "collapse":
        assert any(t.startswith("+") for t in labels)


# ---- review fixes ---------------------------------------------------------------------


def _coloured(fig):
    """(segments, values) of every fluorescence-coloured line in a lineage figure."""
    from matplotlib.collections import LineCollection

    out = [
        (c.get_segments(), c.get_array())
        for c in fig.axes[0].collections
        if isinstance(c, LineCollection) and c.get_array() is not None
    ]
    segs = [s for seg, _ in out for s in seg]
    vals = np.concatenate([v for _, v in out])
    return segs, vals


def test_lineage_colours_every_frame_up_to_the_division():
    fl, g = lineage()
    segs, vals = _coloured(plot_fluorescence_lineage(fl, g, time_unit="min"))
    assert sorted(vals) == sorted(fl["gfp"])  # the last frame of each cell included
    # cell 2 (frames 4-7) is coloured until its daughters are born at frame 8
    cell2 = [s for s, v in zip(segs, vals, strict=True) if 24 <= v <= 27]
    assert max(s[1][0] for s in cell2) == pytest.approx(40)


def _sparse():
    """The lineage imaged every other frame, cell 2 never measured."""
    fl, g = lineage()
    fl = fl[(fl["frame"] % 2 == 0) & (fl["tracklet"] != 2)].reset_index(drop=True)
    fl.attrs.update(time_unit="minute", channels=["gfp"], background=None)
    return fl, g


def test_sparse_imaging_keeps_the_tree_connected():
    from acia.analysis.fluorescence_interactive import lineage_segments

    fl, g = _sparse()
    seg = lineage_segments(fl, g, time_unit="min")
    # 4 mother -> daughter connectors + 5 life lines, cell 2 included
    assert seg["connectors"]["x"].count(None) == 9
    assert seg["span"][2] == pytest.approx((20, 40))
    assert plot_fluorescence_lineage(fl, g).axes


def test_collapsed_marker_sits_at_the_birth_time_without_a_measurement():
    from acia.analysis.fluorescence_interactive import lineage_segments

    fl, g = _sparse()
    fl = fl[fl["frame"] != 8]
    small = prune_lineage(g, [4], siblings="collapse")
    xs = {
        c["tracklet"]: c["x"]
        for c in lineage_segments(fl, small, time_unit="min")["collapsed"]
    }
    assert xs == {
        3: pytest.approx(20),
        5: pytest.approx(40),
    }  # frames 4 and 8, not 4 h / 8 h


def test_time_window_without_measurements_and_both_renderers_agree():
    from acia.analysis.fluorescence_interactive import (
        plot_fluorescence_lineage_interactive,
    )

    fl, g = _sparse()
    t = np.arange(12) * 5.0
    small = prune_lineage(
        g, [2], siblings="hide", time_window=(20, 35), timepoints=t, time_unit="min"
    )
    mpl = plot_fluorescence_lineage(fl, small, time_unit="min")
    ply = plot_fluorescence_lineage_interactive(fl, small, time_unit="min")
    assert mpl.axes[0].get_xlim() == pytest.approx(tuple(ply.layout.xaxis.range))
    assert mpl.axes[0].get_xlim() == pytest.approx((20, 40))


def test_single_timepoint_table_plots():
    fl, g = lineage()
    one = fl[fl["frame"] == 8].reset_index(drop=True)
    one.attrs.update(fl.attrs)
    assert plot_fluorescence_lineage(one, g).axes


def test_tied_values_merge_class_edges_and_round_trip():
    fl, _ = lineage()
    flat = fl.assign(gfp=50.0)
    flat.attrs.update(fl.attrs)
    with pytest.warns(UserWarning, match="coincide"):
        e = class_edges(flat, 5)
    assert list(e) == [50.0]
    fig = plot_class_shares(flat, bin="15 min", edges=list(e))
    assert fig.acia_class_edges == [50.0]
    with pytest.raises(ValueError, match="increasing"):
        class_shares(fl, "15 min", [45, 25])


def test_default_bins_round_up_to_the_frame_interval():
    fl, g = lineage()
    ten = fl.assign(time=fl["frame"] * 10.0)
    ten.attrs.update(fl.attrs)
    assert bin_width(ten, None, "15 min") == 20
    assert bin_width(ten, None, "60 min") == 60
    assert class_shares(ten).attrs["bin"] == 20
    with pytest.raises(ValueError, match="multiple"):
        bin_width(ten, "15 min")


def test_overlay_beyond_the_movie_and_no_channels_raise():
    stack = np.zeros((2, 8, 8, 1), dtype=np.uint16)
    source = THWCSequenceSource(stack, frame_interval=Q_(5, "minute"))
    with pytest.raises(ValueError, match="do not belong"):
        cell_fluorescence(Overlay([_square(1, 1, 3, 5, 1, 1)]), source, [0])
    with pytest.raises(ValueError, match="at least one channel"):
        cell_fluorescence(Overlay([]), source, [])


def test_fourth_selection_is_labelled_by_its_id():
    fl, g = lineage()
    fig = plot_fluorescence_lineage(fl, g, highlight=[2, 3, 4, 5])
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert {"A", "B", "C", "5"} <= set(labels)
    traces = plot_selected_traces(fl, g, [2, 3, 4, 5])
    assert "5" in [t.get_text() for t in traces.axes[0].get_legend().get_texts()]
