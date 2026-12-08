"""Each Plotly twin plots exactly the numbers its matplotlib figure plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from acia.analysis.fluorescence import (
    descendant_band,
    distribution_bins,
    plot_class_shares,
    plot_fluorescence_distribution,
    plot_fluorescence_lineage,
    plot_selected_traces,
)
from acia.analysis.fluorescence_interactive import (
    lineage_segments,
    plot_class_shares_interactive,
    plot_fluorescence_distribution_interactive,
    plot_fluorescence_lineage_interactive,
    plot_selected_traces_interactive,
)
from acia.analysis.schedule import parse_schedule
from acia.tracking.utils import prune_lineage
from tests.analysis.test_fluorescence import lineage

SCHED = parse_schedule("glc: 0-0.25\nlac: 0.25-1\nIPTG: 0.5")


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_ancestor_traces_match():
    fl, g = lineage()
    mpl = plot_selected_traces(fl, g, [5, 3], reference=False)
    ply = plot_selected_traces_interactive(fl, g, [5, 3], reference=False)
    for line, trace in zip(mpl.axes[0].get_lines(), ply.data, strict=True):
        np.testing.assert_allclose(line.get_xdata(), trace.x)
        np.testing.assert_allclose(line.get_ydata(), trace.y)
        assert line.get_color() == trace.line.color


def test_descendant_medians_match():
    fl, g = lineage()
    mpl = plot_selected_traces(fl, g, [1], mode="descendants", reference=False)
    ply = plot_selected_traces_interactive(
        fl, g, [1], mode="descendants", reference=False
    )
    median = [t for t in ply.data if t.name and "descendants" in t.name][0]
    np.testing.assert_allclose(mpl.axes[0].get_lines()[0].get_ydata(), median.y)


def test_class_shares_match():
    fl, _ = lineage()
    mpl = plot_class_shares(fl, bin="15 min", classes=3)
    ply = plot_class_shares_interactive(fl, bin="15 min", classes=3)
    heights = [r.get_height() for r in mpl.axes[0].patches]
    np.testing.assert_allclose(heights, np.concatenate([t.y for t in ply.data]))
    assert ply.layout.meta["class_edges"] == mpl.acia_class_edges


def test_distribution_values_match():
    fl, _ = lineage()
    mpl = plot_fluorescence_distribution(fl, bin="15 min", min_n=3, kind="box")
    ply = plot_fluorescence_distribution_interactive(
        fl, bin="15 min", min_n=3, kind="box"
    )
    n_boxes = len([p for p in mpl.axes[0].patches])
    assert n_boxes == len(set(ply.data[0].x)) == 3  # the first bin has 1 cell
    bins = distribution_bins(fl, "15 min", min_n=3)
    x, y = np.asarray(ply.data[0].x), np.asarray(ply.data[0].y)
    for _, b in bins[bins["values"].map(len) > 0].iterrows():
        at = np.isclose(x, b["center"] / 60)
        np.testing.assert_allclose(np.sort(y[at]), np.sort(b["values"]))


def test_descendant_band_matches():
    fl, g = lineage()
    mpl = plot_selected_traces(fl, g, [1], mode="descendants", reference=False)
    ply = plot_selected_traces_interactive(
        fl, g, [1], mode="descendants", reference=False
    )
    band = mpl.axes[0].collections[0].get_paths()[0].vertices[:, 1]
    lo, hi = ply.data[0], ply.data[1]
    bd = descendant_band(fl, g, 1)
    np.testing.assert_allclose(lo.y, bd["lo"])
    np.testing.assert_allclose(hi.y, bd["hi"])
    # the matplotlib band polygon runs along exactly the same lo and hi values
    assert set(np.round(band, 9)) == set(np.round(np.r_[bd["lo"], bd["hi"]], 9))


def test_lineage_points_match_the_table():
    fl, g = lineage()
    seg = lineage_segments(fl, g)
    assert len(seg["points"]["x"]) == len(fl)
    ply = plot_fluorescence_lineage_interactive(fl, g)
    mpl = plot_fluorescence_lineage(fl, g)
    marker = [t for t in ply.data if t.mode == "markers"][0]
    assert sorted(marker.marker.color) == sorted(fl["gfp"])
    assert mpl.axes


@pytest.mark.parametrize("siblings", ["stub", "hide", "collapse"])
def test_pruned_lineage_interactive(siblings):
    fl, g = lineage()
    fig = plot_fluorescence_lineage_interactive(
        fl, prune_lineage(g, [4], siblings=siblings), schedule=SCHED
    )
    texts = [a.text for a in fig.layout.annotations]
    assert "A" in texts
    assert any(t.startswith("▸") for t in texts) == (siblings == "collapse")


def test_schedule_and_style_switches_reach_plotly():
    fl, g = lineage()
    with_bar = plot_selected_traces_interactive(fl, g, [5], schedule=SCHED)
    without = plot_selected_traces_interactive(fl, g, [5], schedule=SCHED, bar=False)
    assert with_bar.layout.margin.t > without.layout.margin.t
    green = plot_class_shares_interactive(
        fl, bin="15 min", classes=3, fluorescence_cmap="green", check_colors=False
    )
    blue = plot_class_shares_interactive(fl, bin="15 min", classes=3)
    assert green.data[0].marker.color != blue.data[0].marker.color
