"""FluorescenceExplorer, Python side: selection, toggles and the display options.

The browser side (clicks, buttons) is covered by
``test_fluorescence_explorer_esm_playwright.py``.
"""

import pytest

pytest.importorskip("anywidget")

from acia.analysis.plot_style import PlotStyle  # noqa: E402
from acia.analysis.schedule import parse_schedule  # noqa: E402
from acia.notebook import FluorescenceExplorer  # noqa: E402
from tests.analysis.test_fluorescence import lineage  # noqa: E402

SCHED = parse_schedule("glc: 0-0.25\nlac: 0.25-1\nIPTG: 0.5")


def explorer(**kwargs):
    fl, g = lineage()
    kwargs.setdefault("bin", "15 min")
    kwargs.setdefault("classes", 3)
    kwargs.setdefault("min_n", 1)
    return FluorescenceExplorer(fl, g, schedule=SCHED, **kwargs)


def names(fig):
    return [t.get("name") for t in fig["data"]]


def test_builds_all_four_figures_and_ships_plotly():
    ex = explorer()
    for trait in ("fig_lineage", "fig_traces", "fig_classes", "fig_distribution"):
        assert getattr(ex, trait)["data"]
    assert len(ex.plotly_js) > 1_000_000
    assert ex.selected == [] and ex.chips == []


def test_selecting_cells_updates_traces_lineage_and_chips():
    ex = explorer()
    before = len(ex.fig_lineage["data"])
    ex.selected = [5, 3]
    assert any(n and n.startswith("A · cell 5") for n in names(ex.fig_traces))
    assert any(n and n.startswith("B · cell 3") for n in names(ex.fig_traces))
    assert len(ex.fig_lineage["data"]) == before + 2  # one halo per selected cell
    assert [(c["id"], c["name"]) for c in ex.chips] == [(5, "A"), (3, "B")]


def test_unknown_and_repeated_ids_are_dropped():
    ex = explorer(selected=[4, 99, 4])
    assert ex.selected == [4]
    ex.selected = [1, 1, 42]
    assert ex.selected == [1]


def test_mode_and_individual_change_the_trace_panel():
    ex = explorer(selected=[1])
    ancestors = names(ex.fig_traces)
    ex.mode = "descendants"
    assert names(ex.fig_traces) != ancestors
    assert any(n and n.endswith("descendants") for n in names(ex.fig_traces))
    n_band = len(ex.fig_traces["data"])
    ex.individual = True
    assert len(ex.fig_traces["data"]) > n_band


def test_kind_switches_the_distribution():
    ex = explorer()
    assert ex.fig_distribution["data"][0]["type"] == "violin"
    ex.kind = "box"
    assert ex.fig_distribution["data"][0]["type"] == "box"


def test_display_options_are_the_style():
    ex = explorer()
    assert ex.style.conditions.bar is True
    ex.style_options = {**ex.style_options, "bar": False, "fluorescence_cmap": "green"}
    assert ex.style.conditions.bar is False
    assert ex.style.fluorescence_cmap == "green"
    shapes = ex.fig_classes["layout"].get("shapes", [])
    assert all(not (s.get("yref") == "paper" and s.get("y0", 0) > 1) for s in shapes)


def test_custom_colour_list_survives_as_custom():
    ex = explorer(style=PlotStyle(fluorescence_cmap=["#ffffff", "#226644"]))
    assert ex.style_options["fluorescence_cmap"] == "custom"
    assert ex.style.fluorescence_cmap == ["#ffffff", "#226644"]


def test_hue_clash_is_listed_not_warned():
    ex = explorer(style=PlotStyle(fluorescence_cmap="green"), selected=[5, 3])
    assert any("selection B" in m for m in ex.clashes)


def test_numpy_ids_and_arrays_are_accepted():
    import numpy as np

    ex = explorer(selected=np.array([5, 3]))
    assert ex.selected == [5, 3] and all(type(c) is int for c in ex.selected)
    ex.selected = [np.int64(4), 4.0]
    assert ex.selected == [4]
    ex.selected = np.array([1, 2])
    assert ex.selected == [1, 2]


def test_default_bins_follow_a_10_minute_interval():
    fl, g = lineage()
    ten = fl.assign(time=fl["frame"] * 10.0)
    ten.attrs.update(fl.attrs)
    ex = FluorescenceExplorer(ten, g, min_n=1)
    assert ex.fig_classes["data"]
