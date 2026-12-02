"""PlotStyle: precedence, derived colours, and the one-colour-one-meaning check."""

import pytest

from acia.analysis.plot_style import (
    DEFAULT_STYLE,
    OTHER_COLOR,
    ConditionStyle,
    PlotStyle,
    class_colors,
    color_clashes,
    figure_size,
    fluorescence_at,
    resolve_style,
    same_hue_family,
    selection_color,
    selection_name,
)


def test_overrides_beat_style_beat_default():
    s = PlotStyle(font_size=9)
    assert resolve_style(None) is DEFAULT_STYLE
    assert resolve_style(s).font_size == 9
    r = resolve_style(s, font_size=6, tint=False)
    assert r.font_size == 6
    assert r.conditions.tint is False and r.conditions.bar is True
    assert resolve_style(s, font_size=None).font_size == 9


def test_unknown_option_is_an_error():
    with pytest.raises(TypeError, match="colour_map"):
        resolve_style(None, colour_map="x")


def test_changing_the_scale_recolours_classes_and_violins():
    blue, green = PlotStyle(), PlotStyle(fluorescence_cmap="green")
    assert class_colors(blue, 5) != class_colors(green, 5)
    assert fluorescence_at(blue, 0.4) != fluorescence_at(green, 0.4)


def test_class_colors_go_light_to_dark_and_can_be_set():
    from acia.analysis.plot_style import _oklab

    lightness = [_oklab(c)[0] for c in class_colors(DEFAULT_STYLE, 5)]
    assert lightness == sorted(lightness, reverse=True)
    custom = PlotStyle(class_colors=["#000000", "#ffffff"])
    assert class_colors(custom, 2) == ["#000000", "#ffffff"]
    with pytest.raises(ValueError):
        class_colors(custom, 3)


def test_single_hue_matplotlib_colormaps_work():
    s = PlotStyle(fluorescence_cmap="Greens")
    assert fluorescence_at(s, 0.5).startswith("#")


@pytest.mark.parametrize("cmap", ["viridis", "jet", ["#ffffff", "#ff0000", "#0000ff"]])
def test_multi_hue_scales_raise(cmap):
    with pytest.raises(ValueError, match="single-hue"):
        PlotStyle(fluorescence_cmap=cmap)


def test_tree_classes_and_plotly_sample_the_same_scale():
    from acia.analysis.plot_style import fluorescence_cmap, plotly_colorscale

    s = PlotStyle(fluorescence_cmap="Purples")
    tree = fluorescence_cmap(s)
    for t, color in plotly_colorscale(s):
        tree_rgb = [round(v * 255) for v in tree(t)[:3]]
        scale_rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        assert max(abs(a - b) for a, b in zip(tree_rgb, scale_rgb, strict=True)) <= 1


def test_selections_past_the_palette_are_labelled_by_id():
    from acia.analysis.plot_style import INK_MUTED, selection_label

    assert selection_label(DEFAULT_STYLE, 0, 729) == "A"
    assert selection_label(DEFAULT_STYLE, 3, 729) == "729"
    assert OTHER_COLOR != INK_MUTED  # never the reference line's grey


def test_selection_colours_and_names():
    assert (
        selection_name(0) == "A"
        and selection_name(25) == "Z"
        and selection_name(26) == "AA"
    )
    assert selection_color(DEFAULT_STYLE, 5) == OTHER_COLOR


def test_figure_sizes():
    assert figure_size(PlotStyle(size="single"))[0] == pytest.approx(89 / 25.4)
    assert figure_size(PlotStyle(size="double"))[0] == pytest.approx(183 / 25.4)
    assert figure_size(PlotStyle(size=(5, 2))) == (5, 2)
    with pytest.raises(ValueError):
        figure_size(PlotStyle(size="triple"))


def test_defaults_do_not_clash():
    assert color_clashes(DEFAULT_STYLE, {"glc": "#f2d98d", "lac": "#f0bfd2"}) == []


def test_green_scale_clashes_with_aqua_selection():
    msgs = color_clashes(PlotStyle(fluorescence_cmap="green"))
    assert len(msgs) == 1 and "selection B" in msgs[0]
    # only selections actually in use count
    assert color_clashes(PlotStyle(fluorescence_cmap="green"), n_selections=1) == []


def test_pale_and_strong_green_are_the_same_hue():
    assert same_hue_family("#d3ecd3", "#0a7a14")
    assert not same_hue_family("#eb6834", "#1baf7a")
    assert not same_hue_family("#898781", "#1baf7a")  # grey carries no hue


def test_conditions_among_themselves_never_clash():
    style = PlotStyle(conditions=ConditionStyle())
    assert color_clashes(style, {"a": "#f0bfd2", "b": "#f3c4d6"}, n_selections=0) == []


def test_check_colors_off_silences_warnings():
    import warnings

    from acia.analysis.plot_style import warn_color_clashes

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_color_clashes(PlotStyle(fluorescence_cmap="green", check_colors=False))
    with pytest.warns(UserWarning):
        warn_color_clashes(PlotStyle(fluorescence_cmap="green"))
