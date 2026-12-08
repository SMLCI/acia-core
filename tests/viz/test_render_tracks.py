"""render_tracks: napari-style fading track tails."""

import networkx as nx
import numpy as np
import pytest

from acia.base import Contour, Overlay
from acia.segm.local import THWCSequenceSource
from acia.viz import RenderedSequenceSource, render_tracking_mask, render_tracks
from acia.viz.tracks import track_colors

T, H, W = 12, 40, 60


def _square(cx, cy, frame, cid, label):
    coords = [(cx - 1, cy - 1), (cx + 1, cy - 1), (cx + 1, cy + 1), (cx - 1, cy + 1)]
    return Contour(coords, 1.0, frame, cid, label=label)


def moving_cell(last_frame=5):
    """One cell moving right along y=20, 4 px per frame, until ``last_frame``."""
    conts = [_square(5 + 4 * t, 20, t, f"c{t}", 1) for t in range(last_frame + 1)]
    graph = nx.DiGraph()
    graph.add_nodes_from(c.id for c in conts)
    nx.add_path(graph, [c.id for c in conts])
    return Overlay(conts), graph


def source():
    return THWCSequenceSource(np.zeros((T, H, W, 3), dtype=np.uint8))


def drawn(frame_rgb):
    return frame_rgb.any(axis=-1)


def nearest(pixel, colors):
    """The track whose color a pixel has, by hue: a partly covered (anti-aliased)
    pixel on black is a darker shade of the same color."""
    p = np.asarray(pixel, dtype=float)

    def cosine(k):
        c = np.asarray(colors[k], dtype=float)
        return p @ c / (np.linalg.norm(p) * np.linalg.norm(c))

    return max(colors, key=cosine)


def test_lazy_rgb_frames():
    overlay, graph = moving_cell()
    out = render_tracks(source(), overlay, graph)
    assert isinstance(out, RenderedSequenceSource)
    assert (out.size_t, out.size_h, out.size_w, out.size_c) == (T, H, W, 3)
    assert out.get_frame(3).raw.dtype == np.uint8


def test_tail_covers_the_path_so_far_only():
    overlay, graph = moving_cell()
    frame = render_tracks(source(), overlay, graph, tail_length=30).get_frame(3).raw
    cols = np.nonzero(drawn(frame).any(axis=0))[0]
    # path from x=5 (frame 0) to x=17 (frame 3), nothing of frames 4-5 yet
    assert cols.min() <= 6 and 16 <= cols.max() <= 19


def test_tail_outlives_the_track_and_fades():
    overlay, graph = moving_cell(last_frame=5)
    out = render_tracks(source(), overlay, graph, tail_length=4)
    # frame 7: track ended at 5, segments ending at frames >= 3 still shown
    assert drawn(out.get_frame(7).raw).any()
    # frame 10: everything older than 4 frames is gone
    assert not drawn(out.get_frame(10).raw).any()
    # the newest segment is drawn more opaque than an older one
    frame = out.get_frame(5).raw
    newest = frame[20, 23].max()  # segment frame 4 -> 5 (x 21..25)
    older = frame[20, 15].max()  # segment frame 2 -> 3 (x 13..17)
    assert newest > older > 0


def test_no_fade_draws_full_color():
    overlay, graph = moving_cell()
    frame = (
        render_tracks(source(), overlay, graph, tail_length=4, fade=False)
        .get_frame(5)
        .raw
    )
    color = track_colors(np.array([1]))[1]
    np.testing.assert_array_equal(frame[20, 15], color)
    np.testing.assert_array_equal(frame[20, 23], color)


def test_zero_tail_draws_nothing_and_head_shows_the_future():
    overlay, graph = moving_cell()
    assert not drawn(
        render_tracks(source(), overlay, graph, tail_length=0).get_frame(3).raw
    ).any()
    frame = (
        render_tracks(source(), overlay, graph, tail_length=0, head_length=2)
        .get_frame(1)
        .raw
    )
    cols = np.nonzero(drawn(frame).any(axis=0))[0]
    assert cols.min() >= 7 and cols.max() <= 19  # frames 1 -> 3 (x 9..17)


def test_division_link_and_colors_match_the_masks():
    conts = [_square(10 + 3 * t, 20, t, f"m{t}", 1) for t in range(3)]
    # the mother ends at (16, 20); the daughters start at (19, 17) and (19, 23)
    conts += [_square(19 + 3 * t, 17 - 4 * t, 3 + t, f"a{t}", 2) for t in range(3)]
    conts += [_square(19 + 3 * t, 23 + 4 * t, 3 + t, f"b{t}", 3) for t in range(3)]
    graph = nx.DiGraph()
    nx.add_path(graph, ["m0", "m1", "m2", "a0", "a1", "a2"])
    nx.add_path(graph, ["m2", "b0", "b1", "b2"])
    overlay = Overlay(conts)
    tracklets = nx.DiGraph([(1, 2), (1, 3)])

    out = render_tracks(
        source(), overlay, graph, tracklet_graph=tracklets, fade=False, tail_width=1
    )
    frame = out.get_frame(5).raw
    colors = track_colors(np.array([1, 2, 3]), max_label=3)
    # each daughter's link from the mother's last point is in its own color,
    # and the daughters' colors do not bleed into the mother's tail
    assert nearest(frame[19, 17], colors) == 2
    assert nearest(frame[21, 17], colors) == 3
    assert [nearest(frame[20, x], colors) for x in (11, 12, 13)] == [1, 1, 1]

    # the same seed gives the masks the same colors
    masks = render_tracking_mask(source(), overlay, alpha=0.0).get_frame(0).raw
    np.testing.assert_array_equal(masks[20, 10], colors[1])

    without = render_tracks(
        source(),
        overlay,
        graph,
        tracklet_graph=tracklets,
        show_lineage=False,
        tail_width=1,
    )
    unlinked = drawn(without.get_frame(5).raw)
    assert not unlinked[19, 17] and not unlinked[21, 17]


def test_colormap():
    colors = track_colors(np.array([1, 5]), colormap="turbo")
    assert set(colors) == {1, 5}
    assert colors[1] != colors[5]


def test_negative_lengths_rejected():
    overlay, graph = moving_cell()
    with pytest.raises(ValueError):
        render_tracks(source(), overlay, graph, tail_length=-1)


def test_empty_tracking_renders_plain_frames():
    out = render_tracks(source(), Overlay([]), nx.DiGraph())
    assert not drawn(out.get_frame(0).raw).any()
