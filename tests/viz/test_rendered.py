"""The overlay renderers draw lazily, one frame at a time."""

import networkx as nx
import numpy as np
import pytest

from acia.base import ImageSequenceSource
from acia.segm.formats import overlay_from_masks
from acia.segm.local import LocalImage, THWCSequenceSource
from acia.viz import (
    RenderedSequenceSource,
    render_segmentation_mask,
    render_tracking,
    render_tracking_mask,
    render_tracks,
)


class _Counting(ImageSequenceSource):
    """Records which frames were read."""

    def __init__(self, stack):
        self.stack = stack
        self.reads = []

    def get_frame(self, frame):
        self.reads.append(frame)
        return LocalImage(self.stack[frame])

    @property
    def size_t(self):
        return len(self.stack)


def _movie():
    masks = np.zeros((3, 20, 24), dtype=np.uint16)
    masks[1:, 5:10, 5:10] = 1
    return overlay_from_masks(masks), np.full((3, 20, 24, 3), 50, dtype=np.uint8)


def _lineage(source, overlay):
    graph = nx.DiGraph()
    graph.add_nodes_from(c.id for c in overlay)
    nx.add_path(graph, [c.id for c in overlay])
    return render_tracking(source, overlay, graph)


def _tails(source, overlay):
    graph = nx.DiGraph()
    graph.add_nodes_from(c.id for c in overlay)
    nx.add_path(graph, [c.id for c in overlay])
    return render_tracks(source, overlay, graph)


RENDERERS = pytest.mark.parametrize(
    "render", [render_segmentation_mask, render_tracking_mask, _lineage, _tails]
)


@RENDERERS
def test_frames_are_drawn_on_access_only(render):
    overlay, stack = _movie()
    source = _Counting(stack)

    out = render(source, overlay)
    assert source.reads == []

    out.get_frame(2)
    assert source.reads == [2]


@RENDERERS
def test_shape_and_stack(render):
    overlay, stack = _movie()
    pristine = stack.copy()
    out = render(THWCSequenceSource(stack), overlay)

    assert isinstance(out, RenderedSequenceSource)
    assert (out.size_t, out.size_h, out.size_w, out.size_c) == (3, 20, 24, 3)
    frames = np.stack([im.raw for im in out])
    np.testing.assert_array_equal(out.materialize().image_stack, frames)
    np.testing.assert_array_equal(out.image_stack, frames)
    np.testing.assert_array_equal(out[-1].raw, frames[2])
    np.testing.assert_array_equal(stack, pristine)
    with pytest.raises(IndexError):
        out.get_frame(3)


@RENDERERS
def test_accepts_plain_images(render):
    overlay, stack = _movie()
    expected = render(THWCSequenceSource(stack), overlay).image_stack

    np.testing.assert_array_equal(render(stack, overlay).image_stack, expected)
    images = [LocalImage(frame) for frame in stack]
    np.testing.assert_array_equal(render(images, overlay).image_stack, expected)


def test_calibration_is_forwarded():
    overlay, stack = _movie()
    source = THWCSequenceSource(
        stack, pixel_size="0.1 micrometer", frame_interval="5 minute"
    )
    out = render_segmentation_mask(source, overlay)

    assert out.pixel_size == source.pixel_size
    assert list(out.timepoints) == list(source.timepoints)
    assert out.with_pixel_size("1 micrometer").pixel_size.magnitude == 1


def test_overlay_changes_after_rendering_keep_the_frame_assignment():
    overlay, stack = _movie()
    out = render_segmentation_mask(THWCSequenceSource(stack), overlay, alpha=0.0)
    before = out.image_stack
    overlay.contours.clear()
    np.testing.assert_array_equal(out.image_stack, before)
