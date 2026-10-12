"""Tests for :func:`acia.segm.formats.save_ctc_segmentation`.

A CTC segmentation export must span the whole movie (empty frames included, so
mask ``t`` is image ``t``), carry unique per-frame instance labels in 16 bit, and
read back through :func:`load_ctc_segmentation` with the same geometry.
"""

import numpy as np
import pytest
import tifffile
from shapely.geometry import Polygon

from acia.base import Contour, Overlay
from acia.segm.formats import load_ctc_segmentation, save_ctc_segmentation
from acia.segm.local import THWCSequenceSource


def _square(cx, cy, r=4.0):
    return np.array(
        [[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]],
        dtype=np.float32,
    )


def _source(num_frames=5):
    return THWCSequenceSource(np.zeros((num_frames, 32, 48, 1), dtype=np.uint8))


def _overlay():
    """Detections on frames 1 and 2 only; frame 1 holds two same-label cells."""
    return Overlay(
        [
            Contour(_square(10, 10), score=1.0, frame=1, id=100, label="cell"),
            Contour(_square(30, 20), score=1.0, frame=1, id=101, label="cell"),
            Contour(_square(20, 15), score=1.0, frame=2, id=70000, label=7),
        ]
    )


def test_writes_one_mask_per_image_frame(tmp_path):
    out = save_ctc_segmentation(tmp_path / "ctc", _source(), _overlay())

    files = sorted(out.glob("*.tif"))
    assert [f.name for f in files] == [f"mask{t:04d}.tif" for t in range(5)]

    masks = [tifffile.imread(f) for f in files]
    for mask in masks:
        assert mask.dtype == np.uint16
        assert mask.shape == (32, 48)
    # empty leading and trailing frames are all background
    for t in (0, 3, 4):
        assert not masks[t].any()


def test_labels_are_unique_per_frame(tmp_path):
    out = save_ctc_segmentation(tmp_path, _source(), _overlay())

    # same class label / an id beyond 16 bit must not leak into the mask
    assert set(np.unique(tifffile.imread(out / "mask0001.tif"))) == {0, 1, 2}
    assert set(np.unique(tifffile.imread(out / "mask0002.tif"))) == {0, 1}


def test_prefix(tmp_path):
    out = save_ctc_segmentation(tmp_path, _source(2), Overlay([]), prefix="man_seg")

    assert sorted(f.name for f in out.glob("*.tif")) == [
        "man_seg0000.tif",
        "man_seg0001.tif",
    ]


def test_round_trips_through_load_ctc_segmentation(tmp_path):
    overlay = _overlay()
    out = save_ctc_segmentation(tmp_path, _source(), overlay)

    loaded = load_ctc_segmentation(out)

    assert list(loaded.frames()) == list(range(5))
    for t in range(5):
        before = [Polygon(c.coordinates) for c in overlay if c.frame == t]
        after = [Polygon(c.coordinates) for c in loaded if c.frame == t]
        assert len(after) == len(before)
        for poly in before:
            best_iou = max(
                poly.intersection(p).area / poly.union(p).area for p in after
            )
            assert best_iou > 0.8


def test_frame_beyond_source_raises(tmp_path):
    overlay = Overlay([Contour(_square(10, 10), 1.0, frame=5, id=1)])

    with pytest.raises(ValueError, match="frame 5"):
        save_ctc_segmentation(tmp_path, _source(5), overlay)
