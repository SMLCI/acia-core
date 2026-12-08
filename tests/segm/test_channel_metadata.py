"""Channel names and sparse-channel frames survive a TIFF round trip and reach
the analysis: a channel not imaged at a frame is NaN, never a measured zero."""

import numpy as np
import pytest

from acia.analysis import ExtractorExecutor, FluorescenceEx, IdEx
from acia.base import (
    Contour,
    Overlay,
    acquired_channels,
    channel_index,
    source_channel_names,
    unique_channel_names,
)
from acia.segm.local import THWCSequenceSource
from acia.segm.open import open_sequence
from acia.segm.tiff_export import save_tiff_stack
from acia.viz import _to_uint8_rgb

T, H, W = 4, 12, 16


def _stack(n_channels: int) -> np.ndarray:
    stack = np.zeros((T, H, W, n_channels), dtype=np.uint16)
    for c in range(n_channels):
        stack[..., c] = 100 * (c + 1)
    return stack


def _sparse_source(names=("Phase", "GFP", "RFP")) -> THWCSequenceSource:
    """GFP imaged at even frames, RFP never; the gaps are zero-filled."""
    stack = _stack(3)
    mask = np.ones((T, 3), dtype=bool)
    mask[1::2, 1] = False
    mask[:, 2] = False
    stack[~mask[:, None, None, :].repeat(H, 1).repeat(W, 2)] = 0
    return THWCSequenceSource(
        stack, pixel_size="0.1 um", channel_names=list(names), channels_acquired=mask
    )


def _overlay() -> Overlay:
    square = [[2, 2], [10, 2], [10, 9], [2, 9]]
    return Overlay([Contour(square, -1, frame=t, id=t) for t in range(T)])


@pytest.mark.parametrize("ome", [False, True])
def test_names_and_acquired_frames_round_trip(tmp_path, ome):
    path = save_tiff_stack(_sparse_source(), tmp_path / "roi.tif", ome=ome)

    sf = open_sequence(path)
    assert sf.metadata.channels == ["Phase", "GFP", "RFP"]
    roi = sf.position(0)
    assert [roi.channels_present(t) for t in range(T)] == [
        [True, t % 2 == 0, False] for t in range(T)
    ]
    # materialize/to_channel keep both, as the pipeline notebooks use them
    mem = roi.materialize()
    assert mem.channel_names == ["Phase", "GFP", "RFP"]
    assert mem.channels_present(1) == [True, False, False]
    gfp = mem.to_channel(1)
    assert gfp.channel_names == ["GFP"]
    assert gfp.channels_present(1) == [False]
    assert gfp.pixel_size is not None


def test_a_tiff_without_a_record_has_every_channel_everywhere(tmp_path):
    path = save_tiff_stack(THWCSequenceSource(_stack(2)), tmp_path / "plain.tif")
    roi = open_sequence(path).position(0)
    assert roi.channel_names is None
    assert source_channel_names(roi) == ["ch0", "ch1"]
    assert roi.channels_present(0) == [True, True]


def test_acquired_channels_skips_never_imaged_and_excluded():
    src = _sparse_source()
    assert acquired_channels(src) == [0, 1]  # RFP never imaged
    assert acquired_channels(src, exclude=0) == [1]
    assert acquired_channels(src, exclude="phase") == [1]
    # phase-only movie: no fluorescence to report
    assert acquired_channels(THWCSequenceSource(_stack(1)), exclude=0) == []
    with pytest.raises(ValueError, match="no channel named 'DAPI'"):
        acquired_channels(src, exclude="DAPI")


def test_fluorescence_is_nan_where_the_channel_was_not_imaged():
    src = _sparse_source()
    df = ExtractorExecutor().execute(
        _overlay(),
        src,
        [IdEx(), FluorescenceEx(acquired_channels(src, exclude=0), parallel=1)],
    )
    assert "GFP" in df.columns and "RFP" not in df.columns and "Phase" not in df
    by_frame = df.set_index("id")["GFP"]
    assert by_frame[0] == 200 and by_frame[2] == 200
    assert np.isnan(by_frame[1]) and np.isnan(by_frame[3])


def test_fluorescence_channels_by_name_and_default():
    src = _sparse_source()
    df = ExtractorExecutor().execute(
        _overlay(), src, [IdEx(), FluorescenceEx(["gfp"], ["gfp_median"], parallel=1)]
    )
    assert list(df["gfp_median"].isna()) == [False, True, False, True]
    # default: every channel with data, named after the channel
    df = ExtractorExecutor().execute(
        _overlay(), src, [IdEx(), FluorescenceEx(parallel=1)]
    )
    assert {"Phase", "GFP"} <= set(df.columns) and "RFP" not in df.columns


def test_rgb_helper_shows_the_first_channel_of_any_channel_count():
    frame = np.stack([np.full((H, W), 10), np.full((H, W), 200)], -1).astype(np.uint8)
    rgb = _to_uint8_rgb(frame)
    assert rgb.shape == (H, W, 3)
    assert (rgb == 10).all()


def test_repeated_channel_names_are_told_apart_with_a_warning():
    with pytest.warns(UserWarning, match="several channels share a name"):
        names = unique_channel_names(["Phase", "EGFP", "egfp", "EGFP"])
    assert names == ["Phase", "EGFP", "egfp_2", "EGFP_3"]
    # a suffix never collides with a name the file already uses
    with pytest.warns(UserWarning):
        assert unique_channel_names(["A", "A", "A_2"]) == ["A", "A_3", "A_2"]


def test_duplicate_names_give_one_fluorescence_column_each():
    src = THWCSequenceSource(_stack(3), channel_names=["Phase", "EGFP", "EGFP"])
    with pytest.warns(UserWarning, match="several channels share a name"):
        df = ExtractorExecutor().execute(
            _overlay(), src, [IdEx(), FluorescenceEx([1, 2], parallel=1)]
        )
    assert (df["EGFP"] == 200).all() and (df["EGFP_2"] == 300).all()


def test_channels_resolve_by_index_or_name():
    src = _sparse_source()
    assert channel_index(src, 1) == 1
    assert channel_index(src, "gfp") == 1
    assert channel_index(src, " Phase ") == 0
    with pytest.raises(ValueError, match="no channel named 'DAPI'.*0: 'Phase'"):
        channel_index(src, "DAPI")
    with pytest.raises(ValueError, match="channel 5 out of range"):
        channel_index(src, 5)
