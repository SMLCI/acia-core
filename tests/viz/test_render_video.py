"""Tests for :func:`acia.viz.render_video`'s two backends (PyAV and imageio).

The PyAV tests need ``av`` (``pip install acia[video]``) and are skipped without
it. Nothing here needs a GPU: where NVENC is unusable, the automatic codec
choice must fall back to libx264, and that fallback is what most of these
exercise on a CI runner.
"""

import numpy as np
import pytest

import acia.viz as viz
from acia.segm.local import InMemorySequenceSource
from acia.viz import render_video

# encodes real video files through libav*/ffmpeg
pytestmark = pytest.mark.integration

GREY = 100


def _source(t=6, h=64, w=96, value=GREY, dtype=np.uint8):
    return InMemorySequenceSource(np.full((t, h, w, 3), value, dtype=dtype))


def _decode(path):
    """(codec name, list of decoded RGB frames) via PyAV."""
    av = pytest.importorskip("av")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
        return stream.codec_context.name, stream.codec_context.pix_fmt, frames


# --- PyAV backend -------------------------------------------------------------


def test_pyav_auto_writes_every_frame_as_browser_playable_h264(tmp_path):
    pytest.importorskip("av")
    out = tmp_path / "auto.mp4"
    render_video(_source(t=7), str(out), backend="pyav")

    codec, pix_fmt, frames = _decode(out)
    assert codec == "h264"  # h264_nvenc and libx264 both decode as h264
    assert pix_fmt == "yuv420p"
    assert len(frames) == 7
    assert frames[0].shape == (64, 96, 3)
    assert abs(float(frames[3].mean()) - GREY) < 3  # content survives encoding


def test_pyav_pads_odd_sizes_instead_of_stretching(tmp_path):
    pytest.importorskip("av")
    out = tmp_path / "odd.mp4"
    render_video(_source(h=51, w=75), str(out), backend="pyav", macro_block_size=2)

    _, _, frames = _decode(out)
    assert frames[0].shape == (52, 76, 3)
    # the original area keeps its value (not resampled) ...
    assert abs(float(frames[0][:48, :72].mean()) - GREY) < 3
    # ... and the added row/column is black padding
    assert float(frames[0][-1, :72].mean()) < GREY / 2
    assert float(frames[0][:48, -1].mean()) < GREY / 2


def test_pyav_converts_non_uint8_frames(tmp_path):
    pytest.importorskip("av")
    out = tmp_path / "u16.mp4"
    render_video(_source(value=40000, dtype=np.uint16), str(out), backend="pyav")
    _, _, frames = _decode(out)
    assert len(frames) == 6


def test_pyav_explicit_codec_is_used(tmp_path):
    pytest.importorskip("av")
    out = tmp_path / "x264.mp4"
    used = viz._render_video_pyav(_source(), str(out), 10, "libx264", "yuv420p", 2)
    assert used == "libx264"


def test_auto_codec_falls_back_when_gpu_encoder_cannot_open(tmp_path, monkeypatch):
    pytest.importorskip("av")
    real_open = viz._open_pyav_stream

    def nvenc_unusable(filename, codec, *args):
        if codec.endswith("_nvenc"):
            raise RuntimeError("simulated: no NVENC device")
        return real_open(filename, codec, *args)

    monkeypatch.setattr(viz, "_open_pyav_stream", nvenc_unusable)
    out = tmp_path / "fallback.mp4"
    used = viz._render_video_pyav(_source(), str(out), 10, None, "yuv420p", 2)
    assert used == "libx264"
    assert len(_decode(out)[2]) == 6


def test_auto_codec_skips_codecs_missing_from_the_build(tmp_path, monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setattr(viz, "_AUTO_CODECS", ("no_such_codec_xyz", "libx264"))
    out = tmp_path / "missing.mp4"
    used = viz._render_video_pyav(_source(), str(out), 10, None, "yuv420p", 2)
    assert used == "libx264"


def test_unusable_explicit_codec_raises_with_reason(tmp_path):
    pytest.importorskip("av")
    with pytest.raises(RuntimeError, match="no_such_codec_xyz"):
        render_video(
            _source(),
            str(tmp_path / "x.mp4"),
            codec="no_such_codec_xyz",
            backend="pyav",
        )


def test_empty_source_raises(tmp_path):
    pytest.importorskip("av")
    empty = InMemorySequenceSource(np.zeros((0, 8, 8, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="no frames"):
        render_video(empty, str(tmp_path / "e.mp4"), backend="pyav")


# --- backend selection / imageio ----------------------------------------------


def test_imageio_backend_still_works(tmp_path):
    out = tmp_path / "imageio.mp4"
    render_video(_source(t=5), str(out), backend="imageio")

    import imageio.v2 as iio

    # count_frames() asks ffmpeg to count; iterating the reader instead
    # raises MemoryError on such a short clip (imageio-ffmpeg reader quirk).
    with iio.get_reader(str(out)) as reader:
        assert reader.count_frames() == 5
        assert reader.get_data(0).shape == (64, 96, 3)


def test_ffmpeg_params_select_imageio_under_auto(tmp_path, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("PyAV backend used despite ffmpeg_params")

    monkeypatch.setattr(viz, "_render_video_pyav", must_not_run)
    render_video(_source(), str(tmp_path / "p.mp4"), ffmpeg_params=["-crf", "30"])


def test_ffmpeg_params_with_pyav_backend_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="imageio"):
        render_video(
            _source(),
            str(tmp_path / "p.mp4"),
            backend="pyav",
            ffmpeg_params=["-crf", "30"],
        )


def test_unknown_backend_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="backend"):
        render_video(_source(), str(tmp_path / "b.mp4"), backend="gstreamer")
