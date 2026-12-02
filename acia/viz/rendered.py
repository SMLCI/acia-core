"""Lazily rendered image sequences: each frame is drawn when it is asked for."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from acia.base import BaseImage, ImageSequenceSource, Overlay
from acia.notebook import JupyterVisualizationMixin
from acia.segm.local import InMemorySequenceSource, LocalImage


class RenderedSequenceSource(ImageSequenceSource, JupyterVisualizationMixin):
    """A lazy view drawing an overlay onto the frames of ``source``.

    Returned by :func:`~acia.viz.render_segmentation_mask`,
    :func:`~acia.viz.render_tracking_mask` and
    :func:`~acia.viz.render_tracking`. Frames are drawn on access and not kept,
    so rendering a movie for a video holds one frame at a time rather than a
    full ``(T, H, W, 3)`` copy. Accessing a frame again draws it again; call
    :meth:`materialize` to trade memory for that work.

    Which contours belong to which frame is fixed at construction, but the
    contours themselves and the source are referenced, not copied: changing a
    contour afterwards changes the frames drawn after that.

    Args:
        source: the frames to draw on (a source, or an iterable of images).
        overlay: contours to draw; the ``i``-th image gets those with
            ``frame == i``. Pairing by number rather than by position matters:
            an overlay may have no cells in its first frames.
        draw_frame: ``(raw_image, contours) -> HxWx3 uint8``. Must not modify
            ``raw_image``.
        pass_frame: call ``draw_frame(raw_image, contours, frame)`` instead, for
            drawings that depend on the frame index beyond its own contours
            (e.g. track tails that outlive the track).
    """

    def __init__(
        self,
        source,
        overlay: Overlay,
        draw_frame: Callable[..., np.ndarray],
        *,
        pass_frame: bool = False,
    ):
        if not isinstance(source, ImageSequenceSource):
            source = InMemorySequenceSource(
                [im.raw if isinstance(im, BaseImage) else im for im in source]
            )
        self._source = source
        self._draw_frame = draw_frame
        self._pass_frame = pass_frame
        self._by_frame: dict[int, list] = {}
        for cont in overlay.contours:
            self._by_frame.setdefault(int(cont.frame), []).append(cont)
        self._shape: tuple[int, int] | None = None

        num_images = len(source)
        beyond = sorted(f for f in self._by_frame if f >= num_images)
        if beyond:
            logging.warning(
                "The overlay has contours on %d frame(s) beyond the %d image(s) of "
                "the source (first: frame %d); they were not rendered. Does the "
                "segmentation belong to this image sequence?",
                len(beyond),
                num_images,
                beyond[0],
            )

    def get_frame(self, frame: int) -> BaseImage:
        idx = self._resolve_t_index(frame)
        raw = self._source.get_frame(idx).raw
        contours = list(self._by_frame.get(idx, []))
        drawn = (
            self._draw_frame(raw, contours, idx)
            if self._pass_frame
            else self._draw_frame(raw, contours)
        )
        return LocalImage(drawn, frame=idx)

    @property
    def image_stack(self) -> np.ndarray:
        """The whole ``(T, H, W, 3)`` movie, rendered anew on every access."""
        return self.materialize().image_stack

    def _frame_shape(self) -> tuple[int, int]:
        if self._shape is None:
            h, w = self._source.get_frame(0).raw.shape[:2]
            self._shape = (int(h), int(w))
        return self._shape

    @property
    def size_t(self) -> int:
        return len(self._source)

    @property
    def size_h(self) -> int:
        return self._frame_shape()[0]

    @property
    def size_w(self) -> int:
        return self._frame_shape()[1]

    @property
    def size_c(self) -> int:
        return 3

    @property
    def num_channels(self) -> int:
        return 3

    @property
    def timepoints(self):
        # an explicit calibration set on the view itself wins
        own = super().timepoints
        return self._source.timepoints if own is None else own

    @property
    def pixel_size(self):
        own = super().pixel_size
        return self._source.pixel_size if own is None else own
