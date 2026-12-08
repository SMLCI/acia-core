"""Open an acia tracking in napari: in 2D, or as a 3D space-time volume.

Needs napari (``pip install acia[napari]``), which is a desktop app: this does
not run in Colab. For acia's own napari-style videos see
:func:`acia.viz.render_tracks`, which works everywhere.

In ``"spacetime"`` mode the movie becomes a volume with time as its depth
axis, and every lineage a 3D curve through it that forks at each division.
Moving napari's time slider grows the lineage through the volume; the camera
can then be animated with napari-animation (see :func:`view_tracking`).
"""

from __future__ import annotations

from typing import Any, Literal

import networkx as nx
import numpy as np

from acia.base import BaseImage, ImageSequenceSource, Overlay
from acia.tracking.tracks_table import tracks_table

_INSTALL_HINT = "napari is not installed; install it with `pip install acia[napari]`"


def _import_napari():
    try:
        import napari
    except ImportError as err:  # pragma: no cover - depends on the env
        raise ImportError(_INSTALL_HINT) from err
    return napari


def to_napari_tracks(
    overlay: Overlay,
    tracking_graph: nx.DiGraph,
    *,
    tracklet_graph: nx.DiGraph | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[int, list[int]]]:
    """The ``(data, properties, graph)`` for napari's ``add_tracks``.

    Needs no napari install: e.g. ``viewer.add_tracks(data,
    properties=properties, graph=graph)`` in your own napari session. See
    :func:`acia.tracking.tracks_table` for the arguments; the non-numeric
    ``contour_id`` property is left out because napari colors by properties.
    """
    table = tracks_table(overlay, tracking_graph, tracklet_graph=tracklet_graph)
    properties = {k: v for k, v in table.properties.items() if k != "contour_id"}
    return table.data, properties, table.graph


def _stack(images) -> np.ndarray:
    if isinstance(images, ImageSequenceSource):
        return np.stack([im.raw for im in images])
    if isinstance(images, np.ndarray):
        return images
    return np.stack([im.raw if isinstance(im, BaseImage) else im for im in images])


def _pixel_scale(images) -> tuple[float, float]:
    """``(y, x)`` pixel size in micrometers, or ``(1, 1)`` when uncalibrated."""
    size = getattr(images, "pixel_size", None)
    if size is None:
        return 1.0, 1.0
    mags = np.atleast_1d(size.to("micrometer").magnitude).astype(float)
    return (float(mags[0]), float(mags[-1]))


def _label_stack(overlay: Overlay, size_t: int, height: int, width: int):
    from acia.segm.rasterize import frame_label_mask

    by_frame: dict[int, list] = {}
    for cont in overlay:
        by_frame.setdefault(int(cont.frame), []).append(cont)
    return np.stack(
        [
            frame_label_mask(
                by_frame.get(t, []), height, width, enumerate_fallback=True
            )
            for t in range(size_t)
        ]
    )


def view_tracking(
    images: ImageSequenceSource | np.ndarray,
    overlay: Overlay,
    tracking_graph: nx.DiGraph,
    *,
    tracklet_graph: nx.DiGraph | None = None,
    mode: Literal["2d", "spacetime"] = "2d",
    labels: bool | None = None,
    tail_length: int | None = None,
    head_length: int = 0,
    time_aspect: float = 1.0,
    viewer: Any = None,
    **tracks_kwargs,
):
    """Show images, segmentation and tracks in a napari viewer.

    ``"2d"`` adds the movie, the cell labels and the tracks as napari shows
    them in 2D+t. ``"spacetime"`` stacks the frames into a volume with time as
    its depth axis, puts each track at depth = its frame (so a lineage becomes
    a forking 3D curve) and switches to the 3D view. Its time slider is set to
    the last frame, so the whole lineage shows; scrub it to grow the lineage.

    For a camera fly-through, record keyframes with napari-animation::

        from napari_animation import Animation
        animation = Animation(viewer)
        viewer.camera.angles = (0, -60, 60); animation.capture_keyframe()
        viewer.camera.angles = (0, 30, 120); animation.capture_keyframe(steps=120)
        animation.animate("lineage_3d.mp4", canvas_only=True, fps=30)

    Args:
        images: the movie, ``(T, H, W)`` or ``(T, H, W, C)``, as a source or
            array. A calibrated source's pixel size becomes the layer scale
            (micrometers).
        overlay: the tracked detections.
        tracking_graph: one node per detection, edges to successors.
        tracklet_graph: optional tracklet graph keyed by ``cont.label``; see
            :func:`acia.tracking.tracks_table`.
        mode: ``"2d"`` or ``"spacetime"``.
        labels: add the segmentation as a Labels layer. Defaults to on in 2D
            and off in space-time, where the label volume hides the tracks.
        tail_length: napari's tail length in frames. Defaults to 30 in 2D and
            the whole movie in space-time.
        head_length: napari's head length in frames.
        time_aspect: space-time only: depth of one frame, in pixels.
        viewer: add to this viewer instead of opening a new one.
        **tracks_kwargs: passed to ``viewer.add_tracks`` (e.g. ``tail_width``,
            ``color_by="generation"``, ``colormap``).

    Returns:
        napari.Viewer: the viewer.
    """
    if mode not in ("2d", "spacetime"):
        raise ValueError(f"mode must be '2d' or 'spacetime', not {mode!r}")
    napari = _import_napari()

    stack = _stack(images)
    size_t, height, width = stack.shape[:3]
    py, px = _pixel_scale(images)
    spacetime = mode == "spacetime"
    if labels is None:
        labels = not spacetime
    if tail_length is None:
        tail_length = size_t if spacetime else 30

    data, properties, graph = to_napari_tracks(
        overlay, tracking_graph, tracklet_graph=tracklet_graph
    )

    if viewer is None:
        viewer = napari.Viewer()

    image_kwargs: dict[str, Any] = {"name": "movie"}
    if stack.ndim == 4:
        if stack.shape[-1] == 3 and not spacetime:
            image_kwargs["rgb"] = True
        else:
            image_kwargs["channel_axis"] = -1

    if spacetime:
        # the movie is one volume (depth = time), tracks get the frame twice:
        # once as napari's time and once as depth inside that volume
        dz = time_aspect * py
        volume_scale = (dz, py, px)
        if stack.ndim == 4 and stack.shape[-1] == 3:
            stack = stack.mean(axis=-1).astype(stack.dtype)
            image_kwargs.pop("channel_axis", None)
        viewer.add_image(
            stack,
            scale=volume_scale,
            rendering="mip",
            blending="additive",
            **image_kwargs,
        )
        if labels:
            viewer.add_labels(
                _label_stack(overlay, size_t, height, width),
                scale=volume_scale,
                name="cells",
                opacity=0.4,
            )
        if len(data):
            data = np.column_stack([data[:, :2], data[:, 1], data[:, 2:]])
        tracks_scale: tuple[float, ...] = (1.0, dz, py, px)
    else:
        viewer.add_image(stack, scale=(1.0, py, px), **image_kwargs)
        if labels:
            viewer.add_labels(
                _label_stack(overlay, size_t, height, width),
                scale=(1.0, py, px),
                name="cells",
                opacity=0.5,
            )
        tracks_scale = (1.0, py, px)

    if len(data):
        viewer.add_tracks(
            data,
            properties=properties,
            graph=graph,
            scale=tracks_scale,
            tail_length=tail_length,
            head_length=head_length,
            name="tracks",
            **tracks_kwargs,
        )

    if spacetime:
        viewer.dims.ndisplay = 3
        viewer.dims.set_point(0, size_t - 1)
    return viewer
