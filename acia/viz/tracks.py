"""napari-style track tails drawn into acia's own frames."""

from __future__ import annotations

import cv2
import matplotlib as mpl
import networkx as nx
import numpy as np

from acia.base import ImageSequenceSource, Overlay
from acia.tracking.tracks_table import TracksTable, tracks_table

from .rendered import RenderedSequenceSource

# cv2 draws with sub-pixel precision when coordinates are fixed point
_SHIFT = 4
_SCALE = 1 << _SHIFT


def track_colors(
    track_ids: np.ndarray,
    *,
    colormap: str | None = None,
    seed: int = 42,
    max_label: int = 0,
) -> dict[int, tuple[int, int, int]]:
    """RGB color per track id.

    Args:
        track_ids: the track ids to color.
        colormap: ``None`` draws random colors from ``seed``, the same ones
            :func:`acia.viz.render_tracking_mask` gives a label with that seed,
            so tails and filled masks match when the track ids are the tracklet
            labels. A matplotlib colormap name (e.g. ``"turbo"``, napari's
            default) spreads the ids over that colormap instead.
        seed: seed of the random colors.
        max_label: size hint for the random lookup table.

    Returns:
        ``{track_id: (r, g, b)}``.
    """
    ids = np.asarray(track_ids, dtype=int)
    if ids.size == 0:
        return {}
    if colormap is None:
        rng = np.random.default_rng(seed)
        lut = rng.integers(
            0, 256, size=(max(int(ids.max()), max_label) + 1, 3), dtype=np.uint8
        )
        return {int(i): (int(lut[i, 0]), int(lut[i, 1]), int(lut[i, 2])) for i in ids}
    cmap = mpl.colormaps[colormap]
    lo, hi = int(ids.min()), int(ids.max())
    span = max(hi - lo, 1)
    colors = {}
    for i in ids:
        r, g, b = (int(round(c * 255)) for c in cmap((i - lo) / span)[:3])
        colors[int(i)] = (r, g, b)
    return colors


def _segments(table: TracksTable, show_lineage: bool):
    """All line segments ``(x0, y0, x1, y1, t0, t1, track)`` of the table."""
    data = table.data
    tid = data[:, 0].astype(int)
    t = data[:, 1]
    x, y = data[:, 3], data[:, 2]

    # consecutive rows of the same track (the table is sorted by track, frame)
    same = tid[1:] == tid[:-1]
    seg = np.column_stack([x[:-1], y[:-1], x[1:], y[1:], t[:-1], t[1:], tid[1:]])[same]

    if show_lineage and table.graph and len(data):
        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for i, track in enumerate(tid):
            first.setdefault(track, i)
            last[track] = i
        links = [
            (
                x[last[p]],
                y[last[p]],
                x[first[c]],
                y[first[c]],
                t[last[p]],
                t[first[c]],
                c,
            )
            for c, parents in table.graph.items()
            for p in parents
            if c in first and p in last
        ]
        if links:
            seg = np.vstack([seg, np.array(links, dtype=np.float64)])

    return seg.reshape(-1, 7)


def render_tracks(
    source: ImageSequenceSource,
    overlay: Overlay,
    tracking_graph: nx.DiGraph,
    *,
    tracklet_graph: nx.DiGraph | None = None,
    tail_length: int = 30,
    head_length: int = 0,
    tail_width: int = 2,
    colormap: str | None = None,
    fade: bool = True,
    show_lineage: bool = True,
    seed: int = 42,
) -> RenderedSequenceSource:
    """Draw napari-style track tails: each cell's recent path, fading out.

    At frame ``t`` every track segment between ``t - tail_length`` and
    ``t + head_length`` is drawn, one color per track (cell cycle). A tail
    keeps fading out after its track ended, as in napari's Tracks layer.
    Chains with the other renderers, e.g.
    ``render_tracks(render_tracking_mask(source, overlay), overlay, graph)``.

    Args:
        source: the frames to draw on.
        overlay: the tracked detections (their centres are the track points).
        tracking_graph: one node per detection, edges to successors.
        tracklet_graph: optional tracklet graph keyed by ``cont.label`` (as the
            trackers return it). Track ids are then the tracklet labels, so
            with ``colormap=None`` a tail has the color
            :func:`~acia.viz.render_tracking_mask` gives that cell with the same
            ``seed``. See :func:`acia.tracking.tracks_table`.
        tail_length: frames of history to show (napari's ``tail_length``).
        head_length: frames of future to show (napari's ``head_length``).
        tail_width: line width in pixels.
        colormap: ``None`` for seeded random colors (matching the masks), or a
            matplotlib colormap name, e.g. ``"turbo"`` for napari's look.
        fade: fade the tail (and head) out towards its far end.
        show_lineage: connect the daughters' tracks to the mother's at a
            division.
        seed: seed of the random colors.

    Returns:
        RenderedSequenceSource: lazy TxHxWx3 sequence, frames drawn on access.
    """
    from acia.viz import _to_uint8_rgb  # acia.viz imports this module

    if tail_length < 0 or head_length < 0:
        raise ValueError("tail_length and head_length must not be negative")

    table = tracks_table(overlay, tracking_graph, tracklet_graph=tracklet_graph)
    max_label = max((int(c.label) for c in overlay if c.label is not None), default=0)
    colors = track_colors(
        table.track_ids, colormap=colormap, seed=seed, max_label=max_label
    )

    seg = _segments(table, show_lineage)
    seg = seg[np.argsort(seg[:, 4], kind="stable")]
    t0_sorted = seg[:, 4]
    points = np.round(seg[:, :4] * _SCALE).astype(np.int64)
    # colors by track index 1..n (0 = no track), as a lookup table
    index_of = {track: i + 1 for i, track in enumerate(colors)}
    seg_track = np.array([index_of[int(t)] for t in seg[:, 6]], dtype=np.int64)
    color_lut = np.zeros((len(colors) + 1, 3), dtype=np.float32)
    for track, i in index_of.items():
        color_lut[i] = colors[track]
    pad = tail_width + 2
    fringe_kernel = np.ones((3, 3), dtype=np.uint8)

    def draw_frame(raw: np.ndarray, contours: list, frame: int) -> np.ndarray:
        image = _to_uint8_rgb(raw)
        lo = np.searchsorted(t0_sorted, frame - tail_length, side="left")
        hi = np.searchsorted(t0_sorted, frame + head_length, side="right")
        idx = np.arange(lo, hi)
        idx = idx[seg[idx, 5] <= frame + head_length]
        if idx.size == 0:
            return image

        t0, t1 = seg[idx, 4], seg[idx, 5]
        # how far a segment is from now, in frames: 0 for one that ends at
        # (or spans) the current frame, growing into the past and the future
        past = t1 <= frame
        age = np.where(past, frame - t1, np.maximum(t0 - frame, 0))
        if fade:
            reach = np.where(past, tail_length, head_length) + 1
            opacity = np.clip(1.0 - age / reach, 0.0, 1.0)
        else:
            opacity = np.ones(idx.size)
        level = np.rint(255 * opacity).astype(np.int64)

        h, w = image.shape[:2]
        pts = points[idx]
        x_px = pts[:, [0, 2]] // _SCALE
        y_px = pts[:, [1, 3]] // _SCALE
        x_lo = max(int(x_px.min()) - pad, 0)
        x_hi = min(int(x_px.max()) + pad + 1, w)
        y_lo = max(int(y_px.min()) - pad, 0)
        y_hi = min(int(y_px.max()) + pad + 1, h)
        if x_lo >= x_hi or y_lo >= y_hi:
            return image
        offset = np.array([x_lo, y_lo, x_lo, y_lo]) * _SCALE
        lines = (pts - offset).astype(np.int32).reshape(-1, 2, 2)
        shape = (y_hi - y_lo, x_hi - x_lo)

        # Coverage: one anti-aliased call per opacity level, faintest (oldest)
        # first so the newest segments end up on top.
        alpha_layer = np.zeros(shape, dtype=np.uint8)
        for value in np.unique(level):
            cv2.polylines(
                alpha_layer,
                list(lines[level == value]),
                False,
                int(value),
                tail_width,
                cv2.LINE_AA,
                _SHIFT,
            )

        # Which track owns a pixel: one aliased call per track, the track with
        # the oldest newest segment first. The anti-aliased fringe just outside
        # those strokes takes its nearest track by dilation, so colors never
        # blend towards black and never bleed across a track's core.
        owner = seg_track[idx]
        order = np.lexsort((age, owner))
        groups = np.split(order, np.flatnonzero(np.diff(owner[order])) + 1)
        groups.sort(key=lambda g: -age[g].min())
        id_layer = np.zeros(shape, dtype=np.float32)
        for group in groups:
            cv2.polylines(
                id_layer,
                list(lines[group]),
                False,
                float(owner[group[0]]),
                tail_width,
                cv2.LINE_8,
                _SHIFT,
            )
        ys, xs = np.nonzero(alpha_layer)
        owners = id_layer[ys, xs]
        fringe = owners == 0
        if fringe.any():
            grown = cv2.dilate(id_layer, fringe_kernel, iterations=2)
            owners[fringe] = grown[ys[fringe], xs[fringe]]

        # blend only the drawn pixels: frame + (color - frame) * coverage
        region = image[y_lo:y_hi, x_lo:x_hi]
        a = alpha_layer[ys, xs].astype(np.float32)[:, None] / 255.0
        under = region[ys, xs].astype(np.float32)
        blended = under + (color_lut[owners.astype(np.int64)] - under) * a
        region[ys, xs] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return image

    return RenderedSequenceSource(source, overlay, draw_frame, pass_frame=True)
