"""Tracks as a flat table in napari's ``[track_id, t, y, x]`` layout.

One table feeds both :func:`acia.viz.render_tracks` (napari-style track tails in
acia's own videos) and :mod:`acia.napari` (napari's Tracks layer). It needs no
napari install.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from acia.base import Overlay

from .output import CTCTrackingHelper


@dataclass
class TracksTable:
    """Tracks in napari's Tracks-layer format.

    Attributes:
        data: ``(N, 4)`` float array, one row per detection:
            ``[track_id, t, y, x]``, sorted by track then frame. ``t`` is the
            frame index; ``y``/``x`` are the cell centre in pixels (row, column).
        graph: ``{child_track_id: [parent_track_id]}`` for every track that
            starts at a division (napari's ``graph`` argument).
        properties: per-row arrays ``track_id``, ``frame``, ``contour_id`` and
            ``generation`` (0 for a track without parent, +1 per division).
    """

    data: np.ndarray
    graph: dict[int, list[int]] = field(default_factory=dict)
    properties: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.data)

    @property
    def track_ids(self) -> np.ndarray:
        """The distinct track ids, ascending."""
        ids: np.ndarray = np.unique(self.data[:, 0]).astype(int)
        return ids


def tracks_table(
    overlay: Overlay,
    tracking_graph: nx.DiGraph,
    *,
    tracklet_graph: nx.DiGraph | None = None,
) -> TracksTable:
    """Flatten a tracking into napari's ``[track_id, t, y, x]`` table.

    A track is one cell cycle: from birth (or the first frame) to division (or
    the last frame). Detections in ``tracking_graph`` but not in ``overlay``
    are ignored, and so are overlay contours that are not tracked.

    Args:
        overlay: the tracked detections (their centres and frames are used).
        tracking_graph: one node per detection (``cont.id``), edges from a
            detection to its successor; two successors mark a division.
        tracklet_graph: optional graph of tracklets keyed by ``cont.label``,
            as the trackers return it. When given, a track's id is the
            tracklet label, so its color matches
            :func:`acia.viz.render_tracking_mask` for the same ``seed``, and
            the lineage comes from this graph. Otherwise the cell cycles are
            numbered ``1..n`` from ``tracking_graph``.

    Returns:
        TracksTable: the table, its lineage ``graph`` and per-row properties.
    """
    lookup = {cont.id: cont for cont in overlay}
    graph = tracking_graph.subgraph(n for n in tracking_graph.nodes if n in lookup)

    if tracklet_graph is not None:
        track_of = {n: int(lookup[n].label) for n in graph.nodes}
        lineage: dict[int, list[int]] = {}
        present = set(track_of.values())
        for parent, child in tracklet_graph.edges:
            if int(child) in present and int(parent) in present:
                lineage.setdefault(int(child), []).append(int(parent))
    else:
        life_cycles = CTCTrackingHelper.compute_life_cycles(graph)
        track_of = {
            n: i + 1
            for n, i in CTCTrackingHelper.create_life_cycle_lookup(
                life_cycles  # type: ignore[arg-type]  # ids, despite its annotation
            ).items()
        }
        lineage = {}
        for life_cycle in life_cycles:
            parents = sorted({track_of[p] for p in graph.predecessors(life_cycle[0])})
            if parents:
                lineage[track_of[life_cycle[0]]] = parents

    nodes = sorted(graph.nodes, key=lambda n: (track_of[n], int(lookup[n].frame)))
    if not nodes:
        return TracksTable(
            data=np.empty((0, 4)),
            graph={},
            properties={
                "track_id": np.empty(0, dtype=int),
                "frame": np.empty(0, dtype=int),
                "contour_id": np.empty(0, dtype=object),
                "generation": np.empty(0, dtype=int),
            },
        )

    centers = np.array(
        [np.asarray(lookup[n].center, dtype=np.float64) for n in nodes]
    ).reshape(-1, 2)
    track_ids = np.array([track_of[n] for n in nodes], dtype=int)
    frames = np.array([int(lookup[n].frame) for n in nodes], dtype=int)
    # napari wants (row, column) = (y, x); acia centres are (x, y)
    data = np.column_stack([track_ids, frames, centers[:, 1], centers[:, 0]]).astype(
        np.float64
    )

    generation: dict[int, int] = {}

    def gen(track: int, seen: frozenset = frozenset()) -> int:
        if track not in generation:
            parents = [p for p in lineage.get(track, []) if p not in seen]
            generation[track] = (
                1 + max(gen(p, seen | {track}) for p in parents) if parents else 0
            )
        return generation[track]

    contour_ids = np.empty(len(nodes), dtype=object)
    contour_ids[:] = nodes
    return TracksTable(
        data=data,
        graph=lineage,
        properties={
            "track_id": track_ids,
            "frame": frames,
            "contour_id": contour_ids,
            "generation": np.array([gen(t) for t in track_ids], dtype=int),
        },
    )
