"""acia.napari: the napari bridge. napari itself is optional."""

import sys

import networkx as nx
import numpy as np
import pytest

from acia.base import Contour, Overlay
from acia.napari import to_napari_tracks, view_tracking


def _tracking():
    conts = [
        Contour([(t, 0), (t + 2, 0), (t + 2, 2), (t, 2)], 1.0, t, f"c{t}", label=1)
        for t in range(3)
    ]
    graph = nx.DiGraph()
    nx.add_path(graph, [c.id for c in conts])
    return Overlay(conts), graph


def test_to_napari_tracks_needs_no_napari():
    overlay, graph = _tracking()
    data, properties, lineage = to_napari_tracks(overlay, graph)

    assert data.shape == (3, 4)
    np.testing.assert_array_equal(data[:, 1], [0, 1, 2])
    assert "contour_id" not in properties  # napari colors by numeric properties
    assert set(properties) == {"track_id", "frame", "generation"}
    assert lineage == {}


def test_view_tracking_without_napari_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "napari", None)
    overlay, graph = _tracking()
    with pytest.raises(ImportError, match=r"acia\[napari\]"):
        view_tracking(np.zeros((3, 4, 4)), overlay, graph)


def test_unknown_mode():
    overlay, graph = _tracking()
    with pytest.raises(ValueError, match="mode"):
        view_tracking(np.zeros((3, 4, 4)), overlay, graph, mode="3d")
