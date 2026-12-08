"""tracks_table: a tracking flattened into napari's [track_id, t, y, x] layout."""

import networkx as nx
import numpy as np

from acia.base import Contour, Overlay
from acia.tracking import tracks_table


def _square(cx, cy, frame, cid, label):
    coords = [(cx - 2, cy - 2), (cx + 2, cy - 2), (cx + 2, cy + 2), (cx - 2, cy + 2)]
    return Contour(coords, 1.0, frame, cid, label=label)


def lineage():
    """Mother (label 7) for frames 0-2 dividing into labels 8 (up) and 9 (down)."""
    conts = [_square(10 + t, 20, t, f"m{t}", 7) for t in range(3)]
    conts += [_square(14 + t, 15 - t, t, f"a{t}", 8) for t in range(3, 5)]
    conts += [_square(14 + t, 25 + t, t, f"b{t}", 9) for t in range(3, 5)]
    graph = nx.DiGraph()
    graph.add_nodes_from(c.id for c in conts)
    nx.add_path(graph, ["m0", "m1", "m2", "a3", "a4"])
    nx.add_path(graph, ["m2", "b3", "b4"])
    return Overlay(conts), graph, nx.DiGraph([(7, 8), (7, 9)])


def test_one_row_per_detection_in_napari_order():
    overlay, graph, _ = lineage()
    table = tracks_table(overlay, graph)

    assert table.data.shape == (len(overlay), 4)
    mother = table.data[table.data[:, 0] == table.data[0, 0]]
    np.testing.assert_array_equal(mother[:, 1], [0, 1, 2])
    # columns are (row, col) = (y, x), unlike acia's (x, y) centres
    np.testing.assert_allclose(mother[:, 2], [20, 20, 20])
    np.testing.assert_allclose(mother[:, 3], [10, 11, 12])


def test_cell_cycles_and_lineage_graph():
    overlay, graph, _ = lineage()
    table = tracks_table(overlay, graph)

    by_contour = dict(
        zip(table.properties["contour_id"], table.data[:, 0], strict=True)
    )
    mother, up, down = (int(by_contour[c]) for c in ("m0", "a3", "b3"))
    assert len({mother, up, down}) == 3
    assert by_contour["m2"] == mother and by_contour["a4"] == up
    assert table.graph == {up: [mother], down: [mother]}
    generation = dict(
        zip(table.properties["contour_id"], table.properties["generation"], strict=True)
    )
    assert (generation["m1"], generation["a4"], generation["b3"]) == (0, 1, 1)
    np.testing.assert_array_equal(table.track_ids, sorted({mother, up, down}))


def test_tracklet_graph_gives_label_ids():
    overlay, graph, tracklets = lineage()
    table = tracks_table(overlay, graph, tracklet_graph=tracklets)

    np.testing.assert_array_equal(table.track_ids, [7, 8, 9])
    assert table.graph == {8: [7], 9: [7]}


def test_untracked_detections_and_missing_contours_are_skipped():
    overlay, graph, _ = lineage()
    graph.add_node("ghost")  # in the graph, not the overlay
    overlay.add_contour(_square(50, 50, 0, "lonely", 99))  # not tracked
    table = tracks_table(overlay, graph)

    assert len(table) == 7
    assert "lonely" not in set(table.properties["contour_id"])


def test_empty():
    table = tracks_table(Overlay([]), nx.DiGraph())
    assert table.data.shape == (0, 4)
    assert table.graph == {}
    assert len(table.track_ids) == 0


def test_frame_gaps_are_kept():
    frames = [0, 2, 5]
    conts = [_square(10, 10, f, f"c{f}", 1) for f in frames]
    graph = nx.DiGraph()
    nx.add_path(graph, [c.id for c in conts])
    table = tracks_table(Overlay(conts), graph)
    np.testing.assert_array_equal(table.data[:, 1], frames)
