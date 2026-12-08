"""prune_lineage: keep cells, ancestors, descendants, and the three sibling modes."""

import networkx as nx
import numpy as np
import pytest

from acia import Q_
from acia.tracking.utils import prune_lineage


def tree():
    """
    1 ── 2 ── 4 ── 8
    │    │    └─ 9
    │    └─ 5
    └─ 3 ── 6
         └─ 7 ── 10
              └─ 11
    each cell lives 4 frames; generation g starts at frame 4 g
    """
    g = nx.DiGraph()
    gen = {1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 3, 9: 3, 10: 3, 11: 3}
    for n, k in gen.items():
        g.add_node(n, start_frame=4 * k, end_frame=4 * k + 3)
    g.add_edges_from(
        [
            (1, 2),
            (1, 3),
            (2, 4),
            (2, 5),
            (4, 8),
            (4, 9),
            (3, 6),
            (3, 7),
            (7, 10),
            (7, 11),
        ]
    )
    return g


def roles(p):
    return {n: a["role"] for n, a in p.nodes(data=True)}


def test_ancestors_give_the_exact_founder_path():
    p = prune_lineage(tree(), [8], siblings="hide")
    assert roles(p) == {8: "kept", 4: "ancestor", 2: "ancestor", 1: "ancestor"}
    assert list(nx.topological_sort(p)) == [1, 2, 4, 8]


def test_without_ancestors_only_the_kept_cell():
    p = prune_lineage(tree(), [4], ancestors=False, siblings="hide")
    assert roles(p) == {4: "kept"}


def test_descendants_stop_after_n_generations():
    p = prune_lineage(tree(), [3], ancestors=False, descendants=1, siblings="hide")
    assert roles(p) == {3: "kept", 6: "descendant", 7: "descendant"}
    p = prune_lineage(tree(), [3], ancestors=False, descendants=True, siblings="hide")
    assert set(p) == {3, 6, 7, 10, 11}


def test_stub_keeps_exactly_one_sister_per_kept_division():
    p = prune_lineage(tree(), [8], siblings="stub")
    r = roles(p)
    assert {n for n, v in r.items() if v == "stub"} == {3, 5, 9}
    # a stub is drawn but nothing below it
    assert all(p.out_degree(n) == 0 for n in (3, 5, 9))
    assert p.has_edge(1, 3) and p.has_edge(4, 9)


def test_collapse_counts_the_hidden_subtree():
    p = prune_lineage(tree(), [8], siblings="collapse")
    collapsed = {
        n: a["n_hidden"] for n, a in p.nodes(data=True) if a["role"] == "collapsed"
    }
    assert collapsed == {3: 5, 5: 1, 9: 1}
    assert p.nodes[3]["end_frame"] == p.nodes[3]["start_frame"]


def test_keep_order_sets_the_selection_slot():
    p = prune_lineage(tree(), [10, 8])
    assert p.nodes[10]["slot"] == 0 and p.nodes[8]["slot"] == 1


def test_time_window_clips_and_drops():
    t = Q_(np.arange(16) * 15.0, "minute")  # 4 frames = 1 h
    with pytest.warns(UserWarning, match=r"cells \[8\] lie outside"):
        p = prune_lineage(
            tree(), [8], siblings="hide", time_window=(1, 2.5), timepoints=t
        )
    assert set(p) == {2, 4}  # 1 ends before 1 h, 8 starts after 2.5 h
    assert (p.nodes[4]["start_frame"], p.nodes[4]["end_frame"]) == (8, 10)
    with pytest.warns(UserWarning):
        plain = prune_lineage(
            tree(),
            [8],
            siblings="hide",
            time_window=(60, 150),
            timepoints=np.arange(16) * 15.0,
            time_unit="min",
        )
    assert set(plain) == {2, 4}


def test_arguments_are_recorded():
    p = prune_lineage(tree(), [8], descendants=2, siblings="collapse")
    assert p.graph["pruned"]["keep"] == [8]
    assert p.graph["pruned"]["siblings"] == "collapse"


def test_errors():
    with pytest.raises(KeyError):
        prune_lineage(tree(), [99])
    with pytest.raises(ValueError, match="siblings"):
        prune_lineage(tree(), [8], siblings="fade")
    with pytest.raises(ValueError, match="timepoints"):
        prune_lineage(tree(), [8], time_window=(0, 1))


def test_original_graph_is_untouched():
    g = tree()
    with pytest.warns(UserWarning):
        prune_lineage(
            g,
            [8],
            siblings="collapse",
            time_window=(0, 1),
            timepoints=np.arange(16) * 0.25,
        )
    assert g.nodes[3] == {"start_frame": 4, "end_frame": 7}


def test_nothing_below_a_kept_cell_without_descendants():
    # cell 2 divides into 4 and 5, but that division is not on a kept path
    for mode in ("stub", "collapse"):
        p = prune_lineage(tree(), [2], siblings=mode)
        assert set(p) == {1, 2, 3}
        assert p.nodes[3]["role"] in ("stub", "collapsed")


def test_n_hidden_counts_only_cells_inside_the_window():
    t = np.arange(16) * 0.25  # 4 frames = 1 h
    p = prune_lineage(
        tree(), [8], siblings="collapse", time_window=(0, 2.9), timepoints=t
    )
    # 3's subtree: 3, 6, 7 (frames 4-11) inside; 10, 11 (frames 12-15) outside
    assert p.nodes[3]["n_hidden"] == 3
