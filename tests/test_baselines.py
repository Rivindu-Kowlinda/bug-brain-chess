from __future__ import annotations

import numpy as np

from connectome import degree_preserving_rewire
from connectome.loader import synthetic_connectome


def test_rewire_preserves_directed_degree_and_marks_engineered():
    graph = synthetic_connectome(48, seed=3)
    rewired = degree_preserving_rewire(graph, swaps_per_edge=0.5, seed=8)
    original_out = np.bincount(graph.edge_index[0], minlength=graph.node_count)
    original_in = np.bincount(graph.edge_index[1], minlength=graph.node_count)
    rewired_out = np.bincount(rewired.edge_index[0], minlength=graph.node_count)
    rewired_in = np.bincount(rewired.edge_index[1], minlength=graph.node_count)
    np.testing.assert_array_equal(original_out, rewired_out)
    np.testing.assert_array_equal(original_in, rewired_in)
    assert rewired.is_synthetic
    assert "ENGINEERED BASELINE" in rewired.metadata["warning"]
