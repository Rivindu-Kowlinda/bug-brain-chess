from __future__ import annotations

import copy
from collections import Counter

import numpy as np

from .graph import ConnectomeGraph


def degree_preserving_rewire(
    graph: ConnectomeGraph,
    *,
    swaps_per_edge: float = 1.0,
    seed: int = 7202026,
) -> ConnectomeGraph:
    """Create a directed double-edge-swap baseline preserving in/out degree.

    Node IDs and annotations are retained solely to make interfaces and rendering
    comparable. The rewired topology is engineered and is never labelled MaleCNS.
    Biological weights are permuted with edge rows, so their distribution is
    preserved but their new placement is not biological.
    """

    edges = graph.edge_index.copy()
    edge_count = graph.edge_count
    target_swaps = max(0, int(edge_count * swaps_per_edge))
    if target_swaps == 0:
        target_swaps = 1
    rng = np.random.default_rng(seed)
    occupied = Counter((int(source), int(target)) for source, target in edges.T)
    completed = 0
    attempts = 0
    max_attempts = max(target_swaps * 20, 100)
    while completed < target_swaps and attempts < max_attempts:
        attempts += 1
        first, second = rng.integers(0, edge_count, size=2)
        if first == second:
            continue
        source_a, target_a = (int(edges[0, first]), int(edges[1, first]))
        source_b, target_b = (int(edges[0, second]), int(edges[1, second]))
        new_a = (source_a, target_b)
        new_b = (source_b, target_a)
        if source_a == target_b or source_b == target_a or new_a == new_b:
            continue
        if occupied[new_a] or occupied[new_b]:
            continue
        occupied[(source_a, target_a)] -= 1
        occupied[(source_b, target_b)] -= 1
        edges[1, first] = target_b
        edges[1, second] = target_a
        occupied[new_a] += 1
        occupied[new_b] += 1
        completed += 1
    metadata = copy.deepcopy(graph.metadata)
    metadata.update(
        {
            "dataset": "engineered-degree-preserving-rewire",
            "synthetic": True,
            "biological": False,
            "provenance_verified": False,
            "provenance_status": "explicit_engineered_baseline",
            "baseline_of": graph.dataset_id,
            "rewire_seed": seed,
            "requested_swaps": target_swaps,
            "completed_swaps": completed,
            "warning": "ENGINEERED BASELINE; topology is not biological MaleCNS",
        }
    )
    edge_sign = graph.edge_sign.copy() if graph.edge_sign is not None else None
    signed = graph.edge_signed_weight.copy() if graph.edge_signed_weight is not None else None
    return ConnectomeGraph(
        node_ids=graph.node_ids.copy(),
        edge_index=edges,
        edge_weight=graph.edge_weight.copy(),
        coordinates=graph.coordinates.copy(),
        region_ids=graph.region_ids.copy(),
        region_names=graph.region_names.copy(),
        metadata=metadata,
        source_path=None,
        neuron_types=graph.neuron_types.copy() if graph.neuron_types is not None else None,
        superclasses=graph.superclasses.copy() if graph.superclasses is not None else None,
        input_mask=graph.input_mask.copy() if graph.input_mask is not None else None,
        output_mask=graph.output_mask.copy() if graph.output_mask is not None else None,
        edge_sign=edge_sign,
        edge_signed_weight=signed,
    )
