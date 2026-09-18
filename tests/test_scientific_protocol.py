from __future__ import annotations

import numpy as np
import torch

from connectome.loader import synthetic_connectome
from evaluation.scientific import (
    ExperimentBudget,
    FeedForwardPolicyProvider,
    deterministic_position_suite,
    generic_recurrent_control,
    run_scientific_comparison,
)


def test_generic_control_is_deterministic_and_capacity_matched():
    source = synthetic_connectome(32, seed=4)
    first = generic_recurrent_control(source, seed=19)
    second = generic_recurrent_control(source, seed=19)
    assert first.node_count == source.node_count
    assert first.edge_count == source.edge_count
    np.testing.assert_array_equal(first.edge_index, second.edge_index)
    np.testing.assert_array_equal(np.sort(first.edge_weight), np.sort(source.edge_weight))
    assert not np.any(first.edge_index[0] == first.edge_index[1])
    assert first.is_synthetic
    assert first.metadata["baseline_of"] == source.dataset_id
    assert "not biological MaleCNS" in first.metadata["warning"]


def test_position_suite_contains_only_valid_unique_fens():
    import chess

    fens = deterministic_position_suite(12)
    assert len(fens) == 12
    assert len(set(fens)) == len(fens)
    assert all(not chess.Board(fen).is_game_over() for fen in fens)


def test_feed_forward_bridge_changes_context_and_backpropagates_to_adapter():
    import chess

    graph = synthetic_connectome(32, seed=6)
    provider = FeedForwardPolicyProvider(graph, seed=6)
    first_board = chess.Board()
    second_board = chess.Board()
    second_board.push_uci("e2e4")
    first_encoded = provider.agent.encoder.encode(first_board).tensor
    second_encoded = provider.agent.encoder.encode(second_board).tensor
    first_state = provider.encode_feed_forward_state(first_encoded)
    second_state = provider.encode_feed_forward_state(second_encoded)
    first_context = provider.agent.policy.encode_state(first_state)
    second_context = provider.agent.policy.encode_state(second_state)
    assert not torch.allclose(first_context, second_context)
    provider.agent.input_adapter.zero_grad(set_to_none=True)
    first_context.square().sum().backward()
    gradient = provider.agent.input_adapter.projection.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient).item() > 0


def test_scientific_protocol_reports_null_engine_metrics_without_fabrication():
    graph = synthetic_connectome(32, seed=7)
    budget = ExperimentBudget(
        seed=13,
        positions=2,
        games=0,
        max_plies=4,
        recurrent_steps=1,
        search_depth=1,
        move_time_ms=5_000,
        stockfish_nodes=10,
    )
    report = run_scientific_comparison(
        graph,
        budget=budget,
        use_stockfish=False,
        swaps_per_edge=0.1,
    )
    assert report["stockfish_reference"]["available"] is False
    assert set(report["results"]) == {
        "male_cns",
        "degree_preserving_rewire",
        "generic_recurrent",
        "conventional_feed_forward",
        "search_only",
    }
    trainable_counts = []
    for name, result in report["results"].items():
        held_out = result["held_out_positions"]
        assert held_out["legal_move_rate"] == 1.0
        assert held_out["average_centipawn_loss"] is None
        assert held_out["blunder_rate"] is None
        if name != "search_only":
            trainable_counts.append(result["provenance"]["trainable_parameters"])
    assert len(set(trainable_counts)) == 1
