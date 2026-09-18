from __future__ import annotations

import torch

import chess
from connectome.loader import synthetic_connectome
from policy import BootstrapSearch, ConnectomePolicy, FlyAgent


def test_bootstrap_search_is_legal_deterministic_and_does_not_mutate():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    original = board.fen()
    result = BootstrapSearch(depth=2).analyse(board)
    assert board.fen() == original
    assert result.best_move in board.legal_moves
    board.push(result.best_move)
    assert board.is_checkmate()


def test_fly_decision_uses_exact_final_connectome_state():
    graph = synthetic_connectome(64, seed=4)
    agent = FlyAgent(graph, steps_per_move=3, search_depth=1, seed=4)
    board = chess.Board()
    decision = agent.decide(board, top_candidates=4)
    assert decision.move in board.legal_moves
    assert len(decision.candidates) == 4
    assert decision.trace.states.shape == (3, 64)
    torch.testing.assert_close(decision.next_state, decision.trace.states[-1])
    assert decision.candidates[0].uci == decision.move.uci()
    assert "bootstrap search" in decision.explanation
    assert decision.propagation_ms >= 0
    assert decision.search_ms >= 0


def test_policy_reads_only_explicit_output_population():
    graph = synthetic_connectome(32, seed=5)
    policy = ConnectomePolicy(graph, seed=5)
    output = torch.from_numpy(graph.output_mask)
    baseline = torch.zeros(32)
    outside_only = torch.zeros(32)
    outside_only[~output] = 0.9
    torch.testing.assert_close(policy.encode_state(baseline), policy.encode_state(outside_only))
    assert policy.provenance()["readout_strategy"] == "processed_output_mask"
    assert policy.provenance()["readout_neuron_count"] == int(output.sum())
