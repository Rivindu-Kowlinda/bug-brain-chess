from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from connectome.loader import synthetic_connectome
from policy import FlyAgent
from training.checkpoints import load_checkpoint
from training.supervised_bootstrap import SupervisedBootstrapTrainer, load_pgn_samples

PGN = """[Event "Tiny deterministic fixture"]
[Site "local"]
[Date "2026.09.15"]
[Round "1"]
[White "Example A"]
[Black "Example B"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0
"""


def _write_fixture(path: Path) -> None:
    path.write_text(PGN, encoding="utf-8")


def test_pgn_reservoir_is_reproducible_and_values_use_side_to_move(tmp_path):
    pgn = tmp_path / "tiny.pgn"
    _write_fixture(pgn)
    first, first_summary = load_pgn_samples(pgn, max_positions=4, seed=11)
    second, second_summary = load_pgn_samples(pgn, max_positions=4, seed=11)
    assert first == second
    assert first_summary.as_dict() == second_summary.as_dict()
    assert first_summary.positions_seen == 6
    assert {sample.value_target for sample in first}.issubset({-1.0, 1.0})
    for sample in first:
        import chess

        expected = 1.0 if chess.Board(sample.fen).turn == chess.WHITE else -1.0
        assert sample.value_target == expected


def test_supervised_training_updates_interfaces_not_connectome_and_saves_compatible_checkpoint(
    tmp_path,
):
    pgn = tmp_path / "tiny.pgn"
    _write_fixture(pgn)
    samples, summary = load_pgn_samples(pgn, max_positions=2, seed=3)
    graph = synthetic_connectome(32, seed=3)
    original_edges = graph.edge_index.copy()
    agent = FlyAgent(
        graph,
        steps_per_move=1,
        search_depth=1,
        policy_mix=1.0,
        search_mix=0.0,
        seed=3,
    )
    original_projection = agent.input_adapter.projection.weight.detach().clone()
    trainer = SupervisedBootstrapTrainer(agent, learning_rate=1e-3, seed=3)
    report = trainer.fit(
        samples,
        epochs=1,
        checkpoint_dir=tmp_path / "checkpoints",
        label_provenance={"kind": "test_pgn", "summary": summary.as_dict()},
        run_name="unit",
    )
    assert report.optimizer_steps == 2
    assert report.topology["fixed_during_training"] is True
    assert not torch.equal(original_projection, agent.input_adapter.projection.weight.detach())
    np.testing.assert_array_equal(graph.edge_index, original_edges)
    checkpoint = Path(report.checkpoint)
    assert checkpoint.exists()
    replacement = FlyAgent(graph, steps_per_move=1, search_depth=1, seed=99)
    metadata = load_checkpoint(replacement, checkpoint)
    assert metadata["training_steps"] == 2


def test_feed_forward_supervised_mode_updates_adapter_without_recurrent_edges(tmp_path):
    pgn = tmp_path / "tiny.pgn"
    _write_fixture(pgn)
    samples, _ = load_pgn_samples(pgn, max_positions=2, seed=5)
    graph = synthetic_connectome(32, seed=5)
    agent = FlyAgent(
        graph,
        steps_per_move=3,
        search_depth=1,
        policy_mix=1.0,
        search_mix=0.0,
        seed=5,
    )
    original_projection = agent.input_adapter.projection.weight.detach().clone()
    trainer = SupervisedBootstrapTrainer(
        agent,
        learning_rate=1e-3,
        seed=5,
        state_mode="feed_forward",
    )
    report = trainer.fit(
        samples,
        epochs=1,
        checkpoint_dir=tmp_path / "checkpoints",
        label_provenance={"kind": "test_pgn"},
        run_name="feed-forward-unit",
    )
    assert report.state_mode == "feed_forward"
    assert report.topology["recurrent_topology_used"] is False
    assert report.topology["feed_forward_bridge"] is not None
    assert not torch.equal(original_projection, agent.input_adapter.projection.weight.detach())
    payload = torch.load(report.checkpoint, map_location="cpu", weights_only=False)
    assert payload["state_mode"] == "feed_forward"
