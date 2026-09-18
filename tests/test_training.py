from __future__ import annotations

import numpy as np

from backend.persistence import SQLiteRepository, TimelineRecord, utc_now
from connectome.loader import synthetic_connectome
from encoding import UniversalMoveEncoder
from policy import FlyAgent
from training import PostGameTrainer, load_checkpoint


def append_decision_sample(
    repository: SQLiteRepository,
    *,
    game_id: str,
    sequence: int,
    state_value: float,
) -> None:
    legal_indices = [
        UniversalMoveEncoder.index(move)
        for move in (
            __import__("chess").Move.from_uci("e7e5"),
            __import__("chess").Move.from_uci("d7d5"),
        )
    ]
    repository.append_timeline(
        TimelineRecord(
            game_id=game_id,
            sequence=sequence,
            timestamp=utc_now(),
            fen="test",
            move_uci="e7e5",
            phase="decision",
            payload={"selected_index": 0, "legal_indices": legal_indices},
            neural_state=np.full(32, state_value, dtype=np.float32),
            encoded_input=None,
        )
    )


def test_post_game_replay_trains_and_checkpoints_interfaces(tmp_path):
    repository = SQLiteRepository(tmp_path / "training.sqlite3")
    repository.create_game(
        {
            "id": "finished-game",
            "mode": "human_vs_fly",
            "human_color": "white",
            "status": "completed",
            "result": "0-1",
            "opponent": "human",
            "opponent_rating": 1200,
            "fly_color": "black",
            "fly_rating_before": 1200,
            "initial_fen": "start",
            "current_fen": "done",
        }
    )
    graph = synthetic_connectome(32, seed=12)
    agent = FlyAgent(graph, steps_per_move=1, search_depth=1, seed=12)
    append_decision_sample(
        repository,
        game_id="finished-game",
        sequence=0,
        state_value=0.25,
    )
    report = PostGameTrainer(agent, repository, tmp_path / "checkpoints").train_after_game(
        "finished-game"
    )
    assert report.samples == 1
    assert report.steps == 1
    assert report.checkpoint is not None
    replacement = FlyAgent(graph, steps_per_move=1, search_depth=1, seed=99)
    loaded = load_checkpoint(replacement, report.checkpoint)
    assert loaded["game_id"] == "finished-game"
    assert repository.list_checkpoints()[0]["training_steps"] == 1


def test_self_play_decisions_are_excluded_from_fixed_colour_replay_labels(tmp_path):
    repository = SQLiteRepository(tmp_path / "training.sqlite3")
    repository.create_game(
        {
            "id": "self-play-game",
            "mode": "self_play",
            "status": "completed",
            "result": "1-0",
            "opponent": "fly-self",
            "opponent_rating": 1200,
            "fly_color": "both",
            "fly_rating_before": 1200,
            "initial_fen": "start",
            "current_fen": "done",
        }
    )
    append_decision_sample(
        repository,
        game_id="self-play-game",
        sequence=0,
        state_value=-0.5,
    )

    assert repository.training_samples() == []
