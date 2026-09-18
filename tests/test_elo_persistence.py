from __future__ import annotations

import numpy as np

from backend.persistence import SQLiteRepository, TimelineRecord, utc_now
from elo import expected_score, update_rating


def test_standard_elo_formula():
    assert expected_score(1200, 1200) == 0.5
    assert update_rating(1200, 1200, 1.0, 32) == 1216
    assert update_rating(1200, 1200, 0.0, 32) == 1184


def test_sqlite_round_trips_exact_neural_timeline_and_elo(tmp_path):
    repository = SQLiteRepository(tmp_path / "games.sqlite3")
    repository.create_game(
        {
            "id": "game-1",
            "mode": "human_vs_fly",
            "human_color": "white",
            "difficulty": 8,
            "status": "active",
            "opponent": "human",
            "opponent_rating": 1200,
            "fly_color": "black",
            "fly_rating_before": 1200,
            "initial_fen": "start",
            "current_fen": "start",
        }
    )
    state = np.asarray([0.125, -0.75, 1.0], dtype=np.float32)
    encoded = np.arange(8, dtype=np.float32)
    repository.append_timeline(
        TimelineRecord(
            game_id="game-1",
            sequence=0,
            timestamp=utc_now(),
            fen="start",
            move_uci=None,
            phase="decision",
            payload={"selected_index": 0, "legal_indices": [42]},
            neural_state=state,
            encoded_input=encoded,
        )
    )
    restored = repository.timeline("game-1", include_arrays=True)[0]
    np.testing.assert_array_equal(restored.neural_state, state)
    np.testing.assert_array_equal(restored.encoded_input, encoded)
    change = repository.record_elo(game_id="game-1", opponent_rating=1200, score=1.0, k_factor=32)
    assert change.after == 1216
    assert repository.rating_state().wins == 1
