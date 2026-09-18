from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

import chess
from backend.app.main import create_app
from backend.config import Settings
from backend.persistence import SQLiteRepository
from connectome.loader import synthetic_connectome


def make_test_app(tmp_path, *, seed: int = 9):
    settings = Settings.load()
    settings.connectome.runtime_nodes = 64
    settings.connectome.steps_per_move = 2
    settings.agent.search_depth = 1
    settings.telemetry.animation_phase_delay = 0.0
    settings.database_path = tmp_path / "api.sqlite3"
    settings.checkpoint_dir = tmp_path / "checkpoints"
    settings.train_after_game = False
    repository = SQLiteRepository(settings.database_path)
    return create_app(
        settings,
        graph=synthetic_connectome(64, seed=seed),
        repository=repository,
    )


def test_game_rest_api_and_exact_replay(tmp_path):
    app = make_test_app(tmp_path)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["synthetic_fallback"] is True
        response = client.post(
            "/api/games",
            json={"mode": "human_vs_fly", "human_color": "white", "difficulty": 2},
        )
        assert response.status_code == 201
        game = response.json()
        moved = client.post(f"/api/games/{game['id']}/move", json={"move": "e2e4"})
        assert moved.status_code == 200
        snapshot = moved.json()
        assert len(snapshot["move_history"]) == 2
        assert len(snapshot["neural"]["activity"]) == 64
        assert snapshot["neural"]["exact"] is True
        illegal = client.post(f"/api/games/{game['id']}/move", json={"move": "e2e5"})
        assert illegal.status_code == 400
        replay = client.get(f"/api/games/{game['id']}/timeline?exact=true")
        assert replay.status_code == 200
        neural_frames = [
            frame for frame in replay.json()["frames"] if frame["neural_activity"] is not None
        ]
        assert neural_frames
        assert len(neural_frames[-1]["neural_activity"]) == 64
        thinking = [frame for frame in neural_frames if frame["phase"] == "thinking"]
        assert "neural_delta" not in thinking[0]  # No invented first-step baseline.
        second = client.get(
            f"/api/games/{game['id']}/timeline/{thinking[1]['sequence']}"
        ).json()
        np.testing.assert_allclose(
            second["neural_delta"],
            np.asarray(thinking[1]["neural_activity"], dtype=np.float32)
            - np.asarray(thinking[0]["neural_activity"], dtype=np.float32),
        )
        assert second["step_in_move"] == 2
        animation_states = [
            frame["fly_animation"]["state"]
            for frame in replay.json()["frames"]
            if frame["phase"] == "animation"
        ]
        assert animation_states == ["FLYING", "HOVERING", "SELECTING", "WAITING"]


def test_human_black_computer_opening_is_complete_and_game_remains_playable(monkeypatch, tmp_path):
    replies = iter((chess.Move.from_uci("e2e4"), chess.Move.from_uci("g1f3")))
    monkeypatch.setattr(
        "backend.game_service.ComputerOpponent.choose",
        lambda _opponent, _board: next(replies),
    )
    app = make_test_app(tmp_path, seed=10)

    with TestClient(app) as client:
        created = client.post(
            "/api/games",
            json={"mode": "human_vs_computer", "human_color": "black", "difficulty": 2},
        )
        assert created.status_code == 201
        opening = created.json()
        assert opening["turn"] == "black"
        assert [move["uci"] for move in opening["move_history"]] == ["e2e4"]
        assert opening["status"] == "active"
        assert app.state.games._autoplay == {}

        continued = client.post(
            f"/api/games/{opening['id']}/move",
            json={"move": "e7e5"},
        )
        assert continued.status_code == 200
        game = continued.json()
        assert game["turn"] == "black"
        assert [move["uci"] for move in game["move_history"]] == ["e2e4", "e7e5", "g1f3"]
        assert game["status"] == "active"


def test_invalid_and_terminal_starting_positions(tmp_path):
    with TestClient(make_test_app(tmp_path)) as client:
        invalid = client.post(
            "/api/games",
            json={
                "mode": "human_vs_fly",
                "initial_fen": "8/8/8/8/8/8/8/8 w - - 0 1",
            },
        )
        assert invalid.status_code == 400
        terminal_fen = "7k/8/8/8/8/8/8/K7 w - - 0 1"
        terminal = client.post(
            "/api/games",
            json={
                "mode": "human_vs_fly",
                "initial_fen": terminal_fen,
            },
        )
        assert terminal.status_code == 201
        assert terminal.json()["status"] == "completed"
        assert terminal.json()["result"] == "1/2-1/2"
        assert terminal.json()["initial_fen"] == terminal_fen
        assert terminal.json()["termination_reason"] == "insufficient_material"
        assert terminal.json()["fly_animation"]["state"] == "DRAW"


def test_repetition_ending_remains_explicit_after_restoration(tmp_path):
    app = make_test_app(tmp_path)
    with TestClient(app) as client:
        created = client.post("/api/games", json={"mode": "human_vs_fly"}).json()
        games = app.state.games
        session = games.require_session(created["id"])

        # Same claimable-repetition termination as the reported game. Isolated
        # test database: never mutate the user's actual result or Elo.
        async def cycle():
            for notation in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
                await games._apply_move(session, chess.Move.from_uci(notation), actor="human")

        client.portal.call(cycle)
        assert session.status == "completed"
        assert session.termination_reason == "threefold_repetition"
        games.sessions.clear()
        restored = client.get(f"/api/games/{created['id']}").json()
        assert restored["result"] == "1/2-1/2"
        assert restored["termination_reason"] == "threefold_repetition"
        assert restored["fly_color"] == "black"
        assert restored["fly_animation"]["state"] == "DRAW"
        assert client.post(f"/api/games/{created['id']}/resume").json()["status"] == "completed"
