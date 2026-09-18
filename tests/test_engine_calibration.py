from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace

import chess.engine
import pytest

import chess
from backend.app.schemas import CreateGameRequest
from backend.config import Settings
from backend.game_service import GameService
from backend.persistence import SQLiteRepository
from connectome.loader import synthetic_connectome
from policy.opponents import (
    STOCKFISH_ELO_BY_DIFFICULTY,
    ComputerOpponent,
    nominal_engine_elo,
)


class FakeEngine:
    def __init__(self, options: dict[str, SimpleNamespace]) -> None:
        self.options = options
        self.configured: list[dict[str, object]] = []
        self.limit: chess.engine.Limit | None = None
        self.quit_called = False

    def configure(self, options: dict[str, object]) -> None:
        self.configured.append(options)

    def play(self, _board: chess.Board, limit: chess.engine.Limit) -> SimpleNamespace:
        self.limit = limit
        return SimpleNamespace(move=chess.Move.from_uci("e2e4"))

    def quit(self) -> None:
        self.quit_called = True


def option(*, minimum: int | None = None, maximum: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(min=minimum, max=maximum)


def test_difficulty_to_nominal_elo_mapping_is_fixed_and_bounded():
    assert len(STOCKFISH_ELO_BY_DIFFICULTY) == 20
    assert tuple(sorted(STOCKFISH_ELO_BY_DIFFICULTY)) == STOCKFISH_ELO_BY_DIFFICULTY
    assert nominal_engine_elo(-50) == 1320
    assert nominal_engine_elo(1) == 1320
    assert nominal_engine_elo(8) == 2010
    assert nominal_engine_elo(20) == 3190
    assert nominal_engine_elo(500) == 3190


def test_stockfish_uses_uci_elo_controls_when_supported(monkeypatch, tmp_path):
    binary = tmp_path / "stockfish"
    binary.touch()
    fake = FakeEngine(
        {
            "UCI_LimitStrength": option(),
            "UCI_Elo": option(minimum=1320, maximum=3190),
            "Skill Level": option(minimum=0, maximum=20),
        }
    )
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda _path: fake)

    opponent = ComputerOpponent(difficulty=8, binary=str(binary))
    move = opponent.choose(chess.Board())

    assert move == chess.Move.from_uci("e2e4")
    assert fake.configured == [{"UCI_LimitStrength": True, "UCI_Elo": 2010}]
    assert fake.limit is not None and fake.limit.time == pytest.approx(0.16)
    assert fake.quit_called is True
    assert opponent.backend == "stockfish"
    assert "nominal UCI Elo 2010" in opponent.label


def test_stockfish_falls_back_to_skill_level_when_uci_elo_is_unavailable(monkeypatch, tmp_path):
    binary = tmp_path / "stockfish"
    binary.touch()
    fake = FakeEngine({"Skill Level": option(minimum=0, maximum=20)})
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda _path: fake)

    opponent = ComputerOpponent(difficulty=20, binary=str(binary))
    opponent.choose(chess.Board())

    assert fake.configured == [{"Skill Level": 20}]
    assert fake.quit_called is True


def make_service(tmp_path) -> GameService:
    settings = Settings.load()
    settings.connectome.runtime_nodes = 64
    settings.connectome.steps_per_move = 1
    settings.agent.search_depth = 1
    settings.telemetry.animation_phase_delay = 0.0
    settings.database_path = tmp_path / "engine-calibration.sqlite3"
    settings.checkpoint_dir = tmp_path / "checkpoints"
    settings.train_after_game = False
    repository = SQLiteRepository(settings.database_path)
    return GameService(settings, synthetic_connectome(64, seed=91), repository)


async def cancel_autoplay(service: GameService, game_id: str) -> None:
    task = service._autoplay.pop(game_id)
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_fallback_engine_is_unrated_and_never_updates_fly_elo(monkeypatch, tmp_path):
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.setattr("policy.opponents.shutil.which", lambda _name: None)
    service = make_service(tmp_path)

    inferred = await service.create_game(mode="fly_vs_engine", difficulty=8)
    await cancel_autoplay(service, inferred["id"])
    explicit = await service.create_game(mode="fly_vs_engine", difficulty=8, opponent_rating=1777.0)
    await cancel_autoplay(service, explicit["id"])
    human = await service.create_game(mode="human_vs_fly", difficulty=8)

    assert inferred["ratings"]["opponent"] is None
    assert inferred["ratings"]["eligible"] is False
    assert inferred["opponent_rating_source"] == "uncalibrated_bootstrap_unrated"
    assert inferred["opponent_backend"] == "bootstrap-fallback"
    assert inferred["opponent"] == "Bootstrap fallback (uncalibrated, difficulty 8)"
    assert inferred["rating_provenance"]["user_supplied"] is False
    assert "excluded from Fly Elo" in inferred["rating_provenance"]["note"]
    assert explicit["ratings"]["opponent"] == 1777.0
    assert explicit["opponent_rating_source"] == "user_supplied"
    assert explicit["ratings"]["eligible"] is False
    assert explicit["rating_provenance"]["user_supplied"] is True
    assert human["ratings"]["opponent"] == 1200.0
    assert human["opponent_rating_source"] == "default_human_assumption"

    await service.resign(inferred["id"])
    await service.resign(explicit["id"])
    assert service.repository.rating_state().games_played == 0
    assert service.repository.elo_history() == []
    service.sessions.pop(inferred["id"])
    reloaded = service.snapshot(service.require_session(inferred["id"]))
    assert reloaded["ratings"]["opponent"] is None
    assert reloaded["rated"] is False


@pytest.mark.asyncio
async def test_stockfish_backend_uses_uci_target_with_explicit_provenance(monkeypatch, tmp_path):
    binary = tmp_path / "stockfish"
    binary.touch()
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.setattr("policy.opponents.shutil.which", lambda _name: str(binary))
    service = make_service(tmp_path)

    game = await service.create_game(mode="fly_vs_engine", difficulty=8)
    await cancel_autoplay(service, game["id"])

    assert game["ratings"]["opponent"] == 2010.0
    assert game["ratings"]["eligible"] is True
    assert game["opponent_rating_source"] == "stockfish_uci_nominal_target"
    assert game["rating_provenance"]["calibrated"] is False
    assert "requested UCI_Elo target" in game["rating_provenance"]["note"]


def test_create_game_schema_preserves_omitted_versus_explicit_rating():
    omitted = CreateGameRequest(mode="fly_vs_engine")
    explicit = CreateGameRequest(mode="fly_vs_engine", opponent_rating=1777)

    assert omitted.opponent_rating is None
    assert explicit.opponent_rating == 1777
