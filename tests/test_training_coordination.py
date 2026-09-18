from __future__ import annotations

import asyncio

import numpy as np
import pytest
import torch

from backend.config import Settings
from backend.game_service import GameService
from backend.persistence import SQLiteRepository, TimelineRecord, utc_now
from connectome.loader import synthetic_connectome
from policy import FlyAgent
from training.checkpoints import checkpoint_identity, load_checkpoint
from training.post_game import TrainingReport


def service(tmp_path):
    settings = Settings.load()
    settings.connectome.steps_per_move = 1
    settings.agent.search_depth = 1
    settings.telemetry.animation_phase_delay = 0
    settings.checkpoint_path = None
    settings.checkpoint_dir = tmp_path / "weights"
    settings.train_after_game = True
    repository = SQLiteRepository(tmp_path / "games.sqlite3")
    return GameService(settings, synthetic_connectome(32, seed=3), repository)


async def test_training_deferral_survives_restart_and_drains_once(tmp_path):
    first = service(tmp_path)
    a = await first.create_game(mode="human_vs_fly", human_color="white")
    b = await first.create_game(mode="human_vs_fly", human_color="white")
    await first.resign(a["id"])
    assert first.require_session(a["id"]).training_report["status"] == "deferred"
    replacement = GameService(first.settings, first.graph, first.repository)
    assert replacement.model_coordination()["active_fly_game_ids"] == [b["id"]]
    assert replacement.model_coordination()["deferred_training_game_ids"] == [a["id"]]
    calls = []

    def train(game_id):
        assert replacement._model_lock.locked()
        calls.append(game_id)
        return TrainingReport(0, 0, 0, 0, None)

    replacement.trainer.train_after_game = train
    await replacement.resign(b["id"])
    await replacement._finish(replacement.require_session(b["id"]), "0-1", reason="duplicate")
    assert calls == [b["id"]]
    assert replacement.require_session(a["id"]).training_report["status"] == (
        "resolved_without_samples"
    )
    assert replacement.model_coordination()["deferred_training_game_ids"] == []


async def test_game_registration_waits_for_shared_model_lock(tmp_path):
    games = service(tmp_path)
    async with games._model_lock:
        creation = asyncio.create_task(games.create_game(mode="human_vs_fly"))
        await asyncio.sleep(0)
        assert not creation.done()
        assert games.repository.active_fly_game_ids() == []
    assert (await creation)["status"] == "active"


async def test_reconnect_during_an_ai_turn_does_not_play_twice(tmp_path):
    games = service(tmp_path)
    created = await games.create_game(mode="human_vs_fly", human_color="white")
    session = games.require_session(created["id"])
    entered = asyncio.Event()
    release = asyncio.Event()
    original = games._play_fly

    async def delayed(current):
        entered.set()
        await release.wait()
        await original(current)

    games._play_fly = delayed
    move = asyncio.create_task(games.submit_human_move(session.id, "e2e4"))
    await entered.wait()
    resumed = asyncio.create_task(games.resume_game(session.id))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(move, resumed)
    assert len(session.move_history) == 2
    assert session.turn_name == "white"


async def test_restore_uses_latest_neural_frame_beyond_first_5000(tmp_path):
    games = service(tmp_path)
    snapshot = await games.create_game(mode="human_vs_fly")
    games.repository.append_timeline(TimelineRecord(
        game_id=snapshot["id"], sequence=5002, timestamp=utc_now(),
        fen=snapshot["fen"], move_uci=None, phase="neural_step", payload={},
        neural_state=np.full(32, .37, dtype=np.float32), encoded_input=None,
    ))
    games.sessions.clear()
    restored = games.require_session(snapshot["id"])
    assert restored.sequence == 5003
    np.testing.assert_allclose(restored.brain_state.numpy(), .37)


@pytest.mark.parametrize("mutation", ["graph", "mode", "dynamics", "adapter"])
def test_incompatible_checkpoints_fail_without_mutating_live_weights(tmp_path, mutation):
    agent = FlyAgent(synthetic_connectome(32, seed=5), steps_per_move=1)
    descriptor = {
        "format_version": 2, **checkpoint_identity(agent),
        "graph_node_ids": agent.graph.node_ids, "state_mode": "connectome",
        "policy_state_dict": agent.policy.state_dict(),
        "input_adapter_state_dict": agent.input_adapter.state_dict(),
    }
    if mutation == "graph":
        descriptor["graph_sha256"] = "different-directed-edges"
    elif mutation == "mode":
        descriptor["state_mode"] = "feed_forward"
    elif mutation == "dynamics":
        descriptor["dynamics"]["steps_per_move"] = 12
    else:
        descriptor["input_adapter_state_dict"] = {}
        descriptor["policy_state_dict"] = {
            name: torch.zeros_like(value) for name, value in agent.policy.state_dict().items()
        }
    path = tmp_path / "bad.pt"
    torch.save(descriptor, path)
    before = {name: value.clone() for name, value in agent.policy.state_dict().items()}
    with pytest.raises((ValueError, RuntimeError)):
        load_checkpoint(agent, path)
    for name, value in agent.policy.state_dict().items():
        assert torch.equal(value, before[name])
