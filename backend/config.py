from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class ConnectomeSettings:
    dataset: str = "male-cns:v1.0"
    runtime_nodes: int = 4096
    steps_per_move: int = 12
    leak: float = 0.32
    gain: float = 0.88
    path: str | None = None
    allow_synthetic: bool = False


@dataclass(slots=True)
class AgentSettings:
    seed: int = 7202026
    search_depth: int = 2
    top_candidates: int = 5
    temperature: float = 0.2
    policy_mix: float = 0.42
    search_mix: float = 0.58


@dataclass(slots=True)
class EloSettings:
    initial_provisional_rating: float = 1200.0
    k_factor: float = 32.0
    provisional_games: int = 20


@dataclass(slots=True)
class TelemetrySettings:
    visualization_hz: int = 24
    max_visual_neurons: int = 4096
    keyframe_activity: int = 512
    animation_phase_delay: float = 0.12
    neural_presentation_seconds: float = 1.8


@dataclass(slots=True)
class Settings:
    connectome: ConnectomeSettings = field(default_factory=ConnectomeSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    elo: EloSettings = field(default_factory=EloSettings)
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)
    database_path: Path = PROJECT_ROOT / "recordings/bugbrain.sqlite3"
    checkpoint_dir: Path = PROJECT_ROOT / "checkpoints"
    # Loading an offline/supervised checkpoint is deliberately opt-in. When this
    # is unset the service considers only checkpoints recorded in its own DB.
    checkpoint_path: Path | None = None
    train_after_game: bool = True

    @classmethod
    def load(cls, path: str | Path | None = None) -> Settings:
        configured_path = path or os.environ.get("BUGBRAIN_CONFIG")
        config_path = (
            Path(configured_path).expanduser()
            if configured_path
            else PROJECT_ROOT / "configs/default.json"
        )
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        raw: dict[str, Any] = {}
        if config_path.exists():
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        connectome_raw = raw.get("connectome", {})
        agent_raw = raw.get("agent", {})
        elo_raw = raw.get("elo", {})
        telemetry_raw = raw.get("telemetry", {})
        connectome = ConnectomeSettings(
            **{
                key: value
                for key, value in connectome_raw.items()
                if key in ConnectomeSettings.__annotations__
            }
        )
        agent = AgentSettings(
            **{
                key: value
                for key, value in agent_raw.items()
                if key in AgentSettings.__annotations__
            }
        )
        elo = EloSettings(
            **{key: value for key, value in elo_raw.items() if key in EloSettings.__annotations__}
        )
        telemetry = TelemetrySettings(
            **{
                key: value
                for key, value in telemetry_raw.items()
                if key in TelemetrySettings.__annotations__
            }
        )
        database = Path(
            os.environ.get("BUGBRAIN_DB_PATH", PROJECT_ROOT / "recordings/bugbrain.sqlite3")
        )
        checkpoint_dir = Path(
            os.environ.get("BUGBRAIN_CHECKPOINT_DIR", PROJECT_ROOT / "checkpoints")
        )
        checkpoint_value = os.environ.get("BUGBRAIN_CHECKPOINT_PATH", raw.get("checkpoint_path"))
        checkpoint_path = None
        if checkpoint_value:
            checkpoint_path = Path(checkpoint_value).expanduser()
            if not checkpoint_path.is_absolute():
                checkpoint_path = PROJECT_ROOT / checkpoint_path
        if os.environ.get("BUGBRAIN_CONNECTOME_PATH"):
            connectome.path = os.environ["BUGBRAIN_CONNECTOME_PATH"]
        allow_synthetic_env = os.environ.get("BUGBRAIN_ALLOW_SYNTHETIC")
        if allow_synthetic_env is not None:
            connectome.allow_synthetic = allow_synthetic_env.lower() in {"1", "true", "yes"}
        animation_delay = os.environ.get("BUGBRAIN_ANIMATION_DELAY")
        if animation_delay is not None:
            telemetry.animation_phase_delay = max(0.0, float(animation_delay))
        return cls(
            connectome=connectome,
            agent=agent,
            elo=elo,
            telemetry=telemetry,
            database_path=database,
            checkpoint_dir=checkpoint_dir,
            checkpoint_path=checkpoint_path,
            train_after_game=os.environ.get("BUGBRAIN_TRAIN_AFTER_GAME", "1").lower()
            in {"1", "true", "yes"},
        )
