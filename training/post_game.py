from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from backend.persistence import SQLiteRepository
from policy import FlyAgent

from .checkpoints import checkpoint_identity


@dataclass(slots=True)
class TrainingReport:
    samples: int
    steps: int
    policy_loss: float
    value_loss: float
    checkpoint: str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class PostGameTrainer:
    """Conservative historical replay performed only after a game completes."""

    def __init__(
        self,
        agent: FlyAgent,
        repository: SQLiteRepository,
        checkpoint_dir: str | Path,
        *,
        learning_rate: float = 2e-4,
        replay_limit: int = 256,
        epochs: int = 1,
    ) -> None:
        self.agent = agent
        self.repository = repository
        self.checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
        self.learning_rate = float(learning_rate)
        self.replay_limit = int(replay_limit)
        self.epochs = max(1, int(epochs))

    def train_after_game(self, game_id: str) -> TrainingReport:
        before = {
            name: value.detach().clone() for name, value in self.agent.policy.state_dict().items()
        }
        try:
            return self._train_after_game(game_id)
        except Exception:
            self.agent.policy.load_state_dict(before)
            raise
        finally:
            self.agent.policy.eval()

    def _train_after_game(self, game_id: str) -> TrainingReport:
        samples = self.repository.training_samples(self.replay_limit)
        if not samples:
            return TrainingReport(0, 0, 0.0, 0.0, None)
        self.agent.policy.train()
        optimizer = torch.optim.AdamW(
            self.agent.policy.parameters(), lr=self.learning_rate, weight_decay=1e-4
        )
        policy_total = 0.0
        value_total = 0.0
        steps = 0
        # Replaying historical positions along with the latest game reduces
        # catastrophic forgetting compared with fitting the last result alone.
        for _ in range(self.epochs):
            for sample in samples:
                state = torch.as_tensor(
                    sample["state"], dtype=torch.float32, device=self.agent.device
                )
                legal = torch.as_tensor(
                    sample["legal_indices"], dtype=torch.long, device=self.agent.device
                )
                target = torch.tensor(
                    [int(sample["selected_index"])], dtype=torch.long, device=self.agent.device
                )
                logits, value = self.agent.policy.legal_logits(state, legal)
                imitation_loss = F.cross_entropy(logits.unsqueeze(0), target, label_smoothing=0.03)
                value_target = torch.tensor(
                    float(sample["outcome"]), dtype=torch.float32, device=self.agent.device
                )
                value_loss = F.mse_loss(value, value_target)
                selected_probability = torch.softmax(logits, dim=0)[target[0]].clamp(
                    min=1e-6, max=1 - 1e-6
                )
                advantage = (value_target - value.detach()).clamp(-1.0, 1.0)
                if float(advantage) >= 0:
                    outcome_loss = -advantage * torch.log(selected_probability)
                else:
                    # A bounded unlikelihood objective decreases choices tied to
                    # losses rather than reinforcing every self-generated move.
                    outcome_loss = advantage * torch.log1p(-selected_probability)
                policy_loss = outcome_loss + 0.1 * imitation_loss
                loss = policy_loss + 0.35 * value_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.policy.parameters(), 1.0)
                optimizer.step()
                policy_total += float(policy_loss.detach().cpu())
                value_total += float(value_loss.detach().cpu())
                steps += 1
        self.agent.policy.eval()
        checkpoint = self._checkpoint(game_id, optimizer, steps, policy_total, value_total)
        report = TrainingReport(
            samples=len(samples),
            steps=steps,
            policy_loss=policy_total / max(steps, 1),
            value_loss=value_total / max(steps, 1),
            checkpoint=str(checkpoint),
        )
        self.repository.record_checkpoint(
            checkpoint,
            game_id=game_id,
            training_steps=steps,
            metrics=report.as_dict(),
        )
        return report

    def _checkpoint(
        self,
        game_id: str,
        optimizer: torch.optim.Optimizer,
        steps: int,
        policy_total: float,
        value_total: float,
    ) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = self.checkpoint_dir / f"fly-policy-{stamp}-{game_id[:8]}.pt"
        descriptor = {
            "format_version": 2,
            **checkpoint_identity(self.agent),
            "created_at": datetime.now(UTC).isoformat(),
            "game_id": game_id,
            "dataset": self.agent.graph.dataset_id,
            "graph_node_ids": self.agent.graph.node_ids,
            "policy_state_dict": self.agent.policy.state_dict(),
            "input_adapter_state_dict": self.agent.input_adapter.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_steps": steps,
            "training_kind": "postgame_historical_replay",
            "state_mode": "connectome",
            "fixed_connectome": True,
            "recurrent_topology_used": True,
            "policy_loss_sum": policy_total,
            "value_loss_sum": value_total,
        }
        handle, temporary_name = tempfile.mkstemp(
            prefix=".bugbrain-checkpoint-", suffix=".tmp", dir=self.checkpoint_dir
        )
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            torch.save(descriptor, temporary)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        return target
