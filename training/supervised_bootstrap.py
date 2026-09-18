"""Offline supervised bootstrapping around a fixed sparse connectome.

PGN moves provide policy labels and completed-game results provide value
targets. Optionally, a local Stockfish process can replace those labels for
offline teacher training. Only the engineered chess input adapter and
policy/value readout are optimized. ``connectome`` mode propagates through the
fixed sparse graph; ``feed_forward`` mode uses a parameter-free input/output
bridge so a conventional control can receive the identical optimization budget.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chess.engine
import chess.pgn
import numpy as np
import torch
from torch.nn import functional as F

import chess
from encoding import UniversalMoveEncoder
from policy import FlyAgent

from .checkpoints import checkpoint_identity

STATE_MODES = ("connectome", "feed_forward")


def parameter_free_input_output_bridge(
    agent: FlyAgent, encoded_position: torch.Tensor
) -> torch.Tensor:
    """Build a differentiable no-recurrence state with zero added parameters.

    The adapter writes to declared input neurons while the policy reads declared
    output neurons. Linear resampling explicitly bridges those populations so
    the feed-forward ablation is position-dependent and its adapter trainable,
    without borrowing biological edges or gaining trainable capacity.
    """

    input_state = agent.input_adapter(encoded_position)
    input_indices = agent.input_adapter.neuron_indices.to(input_state.device)
    output_indices = agent.policy.output_indices.to(input_state.device)
    if output_indices.numel() == 0:
        output_indices = torch.arange(input_state.numel(), device=input_state.device)
    input_values = input_state.index_select(0, input_indices)
    routed = F.interpolate(
        input_values.view(1, 1, -1),
        size=int(output_indices.numel()),
        mode="linear",
        align_corners=True,
    ).view(-1)
    state = torch.zeros_like(input_state)
    return torch.tanh(state.scatter(0, output_indices, routed))


@dataclass(frozen=True, slots=True)
class SupervisedSample:
    fen: str
    target_uci: str
    value_target: float | None
    game_index: int
    ply: int
    label_source: str
    teacher_cp: float | None = None


@dataclass(slots=True)
class DatasetSummary:
    games_seen: int = 0
    games_with_errors: int = 0
    positions_seen: int = 0
    positions_retained: int = 0
    result_counts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _white_result_value(result: str) -> float | None:
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    if result == "1/2-1/2":
        return 0.0
    return None


def load_pgn_samples(
    path: str | Path,
    *,
    max_positions: int,
    seed: int = 7_202_026,
    max_games: int | None = None,
) -> tuple[list[SupervisedSample], DatasetSummary]:
    """Stream PGN and retain a deterministic reservoir of legal positions."""

    if max_positions < 1:
        raise ValueError("max_positions must be positive")
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    rng = np.random.default_rng(seed)
    retained: list[SupervisedSample] = []
    summary = DatasetSummary()
    with resolved.open("r", encoding="utf-8", errors="replace") as handle:
        while max_games is None or summary.games_seen < max_games:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            game_index = summary.games_seen
            summary.games_seen += 1
            summary.games_with_errors += int(bool(game.errors))
            result = game.headers.get("Result", "*")
            summary.result_counts[result] = summary.result_counts.get(result, 0) + 1
            white_value = _white_result_value(result)
            board = game.board()
            for ply, move in enumerate(game.mainline_moves()):
                if move not in board.legal_moves:
                    # python-chess normally stops malformed mainlines itself,
                    # but the explicit check keeps corrupt data out of training.
                    break
                current_value = (
                    None
                    if white_value is None
                    else (white_value if board.turn == chess.WHITE else -white_value)
                )
                sample = SupervisedSample(
                    fen=board.fen(),
                    target_uci=move.uci(),
                    value_target=current_value,
                    game_index=game_index,
                    ply=ply,
                    label_source="pgn_played_move_and_game_result",
                )
                summary.positions_seen += 1
                if len(retained) < max_positions:
                    retained.append(sample)
                else:
                    replacement = int(rng.integers(0, summary.positions_seen))
                    if replacement < max_positions:
                        retained[replacement] = sample
                board.push(move)
    summary.positions_retained = len(retained)
    if not retained:
        raise ValueError(f"no legal training positions were found in {resolved}")
    return retained, summary


class StockfishTeacher:
    """Optional offline labeler with deterministic node-limited analysis."""

    def __init__(self, path: str | Path | None = None, *, nodes: int = 8_000) -> None:
        configured = str(path) if path else os.environ.get("STOCKFISH_PATH")
        discovered = configured or shutil.which("stockfish")
        if not discovered:
            raise FileNotFoundError(
                "Stockfish labeling was requested but no binary was found; set STOCKFISH_PATH"
            )
        self.path = Path(discovered).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if nodes < 1:
            raise ValueError("Stockfish nodes must be positive")
        self.nodes = int(nodes)
        self.engine: chess.engine.SimpleEngine | None = None
        self.identity: dict[str, str] = {}

    def __enter__(self) -> StockfishTeacher:
        self.engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
        self.identity = {str(key): str(value) for key, value in self.engine.id.items()}
        options: dict[str, Any] = {}
        if "Threads" in self.engine.options:
            options["Threads"] = 1
        if "Hash" in self.engine.options:
            options["Hash"] = 32
        if options:
            self.engine.configure(options)
        return self

    def __exit__(self, *_: object) -> None:
        if self.engine is not None:
            self.engine.quit()
            self.engine = None

    def label(self, sample: SupervisedSample) -> SupervisedSample:
        if self.engine is None:
            raise RuntimeError("StockfishTeacher must be used as a context manager")
        board = chess.Board(sample.fen)
        info = self.engine.analyse(board, chess.engine.Limit(nodes=self.nodes))
        principal_variation = info.get("pv", [])
        if not principal_variation:
            raise ValueError(f"Stockfish returned no move for {sample.fen}")
        score = info["score"].pov(board.turn).score(mate_score=100_000)
        if score is None:
            raise ValueError(f"Stockfish returned no score for {sample.fen}")
        centipawns = float(score)
        return SupervisedSample(
            fen=sample.fen,
            target_uci=principal_variation[0].uci(),
            value_target=float(np.tanh(centipawns / 600.0)),
            game_index=sample.game_index,
            ply=sample.ply,
            label_source="stockfish_offline_teacher",
            teacher_cp=centipawns,
        )


def apply_stockfish_labels(
    samples: list[SupervisedSample],
    *,
    path: str | Path | None = None,
    nodes: int = 8_000,
) -> tuple[list[SupervisedSample], dict[str, Any]]:
    """Replace PGN labels with Stockfish labels and return exact provenance."""

    with StockfishTeacher(path, nodes=nodes) as teacher:
        labeled = [teacher.label(sample) for sample in samples]
        provenance = {
            "kind": "stockfish_offline_teacher",
            "path": str(teacher.path),
            "identity": teacher.identity,
            "nodes_per_position": teacher.nodes,
            "runtime_role": "training labels only; never normal fly move selection",
        }
    return labeled, provenance


@dataclass(slots=True)
class EpochMetrics:
    epoch: int
    examples: int
    mean_loss: float
    mean_policy_loss: float
    mean_value_loss: float
    policy_accuracy_before_update: float
    value_mae_before_update: float | None
    examples_per_second: float
    cumulative_optimizer_steps: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SupervisedTrainingReport:
    samples: int
    epochs: int
    optimizer_steps: int
    checkpoint: str
    before: dict[str, float | int | None]
    after: dict[str, float | int | None]
    learning_curve: list[dict[str, Any]]
    state_mode: str
    topology: dict[str, Any]
    trained_components: list[str]
    frozen_components: list[str]
    label_provenance: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SupervisedBootstrapTrainer:
    """Train equal-shaped engineered interfaces in one of two explicit modes.

    ``connectome`` retains and uses the exact sparse recurrent graph.
    ``feed_forward`` does not invoke recurrent edges and instead uses
    :func:`parameter_free_input_output_bridge`. Both modes optimize the same
    adapter and policy/value parameter tensors.
    """

    def __init__(
        self,
        agent: FlyAgent,
        *,
        learning_rate: float = 2e-4,
        value_weight: float = 0.35,
        weight_decay: float = 1e-4,
        gradient_clip: float = 1.0,
        seed: int = 7_202_026,
        state_mode: str = "connectome",
    ) -> None:
        if learning_rate <= 0 or value_weight < 0 or gradient_clip <= 0:
            raise ValueError("invalid optimization hyperparameters")
        self.agent = agent
        self.learning_rate = float(learning_rate)
        self.value_weight = float(value_weight)
        self.weight_decay = float(weight_decay)
        self.gradient_clip = float(gradient_clip)
        self.seed = int(seed)
        if state_mode not in STATE_MODES:
            raise ValueError(f"state_mode must be one of {STATE_MODES}")
        self.state_mode = state_mode
        self.parameters = [
            *self.agent.input_adapter.parameters(),
            *self.agent.policy.parameters(),
        ]
        self.optimizer = torch.optim.AdamW(
            self.parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    def _forward(self, sample: SupervisedSample) -> tuple[torch.Tensor, torch.Tensor, int]:
        board = chess.Board(sample.fen)
        target_move = chess.Move.from_uci(sample.target_uci)
        if target_move not in board.legal_moves:
            raise ValueError(f"label {sample.target_uci} is illegal for {sample.fen}")
        encoded = self.agent.encoder.encode(board, device=self.agent.device)
        if self.state_mode == "connectome":
            current = self.agent.input_adapter(encoded.tensor)
            trace = self.agent.dynamics.run(
                current,
                steps=self.agent.steps_per_move,
                state=None,
                start_step=0,
            )
            state = trace.final_state
        else:
            state = parameter_free_input_output_bridge(self.agent, encoded.tensor)
        legal_moves = list(board.legal_moves)
        legal_indices = torch.tensor(
            [UniversalMoveEncoder.index(move) for move in legal_moves],
            dtype=torch.long,
            device=self.agent.device,
        )
        target = legal_moves.index(target_move)
        logits, value = self.agent.policy.legal_logits(state, legal_indices)
        return logits, value, target

    def evaluate(self, samples: list[SupervisedSample]) -> dict[str, float | int | None]:
        self.agent.input_adapter.eval()
        self.agent.policy.eval()
        correct = 0
        value_errors: list[float] = []
        policy_losses: list[float] = []
        with torch.inference_mode():
            for sample in samples:
                logits, value, target = self._forward(sample)
                policy_losses.append(
                    float(
                        F.cross_entropy(
                            logits.unsqueeze(0),
                            torch.tensor([target], device=logits.device),
                        ).cpu()
                    )
                )
                correct += int(int(torch.argmax(logits).item()) == target)
                if sample.value_target is not None:
                    value_errors.append(abs(float(value.cpu()) - sample.value_target))
        return {
            "examples": len(samples),
            "policy_accuracy": correct / len(samples) if samples else None,
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else None,
            "value_mae": float(np.mean(value_errors)) if value_errors else None,
        }

    def fit(
        self,
        samples: list[SupervisedSample],
        *,
        epochs: int,
        checkpoint_dir: str | Path,
        label_provenance: dict[str, Any],
        run_name: str = "supervised",
    ) -> SupervisedTrainingReport:
        if not samples:
            raise ValueError("at least one supervised sample is required")
        if epochs < 1:
            raise ValueError("epochs must be positive")
        random.seed(self.seed)
        np.random.seed(self.seed % (2**32))
        torch.manual_seed(self.seed)
        before = self.evaluate(samples)
        curve: list[dict[str, Any]] = []
        optimizer_steps = 0
        order_rng = np.random.default_rng(self.seed)
        self.agent.input_adapter.train()
        self.agent.policy.train()
        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            totals = {"loss": 0.0, "policy": 0.0, "value": 0.0}
            correct = 0
            value_errors: list[float] = []
            for index in order_rng.permutation(len(samples)):
                sample = samples[int(index)]
                logits, value, target = self._forward(sample)
                target_tensor = torch.tensor([target], dtype=torch.long, device=logits.device)
                policy_loss = F.cross_entropy(
                    logits.unsqueeze(0), target_tensor, label_smoothing=0.02
                )
                if sample.value_target is None:
                    value_loss = value.sum() * 0.0
                else:
                    value_target = torch.tensor(
                        sample.value_target, dtype=torch.float32, device=value.device
                    )
                    value_loss = F.mse_loss(value, value_target)
                    value_errors.append(abs(float(value.detach().cpu()) - sample.value_target))
                loss = policy_loss + self.value_weight * value_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters, self.gradient_clip)
                self.optimizer.step()
                correct += int(int(torch.argmax(logits.detach()).item()) == target)
                totals["loss"] += float(loss.detach().cpu())
                totals["policy"] += float(policy_loss.detach().cpu())
                totals["value"] += float(value_loss.detach().cpu())
                optimizer_steps += 1
            elapsed = max(time.perf_counter() - started, 1e-9)
            epoch_metrics = EpochMetrics(
                epoch=epoch,
                examples=len(samples),
                mean_loss=totals["loss"] / len(samples),
                mean_policy_loss=totals["policy"] / len(samples),
                mean_value_loss=totals["value"] / len(samples),
                policy_accuracy_before_update=correct / len(samples),
                value_mae_before_update=(float(np.mean(value_errors)) if value_errors else None),
                examples_per_second=len(samples) / elapsed,
                cumulative_optimizer_steps=optimizer_steps,
            )
            curve.append(epoch_metrics.as_dict())
        after = self.evaluate(samples)
        checkpoint = self._save_checkpoint(
            checkpoint_dir,
            run_name=run_name,
            optimizer_steps=optimizer_steps,
            label_provenance=label_provenance,
            learning_curve=curve,
        )
        return SupervisedTrainingReport(
            samples=len(samples),
            epochs=epochs,
            optimizer_steps=optimizer_steps,
            checkpoint=str(checkpoint),
            before=before,
            after=after,
            learning_curve=curve,
            state_mode=self.state_mode,
            topology={
                "dataset": self.agent.graph.dataset_id,
                "biological": not self.agent.graph.is_synthetic,
                "node_count": self.agent.graph.node_count,
                "edge_count": self.agent.graph.edge_count,
                "fixed_during_training": True,
                "recurrent_topology_used": self.state_mode == "connectome",
                "biological_topology_used": (
                    self.state_mode == "connectome" and not self.agent.graph.is_synthetic
                ),
                "trainable_parameters": sum(parameter.numel() for parameter in self.parameters),
                "feed_forward_bridge": (
                    "parameter-free linear input-to-output resampling"
                    if self.state_mode == "feed_forward"
                    else None
                ),
            },
            trained_components=["engineered input adapter", "engineered policy/value readout"],
            frozen_components=[
                "connectome node identities",
                "connectome directed edges",
                "connectome edge weights",
                (
                    "engineered sparse recurrent dynamics"
                    if self.state_mode == "connectome"
                    else "engineered sparse recurrent dynamics (not invoked)"
                ),
            ],
            label_provenance=label_provenance,
        )

    def _save_checkpoint(
        self,
        checkpoint_dir: str | Path,
        *,
        run_name: str,
        optimizer_steps: int,
        label_provenance: dict[str, Any],
        learning_curve: list[dict[str, Any]],
    ) -> Path:
        directory = Path(checkpoint_dir).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(
            character for character in run_name if character.isalnum() or character in "-_"
        )
        safe_name = safe_name or "supervised"
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = directory / f"fly-{safe_name}-{stamp}.pt"
        descriptor = {
            "format_version": 2,
            **checkpoint_identity(self.agent),
            "created_at": datetime.now(UTC).isoformat(),
            "game_id": None,
            "dataset": self.agent.graph.dataset_id,
            "graph_node_ids": self.agent.graph.node_ids,
            "policy_state_dict": self.agent.policy.state_dict(),
            "input_adapter_state_dict": self.agent.input_adapter.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "training_steps": optimizer_steps,
            "training_kind": "offline_supervised_bootstrap",
            "fixed_connectome": True,
            "state_mode": self.state_mode,
            "recurrent_topology_used": self.state_mode == "connectome",
            "label_provenance": label_provenance,
            "learning_curve": learning_curve,
        }
        handle, temporary_name = tempfile.mkstemp(
            prefix=".supervised-checkpoint-", suffix=".tmp", dir=directory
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
