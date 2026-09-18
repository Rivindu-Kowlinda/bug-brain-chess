from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import chess.pgn
import numpy as np
import torch
from torch import Tensor

import chess
from backend.config import Settings
from backend.persistence import SQLiteRepository, TimelineRecord, utc_now
from connectome import ConnectomeGraph
from encoding import UniversalMoveEncoder
from policy import DecisionCandidate, FlyAgent
from policy.opponents import ComputerOpponent, clamp_difficulty
from training import PostGameTrainer, load_checkpoint

Broadcast = Callable[[str, dict[str, Any]], Awaitable[None]]

MODE_ALIASES = {
    "fly": "human_vs_fly",
    "play_fly": "human_vs_fly",
    "human-vs-fly": "human_vs_fly",
    "human_vs_fly": "human_vs_fly",
    "computer": "human_vs_computer",
    "human-vs-computer": "human_vs_computer",
    "human_vs_computer": "human_vs_computer",
    "fly-vs-engine": "fly_vs_engine",
    "fly_vs_engine": "fly_vs_engine",
    "self-play": "self_play",
    "self_play": "self_play",
    "replay": "replay",
}

FLY_USING_MODES = frozenset({"human_vs_fly", "fly_vs_engine", "self_play"})
POSTGAME_TRAINING_MODES = frozenset({"human_vs_fly", "fly_vs_engine"})


def normalize_mode(value: str) -> str:
    try:
        return MODE_ALIASES[value.strip().lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported game mode: {value}") from exc


def normalize_color(value: str | None, default: str = "white") -> str:
    normalized = (value or default).strip().lower()
    if normalized not in {"white", "black"}:
        raise ValueError("color must be 'white' or 'black'")
    return normalized


def colour_bool(value: str) -> chess.Color:
    return chess.WHITE if value == "white" else chess.BLACK


@dataclass(slots=True)
class GameSession:
    id: str
    mode: str
    board: chess.Board
    initial_fen: str
    human_color: str | None
    fly_color: str | None
    difficulty: int
    opponent: str
    opponent_backend: str
    opponent_rating: float | None
    opponent_rating_source: str
    rating_eligible: bool
    fly_rating_before: float
    started_at: str
    status: str = "active"
    result: str | None = None
    termination_reason: str | None = None
    completed_at: str | None = None
    fly_rating_after: float | None = None
    move_history: list[dict[str, Any]] = field(default_factory=list)
    sequence: int = 0
    brain_step: int = 0
    brain_state: Tensor | None = None
    brain_delta: Tensor | None = None
    candidates: list[DecisionCandidate] = field(default_factory=list)
    value: float = 0.0
    evaluation_cp: float = 0.0
    confidence: float = 0.0
    explanation: str = ""
    tactical_events: list[str] = field(default_factory=list)
    propagation_ms: float = 0.0
    policy_ms: float = 0.0
    search_ms: float = 0.0
    decision_ms: float = 0.0
    last_move: str | None = None
    fly_animation: dict[str, Any] = field(
        default_factory=lambda: {"state": "IDLE", "source": None, "target": None, "progress": 0.0}
    )
    training_report: dict[str, Any] | None = None

    @property
    def turn_name(self) -> str:
        return "white" if self.board.turn else "black"


class GameService:
    """Authoritative legal game state, MaleCNS decisions, persistence and replay."""

    def __init__(
        self,
        settings: Settings,
        graph: ConnectomeGraph,
        repository: SQLiteRepository,
        *,
        broadcaster: Broadcast | None = None,
    ) -> None:
        self.settings = settings
        self.graph = graph
        self.repository = repository
        self.agent = FlyAgent(
            graph,
            steps_per_move=settings.connectome.steps_per_move,
            leak=settings.connectome.leak,
            gain=settings.connectome.gain,
            search_depth=settings.agent.search_depth,
            policy_mix=settings.agent.policy_mix,
            search_mix=settings.agent.search_mix,
            temperature=settings.agent.temperature,
            seed=settings.agent.seed,
        )
        self.trainer = PostGameTrainer(self.agent, repository, settings.checkpoint_dir)
        self.loaded_checkpoint: dict[str, Any] | None = None
        self.checkpoint_load_error: str | None = None
        self.checkpoint_selection = {
            "strategy": (
                "explicit_configuration"
                if settings.checkpoint_path is not None
                else "database_latest_compatible"
            ),
            "configured_path": (
                str(settings.checkpoint_path.resolve())
                if settings.checkpoint_path is not None
                else None
            ),
        }
        if settings.checkpoint_path is not None:
            try:
                self.loaded_checkpoint = {
                    **load_checkpoint(self.agent, settings.checkpoint_path),
                    "selection_source": "explicit_configuration",
                    "active_in_memory": True,
                }
            except (OSError, RuntimeError, ValueError) as exc:
                resolved = settings.checkpoint_path.expanduser().resolve()
                raise RuntimeError(f"failed to load explicit checkpoint {resolved}: {exc}") from exc
        else:
            for checkpoint in repository.list_checkpoints(limit=20):
                try:
                    self.loaded_checkpoint = {
                        **load_checkpoint(self.agent, checkpoint["path"]),
                        "selection_source": "database_recorded_checkpoint",
                        "database_checkpoint_id": checkpoint["id"],
                        "active_in_memory": True,
                    }
                    self.checkpoint_load_error = None
                    break
                except (OSError, RuntimeError, ValueError) as exc:
                    self.checkpoint_load_error = (
                        f"database checkpoint {checkpoint['path']} was skipped: {exc}"
                    )
        self.sessions: dict[str, GameSession] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._autoplay: dict[str, asyncio.Task[None]] = {}
        # This lock is the sole gateway to shared model inference, mutation and
        # registration of a new game that may later consume the model.
        self._model_lock = asyncio.Lock()
        self._deferred_training_games = repository.pending_training_game_ids()
        self._broadcast = broadcaster or self._noop_broadcast

    @staticmethod
    async def _noop_broadcast(_game_id: str, _payload: dict[str, Any]) -> None:
        return None

    def set_broadcaster(self, broadcaster: Broadcast) -> None:
        self._broadcast = broadcaster

    async def create_game(
        self,
        *,
        mode: str,
        human_color: str | None = "white",
        difficulty: int = 8,
        opponent_rating: float | None = None,
        initial_fen: str | None = None,
    ) -> dict[str, Any]:
        normalized_mode = normalize_mode(mode)
        if normalized_mode == "replay":
            raise ValueError("replay mode opens a saved game; it does not create one")
        difficulty = clamp_difficulty(difficulty)
        rating_was_supplied = opponent_rating is not None
        opponent_rating_source = "user_supplied" if rating_was_supplied else "unrated"
        rating_eligible = False
        human = normalize_color(human_color) if normalized_mode.startswith("human_") else None
        if normalized_mode == "human_vs_fly":
            fly_color = "black" if human == "white" else "white"
            opponent = "human"
            opponent_backend = "human"
            if opponent_rating is None:
                opponent_rating = 1200.0
                opponent_rating_source = "default_human_assumption"
            rating_eligible = True
        elif normalized_mode == "fly_vs_engine":
            fly_color = "white"
            computer = ComputerOpponent(difficulty)
            opponent = computer.label
            opponent_backend = computer.backend
            if computer.backend == "stockfish" and opponent_rating is None:
                opponent_rating = float(computer.nominal_elo)
                opponent_rating_source = "stockfish_uci_nominal_target"
            elif computer.backend == "bootstrap-fallback" and opponent_rating is None:
                opponent_rating_source = "uncalibrated_bootstrap_unrated"
            # A fallback result is never entered into the Fly Elo history. An
            # explicitly supplied number is retained as user context only.
            rating_eligible = computer.backend == "stockfish"
        elif normalized_mode == "self_play":
            fly_color = "both"
            opponent = "fly-self"
            opponent_backend = "fly"
        else:
            fly_color = None
            computer = ComputerOpponent(difficulty)
            opponent = computer.label
            opponent_backend = computer.backend
        if opponent_rating is None and normalized_mode != "fly_vs_engine":
            opponent_rating = 1200.0
            opponent_rating_source = "default_unrated_context"
        board = chess.Board(initial_fen) if initial_fen else chess.Board()
        if not board.is_valid():
            raise ValueError("initial_fen must describe a valid chess position")
        identifier = str(uuid.uuid4())
        async with self._model_lock:
            rating = self.repository.rating_state()
            session = GameSession(
                id=identifier,
                mode=normalized_mode,
                board=board,
                initial_fen=board.fen(),
                human_color=human,
                fly_color=fly_color,
                difficulty=difficulty,
                opponent=opponent,
                opponent_backend=opponent_backend,
                opponent_rating=float(opponent_rating) if opponent_rating is not None else None,
                opponent_rating_source=opponent_rating_source,
                rating_eligible=rating_eligible,
                fly_rating_before=rating.rating,
                started_at=utc_now(),
                brain_state=self.agent.initial_state().detach().cpu(),
                brain_delta=torch.zeros(self.graph.node_count, dtype=torch.float32),
            )
            self.sessions[identifier] = session
            self._locks[identifier] = asyncio.Lock()
            self.repository.create_game(self._persistent_game(session))
            self._append_frame(session, "initial", payload={"event": "game_started"})
        await self._emit(session, "game_started")

        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            await self._finish(session, outcome.result(), reason=outcome.termination.name.lower())
            return self.snapshot(session)

        # Human modes return only after the non-human opening move has completed.
        # Awaiting it here keeps the create response immediately playable and avoids
        # racing a background move event against the client's WebSocket subscription.
        if normalized_mode in {"human_vs_fly", "human_vs_computer"} and (
            session.turn_name != human
        ):
            await self.play_next_ai(identifier)
        elif normalized_mode in {"fly_vs_engine", "self_play"}:
            self._autoplay[identifier] = asyncio.create_task(self._autoplay_game(identifier))
        return self.snapshot(session)

    async def _autoplay_game(self, game_id: str) -> None:
        try:
            while True:
                session = self.require_session(game_id)
                if session.status != "active" or len(session.move_history) >= 300:
                    break
                await self.play_next_ai(game_id)
                await asyncio.sleep(0.04)
            session = self.require_session(game_id)
            if session.status == "active" and len(session.move_history) >= 300:
                await self._finish(session, "1/2-1/2", reason="ply_limit")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            session = self.sessions.get(game_id)
            if session is not None:
                session.status = "error"
                self.repository.update_game(game_id, status="error")
                await self._emit(session, "error", {"detail": str(exc)})

    async def resume_game(self, game_id: str) -> dict[str, Any]:
        """Explicitly resume a saved game; viewing a replay alone never starts play."""
        session = self.require_session(game_id)
        if session.status == "active":
            if session.mode in {"fly_vs_engine", "self_play"}:
                running = self._autoplay.get(game_id)
                if running is None or running.done():
                    self._autoplay[game_id] = asyncio.create_task(self._autoplay_game(game_id))
            elif session.turn_name != session.human_color:
                async with self._locks[game_id]:
                    # Reconnect can race the original move request. Recheck after
                    # acquiring the lock so it never makes the same AI turn twice.
                    if session.status == "active" and session.turn_name != session.human_color:
                        await self._play_ai_unlocked(session)
        return self.snapshot(session)

    def require_session(self, game_id: str) -> GameSession:
        session = self.sessions.get(game_id)
        if session is not None:
            return session
        stored = self.repository.get_game(game_id)
        if stored is None:
            raise KeyError(game_id)
        board = chess.Board(stored["initial_fen"])
        for item in stored["move_history"]:
            board.push_uci(item["uci"])
        frames = self.repository.timeline(game_id, limit=128, include_arrays=True, latest=True)
        latest_neural = next(
            (frame for frame in reversed(frames) if frame.neural_state is not None), None
        )
        metadata = stored.get("metadata", {})
        latest_decision = next(
            (frame.payload for frame in reversed(frames) if frame.phase == "decision"), {}
        )
        terminal_frame = next(
            (frame.payload for frame in reversed(frames) if frame.phase == "completed"), {}
        )
        opponent_backend = str(metadata.get("opponent_backend", stored["opponent"]))
        opponent_rating_source = str(
            metadata.get("opponent_rating_source", "legacy_explicit_or_default")
        )
        if opponent_rating_source == "explicit":
            opponent_rating_source = "user_supplied"
        rating_eligible = bool(
            metadata.get(
                "rating_eligible",
                not (
                    stored["mode"] == "fly_vs_engine" and opponent_backend == "bootstrap-fallback"
                ),
            )
        )
        opponent_rating = stored["opponent_rating"]
        if (
            stored["mode"] == "fly_vs_engine"
            and opponent_backend == "bootstrap-fallback"
            and opponent_rating_source != "user_supplied"
        ):
            opponent_rating = None
            opponent_rating_source = "uncalibrated_bootstrap_unrated"
            rating_eligible = False
        session = GameSession(
            id=stored["id"],
            mode=stored["mode"],
            board=board,
            initial_fen=stored["initial_fen"],
            human_color=stored["human_color"],
            fly_color=stored["fly_color"],
            difficulty=stored["difficulty"] or 8,
            opponent=stored["opponent"],
            opponent_backend=opponent_backend,
            opponent_rating=opponent_rating,
            opponent_rating_source=opponent_rating_source,
            rating_eligible=rating_eligible,
            fly_rating_before=stored["fly_rating_before"],
            started_at=stored["started_at"],
            status=stored["status"],
            result=stored["result"],
            termination_reason=metadata.get("termination_reason", terminal_frame.get("reason")),
            completed_at=stored["completed_at"],
            fly_rating_after=stored["fly_rating_after"],
            move_history=stored["move_history"],
            sequence=(frames[-1].sequence + 1) if frames else 0,
            brain_step=int(metadata.get("brain_step", 0)),
            brain_state=torch.from_numpy(latest_neural.neural_state.copy())
            if latest_neural
            else self.agent.initial_state().cpu(),
            brain_delta=torch.zeros(self.graph.node_count),
            candidates=[
                DecisionCandidate(**candidate)
                for candidate in metadata.get("candidates", latest_decision.get("candidates", []))
            ],
            value=float(metadata.get("value", 0.0)),
            evaluation_cp=float(metadata.get("evaluation_cp", 0.0)),
            confidence=float(metadata.get("confidence", 0.0)),
            explanation=str(metadata.get("explanation", "")),
            tactical_events=list(metadata.get("tactical_events", [])),
            propagation_ms=float(metadata.get("propagation_ms", 0.0)),
            policy_ms=float(metadata.get("policy_ms", 0.0)),
            search_ms=float(metadata.get("search_ms", 0.0)),
            decision_ms=float(metadata.get("decision_ms", 0.0)),
            last_move=stored["move_history"][-1]["uci"] if stored["move_history"] else None,
            training_report=metadata.get("training_report"),
        )
        session.fly_animation = {
            "state": self._terminal_animation(session)
            if session.status == "completed"
            else "WAITING",
            "source": None,
            "target": None,
            "progress": 1.0,
        }
        self.sessions[game_id] = session
        self._locks[game_id] = asyncio.Lock()
        return session

    async def submit_human_move(self, game_id: str, move_uci: str) -> dict[str, Any]:
        session = self.require_session(game_id)
        if session.mode not in {"human_vs_fly", "human_vs_computer"}:
            raise ValueError("this mode does not accept human moves")
        async with self._locks[game_id]:
            if session.status != "active":
                raise ValueError("game is not active")
            if session.human_color != session.turn_name:
                raise ValueError("it is not the human player's turn")
            move = UniversalMoveEncoder.require_legal(session.board, move_uci)
            await self._apply_move(session, move, actor="human")
            if session.status == "active":
                await self._play_ai_unlocked(session)
        return self.snapshot(session)

    async def play_next_ai(self, game_id: str) -> dict[str, Any]:
        session = self.require_session(game_id)
        async with self._locks[game_id]:
            if session.status != "active":
                return self.snapshot(session)
            await self._play_ai_unlocked(session)
        return self.snapshot(session)

    async def _play_ai_unlocked(self, session: GameSession) -> None:
        if session.mode == "human_vs_fly":
            if session.turn_name != session.fly_color:
                raise ValueError("it is not the fly's turn")
            await self._play_fly(session)
        elif session.mode == "human_vs_computer":
            if session.turn_name == session.human_color:
                raise ValueError("it is not the computer's turn")
            opponent = ComputerOpponent(session.difficulty)
            move = await asyncio.to_thread(opponent.choose, session.board.copy(stack=True))
            await self._apply_move(session, move, actor=opponent.backend)
        elif session.mode == "fly_vs_engine":
            if session.turn_name == session.fly_color:
                await self._play_fly(session)
            else:
                opponent = ComputerOpponent(session.difficulty)
                move = await asyncio.to_thread(opponent.choose, session.board.copy(stack=True))
                await self._apply_move(session, move, actor=opponent.backend)
        elif session.mode == "self_play":
            await self._play_fly(session)
        else:
            raise ValueError(f"mode {session.mode} has no AI turn")

    async def _play_fly(self, session: GameSession) -> None:
        session.fly_animation = {
            "state": "THINKING",
            "source": None,
            "target": None,
            "progress": 0.0,
        }
        self._append_frame(session, "thinking_start", payload={"event": "fly_thinking"})
        await self._emit(session, "fly_thinking")
        state = (
            session.brain_state.to(self.agent.device) if session.brain_state is not None else None
        )
        board_copy = session.board.copy(stack=True)
        async with self._model_lock:
            decision = await asyncio.to_thread(
                self.agent.decide,
                board_copy,
                state=state,
                step=session.brain_step,
                top_candidates=self.settings.agent.top_candidates,
            )
        encoded_array = decision.encoded.tensor.detach().cpu().numpy().astype(np.float32)
        for offset, (neural_state, delta) in enumerate(
            zip(decision.trace.states, decision.trace.deltas, strict=True), start=1
        ):
            absolute_step = decision.trace.start_step + offset
            activity_summary = self._activity_summary(
                neural_state,
                delta,
                propagation_ms=decision.trace.step_ms[offset - 1],
            )
            self._append_frame(
                session,
                "thinking",
                neural_state=neural_state.numpy(),
                encoded_input=encoded_array,
                payload={
                    "brain_step": absolute_step,
                    "step_in_move": offset,
                    "total_steps": len(decision.trace.states),
                    "neural_summary": activity_summary,
                    "fly_animation": {
                        "state": "THINKING",
                        "source": None,
                        "target": None,
                        "progress": offset / len(decision.trace.states),
                    },
                },
            )
            await self._broadcast(
                session.id,
                {
                    "type": "neural_step",
                    "game_id": session.id,
                    "frame": {
                        "step": absolute_step,
                        "step_in_move": offset,
                        "total_steps": len(decision.trace.states),
                        "activity": neural_state.tolist(),
                        "delta": delta.tolist(),
                        "summary": activity_summary,
                        "exact": True,
                        "source": "policy connectome state",
                    },
                },
            )
            if self.settings.telemetry.animation_phase_delay > 0:
                # Present the already-computed exact states at an observable rate.
                # This pacing never changes the neural integration step or tensor.
                await asyncio.sleep(
                    max(
                        1 / max(1, self.settings.telemetry.visualization_hz),
                        self.settings.telemetry.neural_presentation_seconds
                        / len(decision.trace.states),
                    )
                )
        session.brain_state = decision.next_state
        session.brain_delta = decision.trace.deltas[-1].clone()
        session.brain_step = decision.next_step
        session.candidates = decision.candidates
        session.value = decision.value
        session.evaluation_cp = decision.evaluation_cp
        session.confidence = decision.confidence
        session.explanation = decision.explanation
        session.tactical_events = decision.tactical_events
        session.propagation_ms = decision.propagation_ms
        session.policy_ms = decision.policy_ms
        session.search_ms = decision.search_ms
        session.decision_ms = decision.decision_ms
        source = chess.square_name(decision.move.from_square)
        target = chess.square_name(decision.move.to_square)
        for animation_state, progress in (
            ("FLYING", 0.28),
            ("HOVERING", 0.58),
            ("SELECTING", 0.82),
        ):
            await self._animate_fly(
                session,
                state=animation_state,
                source=source,
                target=target,
                progress=progress,
            )
        selected_universal = UniversalMoveEncoder.index(decision.move)
        selected_index = decision.legal_indices.index(selected_universal)
        self._append_frame(
            session,
            "decision",
            move_uci=decision.move.uci(),
            neural_state=decision.next_state.numpy(),
            encoded_input=encoded_array,
            payload={
                "selected_move": decision.move.uci(),
                "selected_index": selected_index,
                "legal_indices": decision.legal_indices,
                "combined_logits": decision.combined_logits,
                "policy_probabilities": decision.legal_probabilities,
                "candidates": [candidate.as_dict() for candidate in decision.candidates],
                "value": decision.value,
                "evaluation_cp": decision.evaluation_cp,
                "confidence": decision.confidence,
                "interpreted_decision_trace": decision.explanation,
                "tactical_events": decision.tactical_events,
                "search_nodes": decision.search_nodes,
                "timing": {
                    "propagation_ms": decision.propagation_ms,
                    "policy_ms": decision.policy_ms,
                    "search_ms": decision.search_ms,
                    "decision_ms": decision.decision_ms,
                },
                "brain_step": decision.next_step,
                "fly_animation": session.fly_animation,
            },
        )
        await self._emit(session, "fly_decision")
        await self._apply_move(session, decision.move, actor="fly")
        if session.status == "active":
            session.fly_animation = {
                "state": "WAITING",
                "source": target,
                "target": None,
                "progress": 1.0,
            }
            self._append_frame(
                session,
                "animation",
                neural_state=session.brain_state.numpy()
                if session.brain_state is not None
                else None,
                payload={"fly_animation": session.fly_animation},
            )
            await self._emit(session, "fly_animation", {"animation": session.fly_animation})

    async def _apply_move(self, session: GameSession, move: chess.Move, *, actor: str) -> None:
        move = UniversalMoveEncoder.require_legal(session.board, move)
        if actor != "fly":
            session.candidates = []
            session.value = 0.0
            session.evaluation_cp = 0.0
            session.confidence = 0.0
            session.explanation = ""
            session.tactical_events = []
            session.propagation_ms = 0.0
            session.policy_ms = 0.0
            session.search_ms = 0.0
            session.decision_ms = 0.0
        san = session.board.san(move)
        source = chess.square_name(move.from_square)
        target = chess.square_name(move.to_square)
        moved_piece = session.board.piece_at(move.from_square)
        session.board.push(move)
        timestamp = utc_now()
        item = {
            "ply": len(session.move_history) + 1,
            "uci": move.uci(),
            "san": san,
            "actor": actor,
            "fen": session.board.fen(),
            "initial_fen": session.initial_fen,
            "timestamp": timestamp,
        }
        session.move_history.append(item)
        session.last_move = move.uci()
        session.fly_animation = {
            "state": "MOVING" if actor == "fly" else "WAITING",
            "source": source,
            "target": target,
            "progress": 1.0,
            "started_at": timestamp,
            "duration_ms": self._animation_duration("MOVING") * 1000 if actor == "fly" else 440,
            "piece_type": moved_piece.symbol().lower() if moved_piece is not None else "p",
        }
        self._append_frame(
            session,
            "move",
            move_uci=move.uci(),
            neural_state=session.brain_state.numpy() if session.brain_state is not None else None,
            payload={
                "move": item,
                "fly_animation": session.fly_animation,
                "candidates": [candidate.as_dict() for candidate in session.candidates],
                "value": session.value,
                "evaluation_cp": session.evaluation_cp,
            },
        )
        self._persist_progress(session)
        await self._emit(session, "move")
        if actor == "fly":
            duration = self._animation_duration("MOVING")
            if duration > 0:
                await asyncio.sleep(duration)
        outcome = session.board.outcome(claim_draw=True)
        if outcome is not None:
            await self._finish(session, outcome.result(), reason=outcome.termination.name.lower())

    async def resign(self, game_id: str) -> dict[str, Any]:
        session = self.require_session(game_id)
        async with self._locks[game_id]:
            if session.status != "active":
                raise ValueError("game is not active")
            if session.mode.startswith("human_"):
                resigning = colour_bool(session.human_color or "white")
            else:
                resigning = session.board.turn
            result = "0-1" if resigning == chess.WHITE else "1-0"
            await self._finish(session, result, reason="resignation")
        return self.snapshot(session)

    async def _finish(self, session: GameSession, result: str, *, reason: str) -> None:
        training_event: str | None = None
        async with self._model_lock:
            if session.status == "completed":
                return
            # Completion and the active-game check are one atomic model-coordination
            # transaction. This makes exactly the last Fly completion eligible to
            # drain deferred historical replay work.
            session.status = "completed"
            session.result = result
            session.termination_reason = reason
            session.completed_at = utc_now()
            elo_change = None
            if (
                session.fly_color in {"white", "black"}
                and session.mode in POSTGAME_TRAINING_MODES
                and session.rating_eligible
                and session.opponent_rating is not None
            ):
                if result == "1/2-1/2":
                    score = 0.5
                elif (result == "1-0" and session.fly_color == "white") or (
                    result == "0-1" and session.fly_color == "black"
                ):
                    score = 1.0
                else:
                    score = 0.0
                elo_change = self.repository.record_elo(
                    game_id=session.id,
                    opponent_rating=session.opponent_rating,
                    score=score,
                    k_factor=self.settings.elo.k_factor,
                )
                session.fly_rating_after = elo_change.after
            else:
                session.fly_rating_after = self.repository.rating_state().rating
            session.fly_animation = {
                "state": self._terminal_animation(session),
                "source": None,
                "target": None,
                "progress": 1.0,
            }
            self._append_frame(
                session,
                "completed",
                neural_state=(
                    session.brain_state.numpy() if session.brain_state is not None else None
                ),
                payload={
                    "result": result,
                    "reason": reason,
                    "elo_change": elo_change.as_dict() if elo_change else None,
                    "rating_provenance": self._rating_provenance(session),
                    "fly_animation": session.fly_animation,
                },
            )
            self._persist_progress(session)

            if self.settings.train_after_game and (
                session.mode in POSTGAME_TRAINING_MODES
                or (session.mode in FLY_USING_MODES and self._deferred_training_games)
            ):
                active_game_ids = self._active_fly_game_ids()
                if active_game_ids:
                    self._deferred_training_games.add(session.id)
                    session.training_report = {
                        "status": "deferred",
                        "reason": "active_fly_games",
                        "active_fly_game_ids": active_game_ids,
                        "pending_game_ids": sorted(self._deferred_training_games),
                        "note": (
                            "No parameters changed; historical replay will run after the "
                            "last active Fly-using game completes."
                        ),
                    }
                    training_event = "training_deferred"
                else:
                    deferred_game_ids = sorted(self._deferred_training_games)
                    try:
                        report = await asyncio.to_thread(self.trainer.train_after_game, session.id)
                        report_payload = report.as_dict()
                        session.training_report = {
                            **report_payload,
                            "status": "completed" if report.steps else "skipped_no_samples",
                            "trigger_game_id": session.id,
                            "included_deferred_game_ids": deferred_game_ids,
                            "coordination": "exclusive_model_lock",
                        }
                        if report.checkpoint:
                            self.loaded_checkpoint = {
                                "path": report.checkpoint,
                                "game_id": session.id,
                                "training_steps": report.steps,
                                "training_kind": "postgame_historical_replay",
                                "selection_source": "postgame_training",
                                "active_in_memory": True,
                            }
                        self._resolve_deferred_training(
                            deferred_game_ids,
                            trigger_game_id=session.id,
                            checkpoint=report.checkpoint,
                            updated=report.steps > 0,
                        )
                        self._deferred_training_games.clear()
                        training_event = "training_completed"
                    except Exception as exc:
                        self._deferred_training_games.update(deferred_game_ids)
                        self._deferred_training_games.add(session.id)
                        session.training_report = {
                            "status": "failed",
                            "error": str(exc),
                            "pending_game_ids": sorted(self._deferred_training_games),
                            "note": (
                                "No concurrent inference was allowed during this failed attempt."
                            ),
                        }
                        training_event = "training_failed"
                self._persist_progress(session)

        # Emission happens after releasing the coordination lock. A broadcaster
        # can therefore call back into the service without lock-order deadlocks.
        await self._emit(session, "game_completed")
        if training_event is not None:
            await self._emit(session, training_event)

    def _active_fly_game_ids(self) -> list[str]:
        return self.repository.active_fly_game_ids()

    def _resolve_deferred_training(
        self,
        game_ids: list[str],
        *,
        trigger_game_id: str,
        checkpoint: str | None,
        updated: bool,
    ) -> None:
        for game_id in game_ids:
            deferred = self.require_session(game_id)
            if deferred.training_report is None:
                continue
            deferred.training_report = {
                **deferred.training_report,
                "status": ("included_in_later_training" if updated else "resolved_without_samples"),
                "resolved_by_game_id": trigger_game_id,
                "checkpoint": checkpoint,
            }
            self._persist_progress(deferred)

    def model_coordination(self) -> dict[str, Any]:
        """Expose the runtime synchronization policy without claiming activity is training."""

        return {
            "strategy": "single exclusive lock for Fly inference, training, and game creation",
            "lock_held": self._model_lock.locked(),
            "active_fly_game_ids": self._active_fly_game_ids(),
            "deferred_training_game_ids": sorted(self._deferred_training_games),
            "training_policy": "defer until no Fly-using game remains active",
        }

    def _terminal_animation(self, session: GameSession) -> str:
        if session.result == "1/2-1/2":
            return "DRAW"
        if session.fly_color not in {"white", "black"}:
            return "WAITING"
        fly_won = (session.result == "1-0" and session.fly_color == "white") or (
            session.result == "0-1" and session.fly_color == "black"
        )
        return "WIN" if fly_won else "LOSS"

    async def _animate_fly(
        self,
        session: GameSession,
        *,
        state: str,
        source: str,
        target: str,
        progress: float,
    ) -> None:
        session.fly_animation = {
            "state": state,
            "source": source,
            "target": target,
            "progress": progress,
            "started_at": utc_now(),
            "duration_ms": self._animation_duration(state) * 1000,
            "piece_type": (
                session.board.piece_at(chess.parse_square(source)).symbol().lower()
                if session.board.piece_at(chess.parse_square(source)) is not None
                else "p"
            ),
        }
        self._append_frame(
            session,
            "animation",
            neural_state=session.brain_state.numpy() if session.brain_state is not None else None,
            payload={"fly_animation": session.fly_animation},
        )
        await self._emit(session, "fly_animation", {"animation": session.fly_animation})
        delay = self._animation_duration(state)
        if delay > 0:
            await asyncio.sleep(delay)

    def _animation_duration(self, state: str) -> float:
        """Shared presentation durations; zero animation delay disables pacing in tests."""

        seconds = {"FLYING": 0.8, "HOVERING": 0.3, "SELECTING": 0.4, "MOVING": 1.1}
        scale = max(0.0, self.settings.telemetry.animation_phase_delay) / 0.12
        return seconds.get(state, 0.12) * scale

    def _append_frame(
        self,
        session: GameSession,
        phase: str,
        *,
        move_uci: str | None = None,
        payload: dict[str, Any] | None = None,
        neural_state: np.ndarray | None = None,
        encoded_input: np.ndarray | None = None,
    ) -> None:
        self.repository.append_timeline(
            TimelineRecord(
                game_id=session.id,
                sequence=session.sequence,
                timestamp=utc_now(),
                fen=session.board.fen(),
                move_uci=move_uci,
                phase=phase,
                payload=payload or {},
                neural_state=neural_state,
                encoded_input=encoded_input,
            )
        )
        session.sequence += 1

    @staticmethod
    def _activity_summary(
        state: Tensor,
        delta: Tensor | None,
        *,
        propagation_ms: float = 0.0,
    ) -> dict[str, float | int]:
        absolute = state.abs()
        return {
            "mean": float(state.mean()),
            "mean_absolute": float(absolute.mean()),
            "maximum": float(state.max()),
            "minimum": float(state.min()),
            "active_neurons": int((absolute > 0.05).sum()),
            "delta_l2": float(torch.linalg.vector_norm(delta)) if delta is not None else 0.0,
            "propagation_ms": float(propagation_ms),
        }

    def _persistent_game(self, session: GameSession) -> dict[str, Any]:
        return {
            "id": session.id,
            "mode": session.mode,
            "human_color": session.human_color,
            "difficulty": session.difficulty,
            "status": session.status,
            "result": session.result,
            "opponent": session.opponent,
            "opponent_backend": session.opponent_backend,
            "opponent_rating": session.opponent_rating,
            "fly_color": session.fly_color,
            "fly_rating_before": session.fly_rating_before,
            "fly_rating_after": session.fly_rating_after,
            "initial_fen": session.initial_fen,
            "current_fen": session.board.fen(),
            "pgn": self._pgn(session),
            "move_history": session.move_history,
            "started_at": session.started_at,
            "completed_at": session.completed_at,
            "metadata": self._metadata(session),
        }

    def _persist_progress(self, session: GameSession) -> None:
        self.repository.update_game(
            session.id,
            status=session.status,
            result=session.result,
            fly_rating_after=session.fly_rating_after,
            current_fen=session.board.fen(),
            pgn=self._pgn(session),
            move_history_json=json.dumps(session.move_history, separators=(",", ":")),
            completed_at=session.completed_at,
            metadata_json=json.dumps(self._metadata(session), separators=(",", ":")),
        )

    @staticmethod
    def _metadata(session: GameSession) -> dict[str, Any]:
        return {
            "brain_step": session.brain_step,
            "value": session.value,
            "evaluation_cp": session.evaluation_cp,
            "confidence": session.confidence,
            "explanation": session.explanation,
            "candidates": [candidate.as_dict() for candidate in session.candidates],
            "tactical_events": session.tactical_events,
            "propagation_ms": session.propagation_ms,
            "policy_ms": session.policy_ms,
            "search_ms": session.search_ms,
            "decision_ms": session.decision_ms,
            "training_report": session.training_report,
            "termination_reason": session.termination_reason,
            "opponent_backend": session.opponent_backend,
            "opponent_rating_source": session.opponent_rating_source,
            "opponent_rating": session.opponent_rating,
            "rating_eligible": session.rating_eligible,
            "rating_provenance": GameService._rating_provenance(session),
        }

    @staticmethod
    def _rating_provenance(session: GameSession) -> dict[str, Any]:
        if session.opponent_backend == "bootstrap-fallback":
            note = (
                "Bootstrap fallback has no calibrated Elo; this game's result is excluded "
                "from Fly Elo updates."
            )
        elif session.opponent_rating_source == "stockfish_uci_nominal_target":
            note = (
                "Opponent rating is Stockfish's requested UCI_Elo target, not an "
                "independent measurement of playing strength."
            )
        elif session.opponent_rating_source == "user_supplied":
            note = "Opponent rating was supplied by the user."
        else:
            note = "Opponent rating uses an application default and is not independently verified."
        return {
            "source": session.opponent_rating_source,
            "opponent_rating": session.opponent_rating,
            "user_supplied": session.opponent_rating_source == "user_supplied",
            "backend": session.opponent_backend,
            "eligible_for_fly_elo": session.rating_eligible,
            "calibrated": False,
            "note": note,
        }

    @staticmethod
    def _pgn(session: GameSession) -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = "Bug Brain Chess"
        game.headers["Date"] = datetime.now(UTC).strftime("%Y.%m.%d")
        game.headers["White"] = "Fly" if session.fly_color in {"white", "both"} else "Human"
        game.headers["Black"] = (
            "Fly" if session.fly_color in {"black", "both"} else session.opponent
        )
        game.headers["Result"] = session.result or "*"
        initial = chess.Board(session.initial_fen)
        if session.initial_fen != chess.STARTING_FEN:
            game.setup(initial)
        node = game
        for item in session.move_history:
            node = node.add_variation(chess.Move.from_uci(item["uci"]))
        return str(game)

    async def _emit(
        self, session: GameSession, event: str, extra: dict[str, Any] | None = None
    ) -> None:
        payload = {"type": event, "game": self.snapshot(session)}
        if extra:
            payload.update(extra)
        await self._broadcast(session.id, payload)

    def snapshot(self, session: GameSession, *, include_timeline: bool = True) -> dict[str, Any]:
        state = session.brain_state if session.brain_state is not None else torch.zeros(0)
        delta = session.brain_delta if session.brain_delta is not None else torch.zeros_like(state)
        rating = self.repository.rating_state()
        timeline_after = max(-1, session.sequence - 129)
        timeline = (
            self.timeline_payload(session.id, after_sequence=timeline_after, limit=128)
            if include_timeline
            else []
        )
        return {
            "id": session.id,
            "mode": session.mode,
            "human_color": session.human_color,
            "fly_color": session.fly_color,
            "termination_reason": session.termination_reason,
            "sequence": session.sequence,
            "difficulty": session.difficulty,
            "opponent": session.opponent,
            "opponent_backend": session.opponent_backend,
            "opponent_rating_source": session.opponent_rating_source,
            "rated": session.rating_eligible,
            "rating_provenance": self._rating_provenance(session),
            "fen": session.board.fen(),
            "initial_fen": session.initial_fen,
            "pgn": self._pgn(session),
            "move_history": session.move_history,
            "turn": session.turn_name,
            "status": session.status,
            "result": session.result,
            "last_move": session.last_move,
            "fly": rating.as_dict(),
            "ratings": {
                "fly": rating.rating,
                "fly_before": session.fly_rating_before,
                "fly_after": session.fly_rating_after,
                "opponent": session.opponent_rating,
                "provisional": rating.provisional,
                "eligible": session.rating_eligible,
            },
            "candidates": [candidate.as_dict() for candidate in session.candidates],
            "value": session.value,
            "evaluation": session.evaluation_cp / 100.0,
            "evaluation_cp": session.evaluation_cp,
            "confidence": session.confidence,
            "interpreted_decision_trace": session.explanation,
            "tactical_events": session.tactical_events,
            "timing": {
                "propagation_ms": session.propagation_ms,
                "policy_ms": session.policy_ms,
                "search_ms": session.search_ms,
                "decision_ms": session.decision_ms,
            },
            "neural": {
                "step": session.brain_step,
                "activity": state.detach().cpu().tolist(),
                "delta": delta.detach().cpu().tolist(),
                "summary": self._activity_summary(
                    state, delta, propagation_ms=session.propagation_ms
                ),
                "propagation_ms": session.propagation_ms,
                "exact": True,
                "source": "same state consumed by policy readout",
            },
            "fly_animation": session.fly_animation,
            "timeline": timeline,
            "training": session.training_report,
            "started_at": session.started_at,
            "completed_at": session.completed_at,
        }

    def timeline_payload(
        self,
        game_id: str,
        *,
        after_sequence: int = -1,
        limit: int = 512,
        include_arrays: bool = False,
    ) -> list[dict[str, Any]]:
        # Fetch the immediately preceding frame as well, so a single replay-step
        # request can recover a genuine state change without inventing spikes.
        with_previous = include_arrays and after_sequence >= 0
        records = self.repository.timeline(
            game_id,
            after_sequence=after_sequence - 1 if with_previous else after_sequence,
            limit=limit + 1 if with_previous else limit,
            include_arrays=include_arrays,
        )
        result = []
        previous = None
        for record in records:
            if record.sequence <= after_sequence:
                previous = record
                continue
            item = {
                "sequence": record.sequence,
                "timestamp": record.timestamp,
                "fen": record.fen,
                "move_uci": record.move_uci,
                "phase": record.phase,
                **record.payload,
            }
            if include_arrays:
                item["neural_activity"] = (
                    record.neural_state.tolist() if record.neural_state is not None else None
                )
                item["encoded_input"] = (
                    record.encoded_input.tolist() if record.encoded_input is not None else None
                )
                item["exact"] = True
                if (record.phase == "thinking" and previous is not None
                        and previous.phase == "thinking"
                        and previous.sequence + 1 == record.sequence
                        and previous.neural_state is not None
                        and record.neural_state is not None):
                    item["neural_delta"] = (
                        record.neural_state - previous.neural_state
                    ).tolist()
            result.append(item)
            previous = record
        return result

    def list_games(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.repository.list_games(limit)
        return [
            {
                "id": row["id"],
                "mode": row["mode"],
                "status": row["status"],
                "result": row["result"],
                "fen": row["current_fen"],
                "started_at": row["started_at"],
                "completed_at": row["completed_at"],
                "moves": len(row["move_history"]),
                "fly_rating_before": row["fly_rating_before"],
                "fly_rating_after": row["fly_rating_after"],
                "opponent": row["opponent"],
            }
            for row in rows
        ]
