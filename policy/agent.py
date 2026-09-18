from __future__ import annotations

from dataclasses import dataclass
from math import exp
from time import perf_counter

import torch
from torch import Tensor

import chess
from brain import BrainTrace, SparseRateDynamics
from connectome import ConnectomeGraph
from encoding import ChessPositionEncoder, EncodedPosition, UniversalMoveEncoder

from .model import ChessInputAdapter, ConnectomePolicy
from .search import BootstrapSearch


@dataclass(slots=True)
class DecisionCandidate:
    uci: str
    san: str
    probability: float
    score: float
    search_cp: float
    policy_logit: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "uci": self.uci,
            "san": self.san,
            "probability": self.probability,
            "score": self.score,
            "search_cp": self.search_cp,
            "policy_logit": self.policy_logit,
        }


@dataclass(slots=True)
class FlyDecision:
    move: chess.Move
    candidates: list[DecisionCandidate]
    value: float
    evaluation_cp: float
    confidence: float
    explanation: str
    tactical_events: list[str]
    trace: BrainTrace
    encoded: EncodedPosition
    next_state: Tensor
    next_step: int
    search_nodes: int
    legal_indices: list[int]
    combined_logits: list[float]
    legal_probabilities: list[float]
    propagation_ms: float
    policy_ms: float
    search_ms: float
    decision_ms: float


def _softmax(values: list[float], temperature: float) -> list[float]:
    if not values:
        return []
    scale = max(float(temperature), 0.05)
    peak = max(values)
    weights = [exp(max(-60.0, min(60.0, (value - peak) / scale))) for value in values]
    total = sum(weights)
    return [weight / total for weight in weights]


class FlyAgent:
    """MaleCNS-conditioned policy with a transparent non-engine chess bootstrap."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        *,
        steps_per_move: int = 12,
        leak: float = 0.32,
        gain: float = 0.88,
        search_depth: int = 2,
        policy_mix: float = 0.42,
        search_mix: float = 0.58,
        temperature: float = 0.2,
        seed: int = 7202026,
        device: str | torch.device = "cpu",
    ) -> None:
        if policy_mix < 0 or search_mix < 0 or policy_mix + search_mix <= 0:
            raise ValueError("policy/search mix weights must be non-negative and not both zero")
        self.graph = graph
        self.encoder = ChessPositionEncoder()
        self.input_adapter = ChessInputAdapter(graph, seed=seed).to(device)
        self.dynamics = SparseRateDynamics(graph, leak=leak, gain=gain, device=device).to(device)
        self.policy = ConnectomePolicy(graph, seed=seed).to(device)
        self.search = BootstrapSearch(depth=search_depth)
        self.steps_per_move = int(steps_per_move)
        total_mix = policy_mix + search_mix
        self.policy_mix = float(policy_mix / total_mix)
        self.search_mix = float(search_mix / total_mix)
        self.temperature = float(temperature)
        self.device = torch.device(device)

    def initial_state(self) -> Tensor:
        return self.dynamics.initial_state()

    def decide(
        self,
        board: chess.Board,
        *,
        state: Tensor | None = None,
        step: int = 0,
        top_candidates: int = 5,
    ) -> FlyDecision:
        decision_started = perf_counter()
        if board.is_game_over(claim_draw=True):
            raise ValueError("cannot decide a move in a finished game")
        encoded = self.encoder.encode(board, device=self.device)
        input_current = self.input_adapter(encoded.tensor)
        with torch.inference_mode():
            trace = self.dynamics.run(
                input_current,
                state=state,
                steps=self.steps_per_move,
                start_step=step,
            )
            policy_started = perf_counter()
            legal_moves = list(board.legal_moves)
            legal_indices_tensor = torch.tensor(
                [UniversalMoveEncoder.index(move) for move in legal_moves],
                dtype=torch.long,
                device=self.device,
            )
            neural_logits, neural_value = self.policy.legal_logits(
                trace.final_state, legal_indices_tensor
            )
            policy_ms = (perf_counter() - policy_started) * 1000.0

        search_started = perf_counter()
        search_result = self.search.analyse(board)
        search_ms = (perf_counter() - search_started) * 1000.0
        neural_values = neural_logits.detach().cpu().tolist()
        # Search operates in centipawns from the current mover's perspective.
        # Neural logits stay deliberately small at initialization, so the
        # transparent chess bootstrap supplies initial competence without ever
        # substituting Stockfish for the fly decision.
        combined = [
            self.search_mix * (search_result.scores[move] / 180.0)
            + self.policy_mix * float(policy_logit)
            for move, policy_logit in zip(legal_moves, neural_values, strict=True)
        ]
        probabilities = _softmax(combined, self.temperature)
        selected_index = max(
            range(len(legal_moves)),
            key=lambda index: (combined[index], legal_moves[index].uci()),
        )
        selected = UniversalMoveEncoder.require_legal(board, legal_moves[selected_index])
        ranked = sorted(
            range(len(legal_moves)),
            key=lambda index: (combined[index], legal_moves[index].uci()),
            reverse=True,
        )
        candidates = [
            DecisionCandidate(
                uci=legal_moves[index].uci(),
                san=board.san(legal_moves[index]),
                probability=float(probabilities[index]),
                score=float(combined[index]),
                search_cp=float(search_result.scores[legal_moves[index]]),
                policy_logit=float(neural_values[index]),
            )
            for index in ranked[: max(1, int(top_candidates))]
        ]
        best_cp = float(search_result.scores[selected])
        search_value = max(-1.0, min(1.0, best_cp / 900.0))
        value = self.search_mix * search_value + self.policy_mix * float(neural_value.item())
        detached_trace = trace.detached()
        return FlyDecision(
            move=selected,
            candidates=candidates,
            value=float(value),
            evaluation_cp=best_cp,
            confidence=float(probabilities[selected_index]),
            explanation=self._explain(board, selected, candidates[0]),
            tactical_events=self._events(board, selected),
            trace=detached_trace,
            encoded=encoded,
            next_state=detached_trace.final_state.clone(),
            next_step=step + self.steps_per_move,
            search_nodes=search_result.nodes,
            legal_indices=legal_indices_tensor.detach().cpu().tolist(),
            combined_logits=[float(value) for value in combined],
            legal_probabilities=[float(value) for value in probabilities],
            propagation_ms=trace.propagation_ms,
            policy_ms=policy_ms,
            search_ms=search_ms,
            decision_ms=(perf_counter() - decision_started) * 1000.0,
        )

    @staticmethod
    def _explain(board: chess.Board, move: chess.Move, candidate: DecisionCandidate) -> str:
        facts: list[str] = []
        if board.is_capture(move):
            facts.append("captures material")
        if board.gives_check(move):
            facts.append("gives check")
        if board.is_castling(move):
            facts.append("castles the king")
        if move.promotion:
            facts.append(f"promotes to {chess.piece_name(move.promotion)}")
        piece = board.piece_at(move.from_square)
        if not facts and piece is not None:
            piece_name = chess.piece_name(piece.piece_type)
            target_name = chess.square_name(move.to_square)
            facts.append(f"moves the {piece_name} to {target_name}")
        facts.append(f"bootstrap search scored it {candidate.search_cp:+.0f} cp")
        return f"{candidate.san} selected: " + "; ".join(facts) + "."

    @staticmethod
    def _events(board: chess.Board, move: chess.Move) -> list[str]:
        events: list[str] = []
        if board.is_capture(move):
            events.append("capture")
        if board.gives_check(move):
            events.append("check")
        if board.is_castling(move):
            events.append("castling")
        if move.promotion:
            events.append("promotion")
        piece = board.piece_at(move.from_square)
        if piece and piece.piece_type in {chess.KNIGHT, chess.BISHOP}:
            home_rank = 0 if piece.color == chess.WHITE else 7
            if chess.square_rank(move.from_square) == home_rank:
                events.append("development")
        return events

    def provenance(self) -> dict[str, object]:
        return {
            "connectome": self.dynamics.provenance(),
            "input_adapter": self.input_adapter.provenance(self.graph),
            "output": {
                "engineered": True,
                "readout": self.policy.provenance(),
                "universal_move_space": UniversalMoveEncoder.size,
                "strict_legal_mask": True,
                "policy_mix": self.policy_mix,
                "search_mix": self.search_mix,
                "bootstrap": "in-process deterministic alpha-beta; no Stockfish",
            },
        }
