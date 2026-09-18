"""Controlled topology ablations and chess-quality measurements.

This module deliberately separates *measurements* from claims.  It can compare
the retained MaleCNS topology with engineered controls under matched position,
seed, recurrent-step, interface-initialisation and game budgets.  Stockfish is
used only as an optional offline judge; it never supplies a move to a
connectome policy in this protocol.
"""

from __future__ import annotations

import copy
import math
import os
import shutil
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import chess.engine
import numpy as np
import torch

import chess
from connectome import ConnectomeGraph, degree_preserving_rewire
from encoding import UniversalMoveEncoder
from policy import FlyAgent
from policy.search import BootstrapSearch
from training.checkpoints import load_checkpoint
from training.supervised_bootstrap import parameter_free_input_output_bridge


@dataclass(frozen=True, slots=True)
class ExperimentBudget:
    """Resource limits shared by every arm of an experiment.

    ``move_time_ms`` is a monitored soft ceiling.  Pure Python and local tensor
    calls cannot be safely interrupted mid-operation, so overruns are recorded
    rather than hidden.  The algorithmic budgets (positions, games, plies,
    recurrent steps, search depth and Stockfish nodes) are hard limits.
    """

    seed: int = 7_202_026
    positions: int = 16
    games: int = 2
    max_plies: int = 100
    recurrent_steps: int = 12
    search_depth: int = 2
    move_time_ms: float = 1_000.0
    stockfish_nodes: int = 8_000
    blunder_threshold_cp: float = 100.0

    def __post_init__(self) -> None:
        if self.positions < 1:
            raise ValueError("positions must be positive")
        if self.games < 0:
            raise ValueError("games cannot be negative")
        if self.max_plies < 1 or self.recurrent_steps < 1 or self.search_depth < 1:
            raise ValueError("ply, recurrent-step and search-depth budgets must be positive")
        if self.move_time_ms <= 0 or self.stockfish_nodes < 1:
            raise ValueError("time and Stockfish-node budgets must be positive")
        if self.blunder_threshold_cp <= 0:
            raise ValueError("blunder threshold must be positive")

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["move_time_semantics"] = "soft ceiling; every overrun is reported"
        return data


@dataclass(slots=True)
class ModelDecision:
    move: chess.Move
    value: float | None
    confidence: float | None
    elapsed_ms: float


class DecisionProvider(Protocol):
    """Minimal interface shared by connectome and non-connectome controls."""

    label: str

    def reset(self) -> None: ...

    def decide(self, board: chess.Board) -> ModelDecision: ...

    def provenance(self) -> dict[str, Any]: ...


class ConnectomePolicyProvider:
    """Policy-only connectome arm with no chess search mixed into its move.

    The wrapper uses :class:`FlyAgent`'s exact encoder, sparse dynamics and
    readout components, but intentionally bypasses ``FlyAgent.decide`` because
    normal application play blends in the engineered bootstrap search.  This
    isolates topology for the scientific comparison.
    """

    def __init__(
        self,
        graph: ConnectomeGraph,
        *,
        label: str,
        seed: int,
        recurrent_steps: int,
        checkpoint: str | Path | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.label = label
        self.agent = FlyAgent(
            graph,
            seed=seed,
            steps_per_move=recurrent_steps,
            search_depth=1,
            policy_mix=1.0,
            search_mix=0.0,
            device=device,
        )
        self.recurrent_steps = recurrent_steps
        self.checkpoint_info = (
            load_checkpoint(self.agent, checkpoint) if checkpoint is not None else None
        )
        self.reset()

    def reset(self) -> None:
        self.state = self.agent.initial_state()
        self.step = 0

    def decide(self, board: chess.Board) -> ModelDecision:
        started = time.perf_counter()
        encoded = self.agent.encoder.encode(board, device=self.agent.device)
        input_current = self.agent.input_adapter(encoded.tensor)
        with torch.inference_mode():
            trace = self.agent.dynamics.run(
                input_current,
                state=self.state,
                steps=self.recurrent_steps,
                start_step=self.step,
            )
            legal_moves = list(board.legal_moves)
            legal_indices = torch.tensor(
                [UniversalMoveEncoder.index(move) for move in legal_moves],
                dtype=torch.long,
                device=self.agent.device,
            )
            logits, value = self.agent.policy.legal_logits(trace.final_state, legal_indices)
            probabilities = torch.softmax(logits, dim=0)
            choice = int(torch.argmax(logits).item())
        self.state = trace.final_state.detach()
        self.step += self.recurrent_steps
        return ModelDecision(
            move=legal_moves[choice],
            value=float(value.detach().cpu()),
            confidence=float(probabilities[choice].detach().cpu()),
            elapsed_ms=(time.perf_counter() - started) * 1_000,
        )

    def provenance(self) -> dict[str, Any]:
        trainable = sum(
            parameter.numel()
            for module in (self.agent.input_adapter, self.agent.policy)
            for parameter in module.parameters()
            if parameter.requires_grad
        )
        return {
            "label": self.label,
            "topology": self.agent.graph.summary(),
            "biological_topology": not self.agent.graph.is_synthetic,
            "engineered_components": [
                "chess encoder",
                "input adapter",
                "rate dynamics",
                "normalization and signs",
                "policy/value readout",
            ],
            "chess_search_in_move_selection": False,
            "trainable_parameters": trainable,
            "fixed_recurrent_topology": True,
            "checkpoint": self.checkpoint_info,
        }


class FeedForwardPolicyProvider:
    """Conventional no-connectome control with identical trainable interfaces.

    The input adapter and policy/value readout have exactly the same parameter
    shapes as the topology arms.  The sparse recurrent propagation is ablated
    and replaced by one engineered ``tanh`` operation.
    """

    def __init__(
        self,
        reference_graph: ConnectomeGraph,
        *,
        seed: int,
        checkpoint: str | Path | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.label = "conventional_feed_forward"
        self.agent = FlyAgent(
            reference_graph,
            seed=seed,
            steps_per_move=1,
            search_depth=1,
            policy_mix=1.0,
            search_mix=0.0,
            device=device,
        )
        self.checkpoint_info = (
            load_checkpoint(self.agent, checkpoint, expected_state_mode="feed_forward")
            if checkpoint is not None else None
        )

    def reset(self) -> None:
        return None

    def encode_feed_forward_state(self, encoded_position: torch.Tensor) -> torch.Tensor:
        """Route adapter outputs to readout neurons without trainable parameters.

        The production adapter writes to the declared input population while
        the policy reads the declared output population.  A no-recurrence
        ablation therefore needs an explicit bridge or it would be a constant
        model.  Linear resampling is deterministic, differentiable, contains no
        weights, and makes that engineered bridge visible rather than quietly
        borrowing connectome edges.
        """

        return parameter_free_input_output_bridge(self.agent, encoded_position)

    def decide(self, board: chess.Board) -> ModelDecision:
        started = time.perf_counter()
        encoded = self.agent.encoder.encode(board, device=self.agent.device)
        with torch.inference_mode():
            state = self.encode_feed_forward_state(encoded.tensor)
            legal_moves = list(board.legal_moves)
            legal_indices = torch.tensor(
                [UniversalMoveEncoder.index(move) for move in legal_moves],
                dtype=torch.long,
                device=self.agent.device,
            )
            logits, value = self.agent.policy.legal_logits(state, legal_indices)
            probabilities = torch.softmax(logits, dim=0)
            choice = int(torch.argmax(logits).item())
        return ModelDecision(
            move=legal_moves[choice],
            value=float(value.detach().cpu()),
            confidence=float(probabilities[choice].detach().cpu()),
            elapsed_ms=(time.perf_counter() - started) * 1_000,
        )

    def provenance(self) -> dict[str, Any]:
        trainable = sum(
            parameter.numel()
            for module in (self.agent.input_adapter, self.agent.policy)
            for parameter in module.parameters()
            if parameter.requires_grad
        )
        return {
            "label": self.label,
            "biological_topology": False,
            "engineered_components": [
                "chess encoder",
                "input adapter",
                "parameter-free linear bridge from input to output population",
                "tanh feed-forward state",
                "policy/value readout",
            ],
            "chess_search_in_move_selection": False,
            "trainable_parameters": trainable,
            "fixed_recurrent_topology": False,
            "checkpoint": self.checkpoint_info,
        }


class SearchOnlyProvider:
    """Transparent conventional chess-search control with no neural topology."""

    label = "search_only"

    def __init__(self, *, depth: int) -> None:
        self.depth = int(depth)
        self.search = BootstrapSearch(depth=self.depth)

    def reset(self) -> None:
        return None

    def decide(self, board: chess.Board) -> ModelDecision:
        started = time.perf_counter()
        result = self.search.analyse(board)
        move = result.best_move
        if move is None:
            raise ValueError("search baseline has no legal move")
        score = float(result.scores[move])
        return ModelDecision(
            move=move,
            value=max(-1.0, min(1.0, score / 900.0)),
            confidence=None,
            elapsed_ms=(time.perf_counter() - started) * 1_000,
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "biological_topology": False,
            "engineered_components": ["deterministic alpha-beta", "static evaluation"],
            "chess_search_in_move_selection": True,
            "search_depth": self.depth,
            "trainable_parameters": 0,
        }


def generic_recurrent_control(graph: ConnectomeGraph, *, seed: int) -> ConnectomeGraph:
    """Return a random recurrent graph with matched node/edge/weight counts.

    This control does not preserve degrees (the rewired arm does).  It preserves
    the number of neurons, number of directed edges, interface masks and the
    complete weight/sign distribution.  Retained annotations are alignment aids
    only and are explicitly marked non-biological in metadata.
    """

    rng = np.random.default_rng(seed)
    count = graph.edge_count
    sources = rng.integers(0, graph.node_count, size=count, dtype=np.int64)
    targets = rng.integers(0, graph.node_count, size=count, dtype=np.int64)
    loops = sources == targets
    targets[loops] = (targets[loops] + 1) % graph.node_count
    permutation = rng.permutation(count)
    metadata = copy.deepcopy(graph.metadata)
    metadata.update(
        {
            "dataset": "engineered-generic-recurrent-control",
            "synthetic": True,
            "baseline_of": graph.dataset_id,
            "random_seed": seed,
            "warning": "ENGINEERED CONTROL; random topology is not biological MaleCNS",
            "matched_quantities": [
                "node_count",
                "edge_count",
                "weight_distribution",
                "input_mask",
                "output_mask",
            ],
        }
    )
    return ConnectomeGraph(
        node_ids=graph.node_ids.copy(),
        edge_index=np.vstack([sources, targets]),
        edge_weight=graph.edge_weight[permutation].copy(),
        coordinates=graph.coordinates.copy(),
        region_ids=graph.region_ids.copy(),
        region_names=graph.region_names.copy(),
        metadata=metadata,
        neuron_types=graph.neuron_types.copy() if graph.neuron_types is not None else None,
        superclasses=graph.superclasses.copy() if graph.superclasses is not None else None,
        input_mask=graph.input_mask.copy() if graph.input_mask is not None else None,
        output_mask=graph.output_mask.copy() if graph.output_mask is not None else None,
        edge_sign=(graph.edge_sign[permutation].copy() if graph.edge_sign is not None else None),
        edge_signed_weight=(
            graph.edge_signed_weight[permutation].copy()
            if graph.edge_signed_weight is not None
            else None
        ),
    )


def deterministic_position_suite(limit: int = 16) -> list[str]:
    """Create a version-controlled, deterministic set of legal opening positions."""

    lines = (
        "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6",
        "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7",
        "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5 c4d5 f6d5",
        "g1f3 d7d5 g2g3 c7c5 f1g2 b8c6 e1g1 e7e5",
        "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",
        "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",
        "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7",
        "c2c4 c7c5 g1f3 g8f6 d2d4 c5d4 f3d4 b8c6",
    )
    positions: list[str] = []
    for line in lines:
        board = chess.Board()
        for ply, uci in enumerate(line.split(), start=1):
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise AssertionError(f"invalid built-in calibration line at {uci}")
            board.push(move)
            if ply % 2 == 0:
                positions.append(board.fen())
    return positions[:limit]


@dataclass(slots=True)
class ReferenceResult:
    best_move: str
    best_cp: float
    chosen_cp: float
    centipawn_loss: float


class StockfishJudge:
    """Single-process, cached Stockfish evaluator for offline measurements."""

    def __init__(self, path: str | Path, *, nodes: int) -> None:
        self.path = Path(path).expanduser().resolve()
        self.nodes = int(nodes)
        self.engine: chess.engine.SimpleEngine | None = None
        self.identity: dict[str, str] = {}
        self._best_cache: dict[str, tuple[chess.Move, float]] = {}
        self._move_cache: dict[tuple[str, str], float] = {}

    @staticmethod
    def discover(configured: str | Path | None = None) -> Path | None:
        candidate = str(configured) if configured else os.environ.get("STOCKFISH_PATH")
        found = candidate or shutil.which("stockfish")
        if not found:
            return None
        path = Path(found).expanduser().resolve()
        return path if path.exists() else None

    def __enter__(self) -> StockfishJudge:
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

    @staticmethod
    def _score(info: dict[str, Any], colour: chess.Color) -> float:
        score = info["score"].pov(colour).score(mate_score=100_000)
        if score is None:
            raise ValueError("Stockfish returned no numeric score")
        return float(score)

    def evaluate(self, board: chess.Board, move: chess.Move) -> ReferenceResult:
        if self.engine is None:
            raise RuntimeError("StockfishJudge must be used as a context manager")
        fen = board.fen()
        root = board.turn
        if fen not in self._best_cache:
            info = self.engine.analyse(board, chess.engine.Limit(nodes=self.nodes))
            pv = info.get("pv", [])
            if not pv:
                raise ValueError("Stockfish returned no principal variation")
            self._best_cache[fen] = (pv[0], self._score(info, root))
        best_move, best_cp = self._best_cache[fen]
        key = (fen, move.uci())
        if key not in self._move_cache:
            if move == best_move:
                self._move_cache[key] = best_cp
            else:
                info = self.engine.analyse(
                    board,
                    chess.engine.Limit(nodes=self.nodes),
                    root_moves=[move],
                )
                self._move_cache[key] = self._score(info, root)
        chosen_cp = self._move_cache[key]
        return ReferenceResult(
            best_move=best_move.uci(),
            best_cp=best_cp,
            chosen_cp=chosen_cp,
            centipawn_loss=max(0.0, best_cp - chosen_cp),
        )


@dataclass(slots=True)
class PositionAccumulator:
    attempted: int = 0
    legal: int = 0
    failures: list[str] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    cp_losses: list[float] = field(default_factory=list)
    top_move_matches: int = 0
    value_errors: list[float] = field(default_factory=list)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def evaluate_positions(
    provider: DecisionProvider,
    fens: Iterable[str],
    *,
    budget: ExperimentBudget,
    judge: StockfishJudge | None,
) -> dict[str, Any]:
    """Measure legality, move quality, value error and latency on fixed FENs."""

    metrics = PositionAccumulator()
    for fen in fens:
        board = chess.Board(fen)
        provider.reset()
        metrics.attempted += 1
        try:
            decision = provider.decide(board.copy(stack=False))
        except Exception as exc:  # An evaluation must record failures, not erase them.
            metrics.failures.append(f"{type(exc).__name__}: {exc}")
            continue
        metrics.latencies_ms.append(decision.elapsed_ms)
        if decision.move not in board.legal_moves:
            metrics.failures.append(f"illegal move: {decision.move.uci()} at {fen}")
            continue
        metrics.legal += 1
        if judge is not None:
            reference = judge.evaluate(board, decision.move)
            metrics.cp_losses.append(reference.centipawn_loss)
            metrics.top_move_matches += int(decision.move.uci() == reference.best_move)
            if decision.value is not None:
                target_value = math.tanh(reference.best_cp / 600.0)
                metrics.value_errors.append(abs(decision.value - target_value))
    labeled = len(metrics.cp_losses)
    return {
        "positions_attempted": metrics.attempted,
        "legal_moves": metrics.legal,
        "legal_move_rate": metrics.legal / metrics.attempted if metrics.attempted else None,
        "failures": metrics.failures,
        "stockfish_labeled_positions": labeled,
        "policy_top1_accuracy": (metrics.top_move_matches / labeled if labeled else None),
        "average_centipawn_loss": (
            statistics.fmean(metrics.cp_losses) if metrics.cp_losses else None
        ),
        "median_centipawn_loss": (
            statistics.median(metrics.cp_losses) if metrics.cp_losses else None
        ),
        "blunder_threshold_cp": budget.blunder_threshold_cp,
        "blunder_rate": (
            sum(loss >= budget.blunder_threshold_cp for loss in metrics.cp_losses) / labeled
            if labeled
            else None
        ),
        "value_mae": statistics.fmean(metrics.value_errors) if metrics.value_errors else None,
        "mean_move_time_ms": (
            statistics.fmean(metrics.latencies_ms) if metrics.latencies_ms else None
        ),
        "p95_move_time_ms": _percentile(metrics.latencies_ms, 95),
        "move_time_budget_ms": budget.move_time_ms,
        "move_time_overrun_rate": (
            sum(value > budget.move_time_ms for value in metrics.latencies_ms)
            / len(metrics.latencies_ms)
            if metrics.latencies_ms
            else None
        ),
    }


def _paired_openings(games: int) -> list[str]:
    if games <= 0:
        return []
    source = [chess.STARTING_FEN, *deterministic_position_suite(max(1, (games + 1) // 2))]
    return [source[(index // 2) % len(source)] for index in range(games)]


def _score_based_rating_difference(score: float, games: int) -> float | None:
    if games <= 0:
        return None
    # Jeffreys-style half-point smoothing keeps finite values at 0% and 100%.
    proportion = (score + 0.5) / (games + 1.0)
    return 400.0 * math.log10(proportion / (1.0 - proportion))


def evaluate_games(
    subject_factory: Callable[[], DecisionProvider],
    *,
    budget: ExperimentBudget,
) -> dict[str, Any]:
    """Play a paired-colour suite against the same deterministic search control."""

    wins = losses = draws = legal = attempted = overruns = 0
    latencies: list[float] = []
    terminations: Counter[str] = Counter()
    game_records: list[dict[str, Any]] = []
    for game_index, fen in enumerate(_paired_openings(budget.games)):
        board = chess.Board(fen)
        subject = subject_factory()
        opponent = SearchOnlyProvider(depth=budget.search_depth)
        subject.reset()
        opponent.reset()
        subject_colour = chess.WHITE if game_index % 2 == 0 else chess.BLACK
        forfeited = False
        moves: list[str] = []
        for _ in range(budget.max_plies):
            if board.is_game_over(claim_draw=True):
                break
            active = subject if board.turn == subject_colour else opponent
            try:
                decision = active.decide(board.copy(stack=False))
            except Exception as exc:
                if active is subject:
                    losses += 1
                    forfeited = True
                    terminations["subject_exception"] += 1
                    game_records.append(
                        {
                            "result": "forfeit",
                            "subject_colour": "white" if subject_colour else "black",
                            "termination": "subject_exception",
                            "error": f"{type(exc).__name__}: {exc}",
                            "moves": moves,
                        }
                    )
                    break
                raise
            if active is subject:
                attempted += 1
                latencies.append(decision.elapsed_ms)
                overruns += int(decision.elapsed_ms > budget.move_time_ms)
                if decision.move not in board.legal_moves:
                    losses += 1
                    forfeited = True
                    terminations["illegal_move_forfeit"] += 1
                    game_records.append(
                        {
                            "result": "forfeit",
                            "subject_colour": "white" if subject_colour else "black",
                            "termination": "illegal_move_forfeit",
                            "moves": moves,
                        }
                    )
                    break
                legal += 1
            elif decision.move not in board.legal_moves:
                raise AssertionError("internal search opponent produced an illegal move")
            board.push(decision.move)
            moves.append(decision.move.uci())
        if forfeited:
            continue
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            draws += 1
            result = "1/2-1/2"
            termination = "ply_limit"
        else:
            result = outcome.result()
            termination = outcome.termination.name.lower()
            if outcome.winner is None:
                draws += 1
            elif outcome.winner == subject_colour:
                wins += 1
            else:
                losses += 1
        terminations[termination] += 1
        game_records.append(
            {
                "result": result,
                "subject_colour": "white" if subject_colour else "black",
                "termination": termination,
                "plies": len(moves),
                "moves": moves,
            }
        )
    score = wins + 0.5 * draws
    return {
        "games": budget.games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score_rate": score / budget.games if budget.games else None,
        "score_based_rating_difference_smoothed": _score_based_rating_difference(
            score, budget.games
        ),
        "rating_note": (
            "This is a score-derived difference versus the uncalibrated search control, "
            "not an Elo rating."
        ),
        "legal_move_rate": legal / attempted if attempted else None,
        "mean_move_time_ms": statistics.fmean(latencies) if latencies else None,
        "p95_move_time_ms": _percentile(latencies, 95),
        "move_time_budget_ms": budget.move_time_ms,
        "move_time_overruns": overruns,
        "terminations": dict(terminations),
        "games_detail": game_records,
    }


def _variant_factories(
    graph: ConnectomeGraph,
    *,
    budget: ExperimentBudget,
    checkpoints: dict[str, str | Path],
    device: str | torch.device,
    swaps_per_edge: float,
) -> dict[str, Callable[[], DecisionProvider]]:
    rewired = degree_preserving_rewire(graph, swaps_per_edge=swaps_per_edge, seed=budget.seed + 101)
    generic = generic_recurrent_control(graph, seed=budget.seed + 202)

    def topology_factory(topology: ConnectomeGraph, label: str) -> Callable[[], DecisionProvider]:
        return lambda: ConnectomePolicyProvider(
            topology,
            label=label,
            seed=budget.seed,
            recurrent_steps=budget.recurrent_steps,
            checkpoint=checkpoints.get(label),
            device=device,
        )

    return {
        "male_cns": topology_factory(graph, "male_cns"),
        "degree_preserving_rewire": topology_factory(rewired, "degree_preserving_rewire"),
        "generic_recurrent": topology_factory(generic, "generic_recurrent"),
        "conventional_feed_forward": lambda: FeedForwardPolicyProvider(
            graph,
            seed=budget.seed,
            checkpoint=checkpoints.get("conventional_feed_forward"),
            device=device,
        ),
        "search_only": lambda: SearchOnlyProvider(depth=budget.search_depth),
    }


def run_scientific_comparison(
    graph: ConnectomeGraph,
    *,
    budget: ExperimentBudget | None = None,
    checkpoints: dict[str, str | Path] | None = None,
    stockfish_path: str | Path | None = None,
    use_stockfish: bool = True,
    device: str | torch.device = "cpu",
    swaps_per_edge: float = 1.0,
) -> dict[str, Any]:
    """Run all controlled arms and return only values actually measured now."""

    selected_budget = budget or ExperimentBudget()
    selected_checkpoints = checkpoints or {}
    fens = deterministic_position_suite(selected_budget.positions)
    factories = _variant_factories(
        graph,
        budget=selected_budget,
        checkpoints=selected_checkpoints,
        device=device,
        swaps_per_edge=swaps_per_edge,
    )
    discovered = StockfishJudge.discover(stockfish_path) if use_stockfish else None
    judge_context = (
        StockfishJudge(discovered, nodes=selected_budget.stockfish_nodes)
        if discovered is not None
        else None
    )
    results: dict[str, Any] = {}

    def execute(judge: StockfishJudge | None) -> None:
        for name, factory in factories.items():
            position_provider = factory()
            results[name] = {
                "provenance": position_provider.provenance(),
                "held_out_positions": evaluate_positions(
                    position_provider,
                    fens,
                    budget=selected_budget,
                    judge=judge,
                ),
                "games_vs_search_control": evaluate_games(factory, budget=selected_budget),
            }

    if judge_context is None:
        execute(None)
        stockfish = {
            "available": False,
            "path": None,
            "note": "ACPL, blunder, top-1 and value-label metrics are null, not estimated.",
        }
    else:
        with judge_context as active_judge:
            execute(active_judge)
            stockfish = {
                "available": True,
                "path": str(discovered),
                "identity": active_judge.identity,
                "nodes_per_analysis": selected_budget.stockfish_nodes,
                "role": "offline judge only; never a connectome move source",
            }
    return {
        "schema_version": 1,
        "protocol": "bugbrain-controlled-topology-comparison",
        "seed": selected_budget.seed,
        "budget": selected_budget.as_dict(),
        "source_graph": graph.summary(),
        "position_suite": {
            "kind": "version-controlled deterministic openings",
            "requested": selected_budget.positions,
            "evaluated": len(fens),
            "fens": fens,
        },
        "stockfish_reference": stockfish,
        "controls": {
            "matched_across_topology_arms": [
                "position and opening set",
                "seed and interface initialization",
                "input encoding",
                "input/output parameter shapes",
                "recurrent steps",
                "number of games and maximum plies",
                "opponent and search depth",
            ],
            "important_limit": (
                "A valid biological-topology claim requires separately trained arms with the "
                "same examples and optimizer updates; untrained or shared-checkpoint results "
                "are ablations, not evidence of learning advantage."
            ),
        },
        "results": results,
    }
