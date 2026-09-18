from __future__ import annotations

from dataclasses import dataclass
from math import inf

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 335,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}
MATE_SCORE = 100_000


@dataclass(slots=True)
class SearchResult:
    scores: dict[chess.Move, float]
    nodes: int
    depth: int

    @property
    def best_move(self) -> chess.Move | None:
        if not self.scores:
            return None
        return max(self.scores, key=lambda move: (self.scores[move], move.uci()))


def _centre_bonus(square: chess.Square) -> float:
    file_distance = abs(chess.square_file(square) - 3.5)
    rank_distance = abs(chess.square_rank(square) - 3.5)
    return 3.5 - 0.5 * (file_distance + rank_distance)


def _piece_square(piece: chess.Piece, square: chess.Square, endgame: bool) -> float:
    rank = (
        chess.square_rank(square) if piece.color == chess.WHITE else 7 - chess.square_rank(square)
    )
    centre = _centre_bonus(square)
    if piece.piece_type == chess.PAWN:
        return rank * 7 + centre * 2
    if piece.piece_type == chess.KNIGHT:
        return centre * 11 - (4 if rank == 0 else 0)
    if piece.piece_type == chess.BISHOP:
        return centre * 7 + rank * 1.5
    if piece.piece_type == chess.ROOK:
        return rank * 2 + (15 if rank == 6 else 0)
    if piece.piece_type == chess.QUEEN:
        return centre * 2
    if piece.piece_type == chess.KING:
        if endgame:
            return centre * 8
        file = chess.square_file(square)
        return (18 if rank == 0 and file in (1, 2, 6, 7) else 0) - centre * 5
    return 0.0


def evaluate_white(board: chess.Board) -> float:
    """Transparent engineered static evaluation in centipawns (White-positive)."""

    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return float(MATE_SCORE if outcome.winner == chess.WHITE else -MATE_SCORE)
    non_pawn_material = sum(
        len(board.pieces(piece_type, colour)) * PIECE_VALUES[piece_type]
        for colour in chess.COLORS
        for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    endgame = non_pawn_material < 2600
    score = 0.0
    for square, piece in board.piece_map().items():
        sign = 1.0 if piece.color == chess.WHITE else -1.0
        score += sign * (PIECE_VALUES[piece.piece_type] + _piece_square(piece, square, endgame))
    if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
        score += 28
    if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
        score -= 28
    # Mobility is computed for each side without changing the position's clocks.
    current_turn = board.turn
    board.turn = chess.WHITE
    white_mobility = board.legal_moves.count()
    board.turn = chess.BLACK
    black_mobility = board.legal_moves.count()
    board.turn = current_turn
    score += 2.2 * (white_mobility - black_mobility)
    return score


class BootstrapSearch:
    """Deterministic alpha-beta chess bootstrap; never calls Stockfish."""

    def __init__(self, depth: int = 2, quiescence_depth: int = 2) -> None:
        self.depth = max(1, int(depth))
        self.quiescence_depth = max(0, int(quiescence_depth))
        self.nodes = 0

    @staticmethod
    def _ordered_moves(board: chess.Board, captures_only: bool = False) -> list[chess.Move]:
        scored: list[tuple[float, str, chess.Move]] = []
        for move in board.legal_moves:
            is_capture = board.is_capture(move)
            if captures_only and not is_capture:
                continue
            score = 0.0
            if move.promotion:
                score += PIECE_VALUES[move.promotion] + 800
            if is_capture:
                victim = board.piece_at(move.to_square)
                if victim is None and board.is_en_passant(move):
                    victim_value = PIECE_VALUES[chess.PAWN]
                else:
                    victim_value = PIECE_VALUES[victim.piece_type] if victim else 0
                attacker = board.piece_at(move.from_square)
                attacker_value = PIECE_VALUES[attacker.piece_type] if attacker else 0
                score += 10 * victim_value - attacker_value
            if board.gives_check(move):
                score += 220
            if board.is_castling(move):
                score += 140
            scored.append((score, move.uci(), move))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored]

    def _relative_eval(self, board: chess.Board, root: chess.Color, ply: int = 0) -> float:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                return 0.0
            return float((MATE_SCORE - ply) if outcome.winner == root else (-MATE_SCORE + ply))
        raw = evaluate_white(board)
        return raw if root == chess.WHITE else -raw

    def _quiescence(
        self,
        board: chess.Board,
        root: chess.Color,
        alpha: float,
        beta: float,
        depth: int,
        ply: int,
    ) -> float:
        self.nodes += 1
        stand_pat = self._relative_eval(board, root, ply)
        maximizing = board.turn == root
        if depth <= 0:
            return stand_pat
        if maximizing:
            value = stand_pat
            if value >= beta:
                return value
            alpha = max(alpha, value)
            for move in self._ordered_moves(board, captures_only=True):
                board.push(move)
                value = max(value, self._quiescence(board, root, alpha, beta, depth - 1, ply + 1))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        value = stand_pat
        if value <= alpha:
            return value
        beta = min(beta, value)
        for move in self._ordered_moves(board, captures_only=True):
            board.push(move)
            value = min(value, self._quiescence(board, root, alpha, beta, depth - 1, ply + 1))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def _alphabeta(
        self,
        board: chess.Board,
        root: chess.Color,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        self.nodes += 1
        if board.is_game_over(claim_draw=True):
            return self._relative_eval(board, root, ply)
        if depth <= 0:
            return self._quiescence(board, root, alpha, beta, self.quiescence_depth, ply)
        maximizing = board.turn == root
        if maximizing:
            value = -inf
            for move in self._ordered_moves(board):
                board.push(move)
                value = max(value, self._alphabeta(board, root, depth - 1, alpha, beta, ply + 1))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        value = inf
        for move in self._ordered_moves(board):
            board.push(move)
            value = min(value, self._alphabeta(board, root, depth - 1, alpha, beta, ply + 1))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def analyse(self, board: chess.Board) -> SearchResult:
        self.nodes = 0
        root = board.turn
        scores: dict[chess.Move, float] = {}
        for move in self._ordered_moves(board):
            board.push(move)
            scores[move] = self._alphabeta(board, root, self.depth - 1, -inf, inf, 1)
            board.pop()
        return SearchResult(scores=scores, nodes=self.nodes, depth=self.depth)
