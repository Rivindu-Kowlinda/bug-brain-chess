from __future__ import annotations

import torch
from torch import Tensor

import chess

PROMOTION_TO_SLOT = {
    None: 0,
    chess.QUEEN: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
    chess.KNIGHT: 4,
}
SLOT_TO_PROMOTION = {slot: promotion for promotion, slot in PROMOTION_TO_SLOT.items()}
MOVE_SPACE_SIZE = 64 * 64 * len(PROMOTION_TO_SLOT)


class UniversalMoveEncoder:
    """A total from-square x to-square x promotion move representation."""

    size = MOVE_SPACE_SIZE

    @staticmethod
    def index(move: chess.Move) -> int:
        if move.promotion not in PROMOTION_TO_SLOT:
            raise ValueError(f"unsupported promotion piece: {move.promotion}")
        return ((move.from_square * 64 + move.to_square) * 5) + PROMOTION_TO_SLOT[move.promotion]

    @staticmethod
    def decode(index: int) -> chess.Move:
        if not 0 <= index < MOVE_SPACE_SIZE:
            raise ValueError(f"move index must be in [0, {MOVE_SPACE_SIZE})")
        square_pair, promotion_slot = divmod(int(index), 5)
        from_square, to_square = divmod(square_pair, 64)
        return chess.Move(from_square, to_square, promotion=SLOT_TO_PROMOTION[promotion_slot])

    @classmethod
    def legal_indices(cls, board: chess.Board, *, device: torch.device | None = None) -> Tensor:
        return torch.tensor(
            [cls.index(move) for move in board.legal_moves], dtype=torch.long, device=device
        )

    @classmethod
    def strict_mask(cls, logits: Tensor, board: chess.Board) -> Tensor:
        """Return full logits with every illegal action set to negative infinity."""

        if logits.shape[-1] != MOVE_SPACE_SIZE:
            raise ValueError(f"last logits dimension must be {MOVE_SPACE_SIZE}")
        masked = torch.full_like(logits, -torch.inf)
        indices = cls.legal_indices(board, device=logits.device)
        if logits.ndim == 1:
            masked[indices] = logits[indices]
        else:
            masked[..., indices] = logits[..., indices]
        return masked

    @classmethod
    def legal_softmax(cls, logits: Tensor, board: chess.Board) -> Tensor:
        masked = cls.strict_mask(logits, board)
        if not any(board.legal_moves):
            return torch.zeros_like(masked)
        return torch.softmax(masked, dim=-1)

    @classmethod
    def require_legal(cls, board: chess.Board, move: chess.Move | str) -> chess.Move:
        parsed = chess.Move.from_uci(move) if isinstance(move, str) else move
        if parsed not in board.legal_moves:
            raise ValueError(f"illegal move for current position: {parsed.uci()}")
        # Round-trip the universal encoding as a contract check.
        if cls.decode(cls.index(parsed)) != parsed:
            raise AssertionError("universal move encoding failed to round-trip")
        return parsed
