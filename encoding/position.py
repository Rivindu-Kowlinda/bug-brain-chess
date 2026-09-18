from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

import chess

PIECE_PLANES = tuple(
    f"{colour}_{piece}"
    for colour in ("white", "black")
    for piece in ("pawn", "knight", "bishop", "rook", "queen", "king")
)
STATE_PLANES = (
    "side_to_move_white",
    "castle_white_kingside",
    "castle_white_queenside",
    "castle_black_kingside",
    "castle_black_queenside",
    "en_passant_target",
    "legal_source_count",
    "legal_target_count",
    "legal_capture_target_count",
    "legal_promotion_target_count",
    "side_to_move_in_check",
)
FEATURE_NAMES = PIECE_PLANES + STATE_PLANES


@dataclass(slots=True)
class EncodedPosition:
    """An encoder result with enough structure to inspect every input feature."""

    tensor: Tensor
    planes: np.ndarray
    feature_names: tuple[str, ...]
    legal_moves: tuple[str, ...]
    globals: dict[str, float | int | str | None]

    def plane(self, name: str) -> np.ndarray:
        try:
            index = self.feature_names.index(name)
        except ValueError as exc:
            raise KeyError(name) from exc
        return self.planes[index]

    def as_dict(self) -> dict[str, object]:
        return {
            "shape": list(self.planes.shape),
            "feature_names": list(self.feature_names),
            "legal_moves": list(self.legal_moves),
            "globals": self.globals,
            "planes": self.planes.tolist(),
        }


class ChessPositionEncoder:
    """Encode a legal chess position into named 8x8 feature planes.

    Square offset is python-chess order (a1=0, b1=1, ..., h8=63). Legal
    availability planes contain normalized move counts, not fabricated attacks.
    """

    feature_names = FEATURE_NAMES
    plane_count = len(FEATURE_NAMES)
    feature_size = plane_count * 64

    def encode(self, board: chess.Board, *, device: str | torch.device = "cpu") -> EncodedPosition:
        planes = np.zeros((self.plane_count, 64), dtype=np.float32)
        for colour_offset, colour in enumerate((chess.WHITE, chess.BLACK)):
            for piece_type in range(chess.PAWN, chess.KING + 1):
                plane_index = colour_offset * 6 + piece_type - 1
                squares = list(board.pieces(piece_type, colour))
                planes[plane_index, squares] = 1.0

        planes[12, :] = float(board.turn == chess.WHITE)
        planes[13, :] = float(board.has_kingside_castling_rights(chess.WHITE))
        planes[14, :] = float(board.has_queenside_castling_rights(chess.WHITE))
        planes[15, :] = float(board.has_kingside_castling_rights(chess.BLACK))
        planes[16, :] = float(board.has_queenside_castling_rights(chess.BLACK))
        if board.ep_square is not None:
            planes[17, board.ep_square] = 1.0

        legal_moves = tuple(board.legal_moves)
        for move in legal_moves:
            planes[18, move.from_square] += 1.0
            planes[19, move.to_square] += 1.0
            if board.is_capture(move):
                planes[20, move.to_square] += 1.0
            if move.promotion is not None:
                planes[21, move.to_square] += 1.0
        # Counts preserve multiplicity (notably promotions) while bounded scaling
        # keeps the adapter's initial currents numerically stable.
        planes[18:22] /= 8.0
        planes[22, :] = float(board.is_check())

        tensor = torch.from_numpy(planes.reshape(-1).copy()).to(device=device)
        return EncodedPosition(
            tensor=tensor,
            planes=planes,
            feature_names=self.feature_names,
            legal_moves=tuple(move.uci() for move in legal_moves),
            globals={
                "fen": board.fen(),
                "turn": "white" if board.turn else "black",
                "castling_xfen": board.castling_xfen(),
                "ep_square": chess.square_name(board.ep_square)
                if board.ep_square is not None
                else None,
                "halfmove_clock": int(board.halfmove_clock),
                "fullmove_number": int(board.fullmove_number),
                "legal_move_count": len(legal_moves),
            },
        )
