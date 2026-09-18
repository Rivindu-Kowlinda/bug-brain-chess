from __future__ import annotations

import torch

import chess
from encoding import MOVE_SPACE_SIZE, ChessPositionEncoder, UniversalMoveEncoder


def test_position_encoder_exposes_rules_state_and_legal_availability():
    board = chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1")
    encoded = ChessPositionEncoder().encode(board)
    assert encoded.tensor.shape == (ChessPositionEncoder.feature_size,)
    assert encoded.plane("castle_white_kingside").sum() == 64
    assert encoded.plane("castle_black_queenside").sum() == 64
    assert encoded.plane("en_passant_target")[chess.D6] == 1
    assert "e5d6" in encoded.legal_moves
    assert encoded.plane("legal_source_count").sum() * 8 == len(encoded.legal_moves)


def test_universal_move_round_trip_including_underpromotion():
    for uci in ("e2e4", "e1g1", "e5d6", "a7a8q", "h2h1n"):
        move = chess.Move.from_uci(uci)
        index = UniversalMoveEncoder.index(move)
        assert 0 <= index < MOVE_SPACE_SIZE
        assert UniversalMoveEncoder.decode(index) == move


def test_strict_mask_never_assigns_mass_to_illegal_moves():
    board = chess.Board()
    logits = torch.zeros(MOVE_SPACE_SIZE)
    masked = UniversalMoveEncoder.strict_mask(logits, board)
    legal = set(UniversalMoveEncoder.legal_indices(board).tolist())
    assert torch.isfinite(masked[list(legal)]).all()
    assert torch.isneginf(masked[UniversalMoveEncoder.index(chess.Move.from_uci("e2e5"))])
    probabilities = UniversalMoveEncoder.legal_softmax(logits, board)
    assert torch.isclose(probabilities.sum(), torch.tensor(1.0))
    assert probabilities[UniversalMoveEncoder.index(chess.Move.from_uci("e2e5"))] == 0
