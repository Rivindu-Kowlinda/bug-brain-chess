from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import chess
from policy import FlyAgent

MoveChooser = Callable[[chess.Board], chess.Move]


@dataclass(slots=True)
class PlayedGame:
    result: str
    moves: list[str]
    final_fen: str
    termination: str


@dataclass(slots=True)
class ArenaResult:
    games: int
    subject_wins: int
    subject_losses: int
    draws: int
    score: float
    games_detail: list[PlayedGame] = field(default_factory=list)

    @property
    def score_rate(self) -> float:
        return self.score / self.games if self.games else 0.0

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["score_rate"] = self.score_rate
        return data


class FlyPlayer:
    """Stateful arena wrapper; each game receives a fresh connectome state."""

    def __init__(self, agent: FlyAgent) -> None:
        self.agent = agent
        self.state = agent.initial_state()
        self.step = 0

    def reset(self) -> None:
        self.state = self.agent.initial_state()
        self.step = 0

    def __call__(self, board: chess.Board) -> chess.Move:
        decision = self.agent.decide(board, state=self.state, step=self.step)
        self.state = decision.next_state
        self.step = decision.next_step
        return decision.move


def play_game(
    white: MoveChooser,
    black: MoveChooser,
    *,
    initial_fen: str | None = None,
    max_plies: int = 300,
) -> PlayedGame:
    board = chess.Board(initial_fen) if initial_fen else chess.Board()
    moves: list[str] = []
    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        chooser = white if board.turn == chess.WHITE else black
        move = chooser(board.copy(stack=True))
        if move not in board.legal_moves:
            raise ValueError(f"evaluation player proposed illegal move {move.uci()}")
        board.push(move)
        moves.append(move.uci())
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return PlayedGame("1/2-1/2", moves, board.fen(), "ply_limit")
    return PlayedGame(outcome.result(), moves, board.fen(), outcome.termination.name.lower())


def evaluate_match(
    subject_factory: Callable[[], MoveChooser],
    opponent_factory: Callable[[], MoveChooser],
    *,
    games: int = 20,
    initial_fens: list[str] | None = None,
) -> ArenaResult:
    """Evaluate with alternating colors and identical supplied opening set."""

    if games < 1:
        raise ValueError("games must be positive")
    details: list[PlayedGame] = []
    wins = losses = draws = 0
    for index in range(games):
        subject = subject_factory()
        opponent = opponent_factory()
        fen = initial_fens[index % len(initial_fens)] if initial_fens else None
        subject_is_white = index % 2 == 0
        result = (
            play_game(subject, opponent, initial_fen=fen)
            if subject_is_white
            else play_game(opponent, subject, initial_fen=fen)
        )
        details.append(result)
        if result.result == "1/2-1/2":
            draws += 1
        elif (result.result == "1-0") == subject_is_white:
            wins += 1
        else:
            losses += 1
    return ArenaResult(
        games=games,
        subject_wins=wins,
        subject_losses=losses,
        draws=draws,
        score=wins + 0.5 * draws,
        games_detail=details,
    )
