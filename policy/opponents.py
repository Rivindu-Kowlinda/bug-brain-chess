from __future__ import annotations

import os
import shutil
from pathlib import Path

import chess.engine

import chess

from .search import BootstrapSearch

# Stockfish 19 advertises UCI_Elo in the inclusive range 1320..3190.  Keeping
# this table explicit makes difficulty reproducible across the API, persisted
# games, tests, and experiment reports.  These are requested engine targets,
# not measurements of the fallback searcher's playing strength.
STOCKFISH_ELO_BY_DIFFICULTY: tuple[int, ...] = (
    1320,
    1420,
    1520,
    1620,
    1710,
    1810,
    1910,
    2010,
    2110,
    2210,
    2300,
    2400,
    2500,
    2600,
    2700,
    2800,
    2890,
    2990,
    3090,
    3190,
)


def clamp_difficulty(difficulty: int) -> int:
    """Return the public 1..20 difficulty value used by every backend."""

    return max(1, min(20, int(difficulty)))


def nominal_engine_elo(difficulty: int) -> int:
    """Map public difficulty to Stockfish 19's nominal UCI Elo target."""

    return STOCKFISH_ELO_BY_DIFFICULTY[clamp_difficulty(difficulty) - 1]


class ComputerOpponent:
    """Adjustable Stockfish opponent with an explicit local-search fallback."""

    def __init__(self, difficulty: int = 8, binary: str | None = None) -> None:
        self.difficulty = clamp_difficulty(difficulty)
        configured = binary or os.environ.get("STOCKFISH_PATH")
        found = configured or shutil.which("stockfish")
        self.binary = Path(found).expanduser() if found else None
        self._fallback = BootstrapSearch(depth=1 if self.difficulty < 7 else 2)

    @property
    def nominal_elo(self) -> int:
        """Requested Stockfish strength for this difficulty, not measured Elo."""

        return nominal_engine_elo(self.difficulty)

    @property
    def backend(self) -> str:
        return "stockfish" if self.binary and self.binary.exists() else "bootstrap-fallback"

    @property
    def label(self) -> str:
        """Human-readable backend label that does not mislabel the fallback."""

        if self.backend == "stockfish":
            return f"Stockfish (nominal UCI Elo {self.nominal_elo}, difficulty {self.difficulty})"
        return f"Bootstrap fallback (uncalibrated, difficulty {self.difficulty})"

    def _configuration(self, engine: chess.engine.SimpleEngine) -> dict[str, object]:
        """Build the strongest supported, explicit strength configuration."""

        options = engine.options
        if "UCI_LimitStrength" in options and "UCI_Elo" in options:
            elo = self.nominal_elo
            elo_option = options["UCI_Elo"]
            if elo_option.min is not None:
                elo = max(elo, int(elo_option.min))
            if elo_option.max is not None:
                elo = min(elo, int(elo_option.max))
            return {"UCI_LimitStrength": True, "UCI_Elo": elo}
        if "Skill Level" in options:
            skill = self.difficulty
            skill_option = options["Skill Level"]
            if skill_option.min is not None:
                skill = max(skill, int(skill_option.min))
            if skill_option.max is not None:
                skill = min(skill, int(skill_option.max))
            return {"Skill Level": skill}
        return {}

    def choose(self, board: chess.Board) -> chess.Move:
        if self.binary and self.binary.exists():
            engine = chess.engine.SimpleEngine.popen_uci(str(self.binary))
            try:
                configuration = self._configuration(engine)
                if configuration:
                    engine.configure(configuration)
                result = engine.play(board, chess.engine.Limit(time=0.04 + self.difficulty * 0.015))
                if result.move in board.legal_moves:
                    return result.move
            finally:
                engine.quit()
        result = self._fallback.analyse(board)
        if result.best_move is None:
            raise ValueError("no legal computer move")
        return result.best_move
