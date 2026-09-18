from __future__ import annotations

from dataclasses import asdict, dataclass


def expected_score(rating: float, opponent_rating: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((opponent_rating - rating) / 400.0))


def update_rating(rating: float, opponent_rating: float, score: float, k_factor: float) -> float:
    if score not in (0.0, 0.5, 1.0):
        raise ValueError("score must be 0, 0.5 or 1")
    if k_factor <= 0:
        raise ValueError("k_factor must be positive")
    return float(rating + k_factor * (score - expected_score(rating, opponent_rating)))


@dataclass(slots=True)
class EloState:
    rating: float = 1200.0
    games_played: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    provisional_games: int = 20

    @property
    def provisional(self) -> bool:
        return self.games_played < self.provisional_games

    def as_dict(self) -> dict[str, float | int | bool]:
        data = asdict(self)
        data["provisional"] = self.provisional
        return data


@dataclass(slots=True)
class EloChange:
    before: float
    after: float
    opponent: float
    expected: float
    score: float
    k_factor: float
    provisional: bool

    @property
    def delta(self) -> float:
        return self.after - self.before

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "before": self.before,
            "after": self.after,
            "delta": self.delta,
            "opponent": self.opponent,
            "expected": self.expected,
            "score": self.score,
            "k_factor": self.k_factor,
            "provisional": self.provisional,
        }
