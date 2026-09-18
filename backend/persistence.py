from __future__ import annotations

import io
import json
import sqlite3
import threading
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from elo import EloChange, EloState, expected_score, update_rating


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class StateCodec:
    """Losslessly compress exact numeric arrays for synchronized replay."""

    @staticmethod
    def encode(array: np.ndarray | None) -> bytes | None:
        if array is None:
            return None
        buffer = io.BytesIO()
        np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
        return zlib.compress(buffer.getvalue(), level=6)

    @staticmethod
    def decode(payload: bytes | None) -> np.ndarray | None:
        if payload is None:
            return None
        raw = zlib.decompress(payload)
        return np.load(io.BytesIO(raw), allow_pickle=False)


@dataclass(slots=True)
class TimelineRecord:
    game_id: str
    sequence: int
    timestamp: str
    fen: str
    move_uci: str | None
    phase: str
    payload: dict[str, Any]
    neural_state: np.ndarray | None
    encoded_input: np.ndarray | None


class SQLiteRepository:
    """Thread-safe SQLite persistence for games, replay and checkpoints."""

    def __init__(
        self,
        path: str | Path,
        *,
        initial_rating: float = 1200.0,
        provisional_games: int = 20,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_rating = float(initial_rating)
        self.provisional_games = int(provisional_games)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                yield self._connection
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def _migrate(self) -> None:
        with self._lock:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS ratings (
                    identity TEXT PRIMARY KEY,
                    rating REAL NOT NULL,
                    games_played INTEGER NOT NULL,
                    wins INTEGER NOT NULL,
                    losses INTEGER NOT NULL,
                    draws INTEGER NOT NULL,
                    provisional_games INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rating_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    game_id TEXT,
                    timestamp TEXT NOT NULL,
                    rating_before REAL NOT NULL,
                    rating_after REAL NOT NULL,
                    opponent_rating REAL NOT NULL,
                    expected_score REAL NOT NULL,
                    actual_score REAL NOT NULL,
                    k_factor REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rating_buckets (
                    bucket TEXT PRIMARY KEY,
                    games INTEGER NOT NULL DEFAULT 0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    losses INTEGER NOT NULL DEFAULT 0,
                    draws INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS games (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    human_color TEXT,
                    difficulty INTEGER,
                    status TEXT NOT NULL,
                    result TEXT,
                    opponent TEXT NOT NULL,
                    opponent_rating REAL NOT NULL,
                    fly_color TEXT,
                    fly_rating_before REAL NOT NULL,
                    fly_rating_after REAL,
                    initial_fen TEXT NOT NULL,
                    current_fen TEXT NOT NULL,
                    pgn TEXT NOT NULL DEFAULT '',
                    move_history_json TEXT NOT NULL DEFAULT '[]',
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS timeline (
                    game_id TEXT NOT NULL REFERENCES games(id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    fen TEXT NOT NULL,
                    move_uci TEXT,
                    phase TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    neural_state BLOB,
                    encoded_input BLOB,
                    PRIMARY KEY (game_id, sequence)
                );
                CREATE INDEX IF NOT EXISTS idx_timeline_game ON timeline(game_id, sequence);
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    game_id TEXT,
                    training_steps INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL
                );
                """
            )
            self._connection.execute(
                """
                INSERT OR IGNORE INTO ratings
                    (identity, rating, games_played, wins, losses, draws,
                     provisional_games, updated_at)
                VALUES ('fly', ?, 0, 0, 0, 0, ?, ?)
                """,
                (self.initial_rating, self.provisional_games, utc_now()),
            )
            self._connection.commit()

    def rating_state(self) -> EloState:
        with self._lock:
            row = self._connection.execute("SELECT * FROM ratings WHERE identity='fly'").fetchone()
        if row is None:
            raise RuntimeError("fly rating row is missing")
        return EloState(
            rating=float(row["rating"]),
            games_played=int(row["games_played"]),
            wins=int(row["wins"]),
            losses=int(row["losses"]),
            draws=int(row["draws"]),
            provisional_games=int(row["provisional_games"]),
        )

    @staticmethod
    def _rating_bucket(rating: float) -> str:
        lower = int(rating // 200) * 200
        return f"{lower}-{lower + 199}"

    def record_elo(
        self,
        *,
        game_id: str,
        opponent_rating: float,
        score: float,
        k_factor: float,
    ) -> EloChange:
        if score not in (0.0, 0.5, 1.0):
            raise ValueError("score must be 0, 0.5 or 1")
        with self.transaction() as connection:
            row = connection.execute("SELECT * FROM ratings WHERE identity='fly'").fetchone()
            before = float(row["rating"])
            expected = expected_score(before, opponent_rating)
            after = update_rating(before, opponent_rating, score, k_factor)
            games = int(row["games_played"]) + 1
            win = int(score == 1.0)
            loss = int(score == 0.0)
            draw = int(score == 0.5)
            connection.execute(
                """
                UPDATE ratings SET rating=?, games_played=?, wins=wins+?,
                    losses=losses+?, draws=draws+?, updated_at=?
                WHERE identity='fly'
                """,
                (after, games, win, loss, draw, utc_now()),
            )
            connection.execute(
                """
                INSERT INTO rating_history
                    (game_id, timestamp, rating_before, rating_after,
                     opponent_rating, expected_score, actual_score, k_factor)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (game_id, utc_now(), before, after, opponent_rating, expected, score, k_factor),
            )
            bucket = self._rating_bucket(opponent_rating)
            connection.execute(
                """
                INSERT INTO rating_buckets(bucket, games, wins, losses, draws)
                VALUES (?, 1, ?, ?, ?)
                ON CONFLICT(bucket) DO UPDATE SET
                    games=games+1, wins=wins+excluded.wins,
                    losses=losses+excluded.losses, draws=draws+excluded.draws
                """,
                (bucket, win, loss, draw),
            )
        return EloChange(
            before=before,
            after=after,
            opponent=float(opponent_rating),
            expected=expected,
            score=score,
            k_factor=float(k_factor),
            provisional=games < int(row["provisional_games"]),
        )

    def elo_history(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM rating_history ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def rating_performance(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM rating_buckets ORDER BY bucket"
            ).fetchall()
        return [dict(row) for row in rows]

    def create_game(self, game: dict[str, Any]) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO games (
                    id, mode, human_color, difficulty, status, result, opponent,
                    opponent_rating, fly_color, fly_rating_before, fly_rating_after,
                    initial_fen, current_fen, pgn, move_history_json, started_at,
                    completed_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game["id"],
                    game["mode"],
                    game.get("human_color"),
                    game.get("difficulty"),
                    game["status"],
                    game.get("result"),
                    game.get("opponent", "human"),
                    float(game["opponent_rating"])
                    if game.get("opponent_rating") is not None
                    else 0.0,
                    game.get("fly_color"),
                    float(game["fly_rating_before"]),
                    game.get("fly_rating_after"),
                    game["initial_fen"],
                    game["current_fen"],
                    game.get("pgn", ""),
                    json.dumps(game.get("move_history", [])),
                    game.get("started_at", utc_now()),
                    game.get("completed_at"),
                    json.dumps(game.get("metadata", {}), separators=(",", ":")),
                ),
            )

    def update_game(self, game_id: str, **fields: Any) -> None:
        allowed = {
            "status",
            "result",
            "fly_rating_after",
            "current_fen",
            "pgn",
            "move_history_json",
            "completed_at",
            "metadata_json",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unsupported game fields: {sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{field}=?" for field in fields)
        with self.transaction() as connection:
            cursor = connection.execute(
                f"UPDATE games SET {assignments} WHERE id=?",  # noqa: S608 - allowlisted fields
                (*fields.values(), game_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(game_id)

    @staticmethod
    def _game_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["move_history"] = json.loads(data.pop("move_history_json"))
        data["metadata"] = json.loads(data.pop("metadata_json"))
        return data

    def get_game(self, game_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM games WHERE id=?", (game_id,)).fetchone()
        return self._game_row(row) if row else None

    def active_fly_game_ids(self) -> list[str]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT id FROM games WHERE status='active' "
                "AND mode IN ('human_vs_fly', 'fly_vs_engine', 'self_play') ORDER BY id"
            ).fetchall()
        return [row["id"] for row in rows]

    def pending_training_game_ids(self) -> set[str]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT id, metadata_json FROM games WHERE status='completed'"
            ).fetchall()
        return {
            row["id"] for row in rows
            if (json.loads(row["metadata_json"]).get("training_report") or {}).get("status")
            in {"deferred", "failed"}
        }

    def list_games(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM games ORDER BY started_at DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
        return [self._game_row(row) for row in rows]

    def append_timeline(self, record: TimelineRecord) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO timeline
                    (game_id, sequence, timestamp, fen, move_uci, phase,
                     payload_json, neural_state, encoded_input)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.game_id,
                    record.sequence,
                    record.timestamp,
                    record.fen,
                    record.move_uci,
                    record.phase,
                    json.dumps(record.payload, separators=(",", ":")),
                    StateCodec.encode(record.neural_state),
                    StateCodec.encode(record.encoded_input),
                ),
            )

    def timeline(
        self,
        game_id: str,
        *,
        after_sequence: int = -1,
        limit: int = 512,
        include_arrays: bool = True,
        latest: bool = False,
    ) -> list[TimelineRecord]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM timeline WHERE game_id=? AND sequence>?
                ORDER BY sequence """ + ("DESC" if latest else "ASC") + " LIMIT ?",
                (game_id, int(after_sequence), max(1, min(int(limit), 5000))),
            ).fetchall()
        if latest:
            rows.reverse()
        return [
            TimelineRecord(
                game_id=row["game_id"],
                sequence=int(row["sequence"]),
                timestamp=row["timestamp"],
                fen=row["fen"],
                move_uci=row["move_uci"],
                phase=row["phase"],
                payload=json.loads(row["payload_json"]),
                neural_state=StateCodec.decode(row["neural_state"]) if include_arrays else None,
                encoded_input=StateCodec.decode(row["encoded_input"]) if include_arrays else None,
            )
            for row in rows
        ]

    def training_samples(self, limit: int = 512) -> list[dict[str, Any]]:
        """Return replay labels only for games where Fly has one fixed colour.

        Self-play uses the same policy for both sides.  A single game-level result
        cannot be used as one common Fly-perspective value target for decisions made
        by both colours, so those frames are deliberately excluded from this
        post-game supervised replay path.
        """

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT t.neural_state, t.payload_json, g.result, g.fly_color
                FROM timeline t JOIN games g ON g.id=t.game_id
                WHERE t.phase='decision' AND t.neural_state IS NOT NULL
                    AND g.status='completed' AND g.result IS NOT NULL
                    AND g.mode IN ('human_vs_fly', 'fly_vs_engine')
                    AND g.fly_color IN ('white', 'black')
                ORDER BY t.timestamp DESC LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        samples: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            if "selected_index" not in payload or "legal_indices" not in payload:
                continue
            result = row["result"]
            fly_color = row["fly_color"]
            if result == "1/2-1/2":
                outcome = 0.0
            elif (result == "1-0" and fly_color == "white") or (
                result == "0-1" and fly_color == "black"
            ):
                outcome = 1.0
            else:
                outcome = -1.0
            samples.append(
                {
                    "state": StateCodec.decode(row["neural_state"]),
                    "legal_indices": payload["legal_indices"],
                    "selected_index": payload["selected_index"],
                    "outcome": outcome,
                }
            )
        return samples

    def record_checkpoint(
        self,
        path: str | Path,
        *,
        game_id: str | None,
        training_steps: int,
        metrics: dict[str, Any],
    ) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO checkpoints(path, created_at, game_id, training_steps, metrics_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(path), utc_now(), game_id, int(training_steps), json.dumps(metrics)),
            )

    def list_checkpoints(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM checkpoints ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), 1000)),),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["metrics"] = json.loads(item.pop("metrics_json"))
            result.append(item)
        return result
