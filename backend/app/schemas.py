from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CreateGameRequest(BaseModel):
    mode: str = "human_vs_fly"
    human_color: Literal["white", "black"] = "white"
    difficulty: int = Field(default=8, ge=1, le=20)
    opponent_rating: float | None = Field(default=None, ge=100, le=4000)
    initial_fen: str | None = None


class MoveRequest(BaseModel):
    move: str = Field(min_length=4, max_length=5, description="UCI move, e.g. e2e4 or a7a8q")


class WebSocketCommand(BaseModel):
    type: Literal["ping", "move", "resign"]
    move: str | None = None
