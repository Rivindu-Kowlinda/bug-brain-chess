from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings
from backend.game_service import GameService
from backend.persistence import SQLiteRepository
from connectome import ConnectomeGraph, load_connectome
from encoding import ChessPositionEncoder
from policy.opponents import ComputerOpponent

from .schemas import CreateGameRequest, MoveRequest, WebSocketCommand


class WebSocketHub:
    def __init__(self) -> None:
        self.connections: dict[str, set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect(self, game_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self.connections[game_id].add(websocket)

    async def disconnect(self, game_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            self.connections[game_id].discard(websocket)
            if not self.connections[game_id]:
                self.connections.pop(game_id, None)

    async def broadcast(self, game_id: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self.connections.get(game_id, ()))
        stale: list[WebSocket] = []
        for target in targets:
            try:
                await target.send_json(payload)
            except Exception:
                stale.append(target)
        for target in stale:
            await self.disconnect(game_id, target)


def _connectome_visualization(
    graph: ConnectomeGraph, *, max_nodes: int, max_edges: int
) -> dict[str, Any]:
    outgoing, incoming = graph.degree()
    importance = outgoing + incoming
    if graph.node_count <= max_nodes:
        selected = np.arange(graph.node_count, dtype=np.int64)
    else:
        # Retain the strongest hubs plus an even spatial/topological sample.
        hub_count = max_nodes // 2
        hubs = np.argpartition(importance, -hub_count)[-hub_count:]
        spread = np.linspace(0, graph.node_count - 1, max_nodes - hub_count, dtype=np.int64)
        selected = np.unique(np.concatenate([hubs, spread]))
        if selected.size > max_nodes:
            selected = selected[:max_nodes]
    selected_set = set(selected.tolist())
    local_index = {int(global_index): offset for offset, global_index in enumerate(selected)}
    edge_keep = np.asarray(
        [
            index
            for index, (source, target) in enumerate(graph.edge_index.T)
            if int(source) in selected_set and int(target) in selected_set
        ],
        dtype=np.int64,
    )
    if max_edges == 0:
        edge_keep = np.empty(0, dtype=np.int64)
    elif edge_keep.size > max_edges:
        weights = graph.edge_weight[edge_keep]
        strongest = np.argpartition(weights, -max_edges)[-max_edges:]
        edge_keep = edge_keep[strongest]
    coords = graph.normalized_coordinates()
    nodes = []
    for global_index in selected:
        index = int(global_index)
        region = int(graph.region_ids[index])
        nodes.append(
            {
                "index": index,
                "node_id": int(graph.node_ids[index]),
                "position": coords[index].tolist(),
                "raw_position": graph.coordinates[index].tolist()
                if np.all(np.isfinite(graph.coordinates[index]))
                else None,
                "region_id": region,
                "region": str(graph.region_names[region]),
                "type": str(graph.neuron_types[index]) if graph.neuron_types is not None else None,
                "superclass": str(graph.superclasses[index])
                if graph.superclasses is not None
                else None,
                "input": bool(graph.input_mask[index]) if graph.input_mask is not None else False,
                "output": bool(graph.output_mask[index])
                if graph.output_mask is not None
                else False,
            }
        )
    edges = [
        {
            "source": local_index[int(graph.edge_index[0, index])],
            "target": local_index[int(graph.edge_index[1, index])],
            "weight": float(graph.edge_weight[index]),
        }
        for index in edge_keep
    ]
    return {
        "dataset": graph.dataset_id,
        "biological": not graph.is_synthetic,
        "synthetic": graph.is_synthetic,
        "nodes": nodes,
        "edges": edges,
        "sampled": selected.size < graph.node_count or edge_keep.size < graph.edge_count,
        "total_nodes": graph.node_count,
        "total_edges": graph.edge_count,
        "activity_contract": "node.index addresses the exact neural.activity vector",
    }


def create_app(
    settings: Settings | None = None,
    *,
    graph: ConnectomeGraph | None = None,
    repository: SQLiteRepository | None = None,
) -> FastAPI:
    runtime_settings = settings or Settings.load()
    runtime_graph = graph or load_connectome(
        runtime_settings.connectome.path,
        allow_synthetic=runtime_settings.connectome.allow_synthetic,
        synthetic_nodes=runtime_settings.connectome.runtime_nodes,
        seed=runtime_settings.agent.seed,
    )
    runtime_repository = repository or SQLiteRepository(
        runtime_settings.database_path,
        initial_rating=runtime_settings.elo.initial_provisional_rating,
        provisional_games=runtime_settings.elo.provisional_games,
    )
    hub = WebSocketHub()
    games = GameService(runtime_settings, runtime_graph, runtime_repository)
    games.set_broadcaster(hub.broadcast)

    api = FastAPI(
        title="Bug Brain Chess API",
        version="0.1.0",
        description="Inspectable chess decisions over fixed MaleCNS v1 topology",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    api.state.settings = runtime_settings
    api.state.graph = runtime_graph
    api.state.repository = runtime_repository
    api.state.games = games
    api.state.websocket_hub = hub

    @api.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok" if not runtime_graph.is_synthetic else "degraded",
            "dataset": runtime_graph.dataset_id,
            "biological_connectome": not runtime_graph.is_synthetic,
            "synthetic_fallback": runtime_graph.is_synthetic,
            "warning": runtime_graph.metadata.get("warning"),
        }

    @api.get("/api/system")
    async def system() -> dict[str, Any]:
        computer_backend = ComputerOpponent(runtime_settings.agent.search_depth).backend
        return {
            "connectome": runtime_graph.summary(),
            "agent": games.agent.provenance(),
            "elo": {
                **runtime_repository.rating_state().as_dict(),
                "history": runtime_repository.elo_history(),
                "performance_by_opponent_range": runtime_repository.rating_performance(),
                "k_factor": runtime_settings.elo.k_factor,
            },
            "modes": ["human_vs_fly", "human_vs_computer", "fly_vs_engine", "self_play", "replay"],
            "recording": {
                "format": "SQLite + lossless zlib-compressed NumPy arrays",
                "database": str(runtime_repository.path),
                "exact_neural_state": True,
            },
            "runtime": {
                "device": str(games.agent.device),
                "stockfish_available": computer_backend == "stockfish",
                "computer_backend": computer_backend,
                "checkpoint_loaded": games.loaded_checkpoint is not None,
                "checkpoint": games.loaded_checkpoint,
                "checkpoint_load_error": games.checkpoint_load_error,
                "checkpoint_selection": games.checkpoint_selection,
                "model_coordination": games.model_coordination(),
            },
        }

    @api.get("/api/connectome/visualization")
    async def connectome_visualization(
        max_nodes: int = Query(default=4096, ge=16, le=20000),
        max_edges: int = Query(default=12000, ge=0, le=100000),
    ) -> dict[str, Any]:
        return _connectome_visualization(
            runtime_graph,
            max_nodes=min(max_nodes, runtime_settings.telemetry.max_visual_neurons),
            max_edges=max_edges,
        )

    @api.get("/api/games")
    async def list_games(limit: int = Query(default=100, ge=1, le=1000)) -> list[dict[str, Any]]:
        return games.list_games(limit)

    @api.get("/api/elo")
    async def elo_status() -> dict[str, Any]:
        return {
            **runtime_repository.rating_state().as_dict(),
            "k_factor": runtime_settings.elo.k_factor,
            "history": runtime_repository.elo_history(),
            "performance_by_opponent_range": runtime_repository.rating_performance(),
        }

    @api.get("/api/checkpoints")
    async def checkpoints(
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        return runtime_repository.list_checkpoints(limit)

    @api.post("/api/games", status_code=201)
    async def create_game(request: CreateGameRequest) -> dict[str, Any]:
        try:
            return await games.create_game(
                mode=request.mode,
                human_color=request.human_color,
                difficulty=request.difficulty,
                opponent_rating=request.opponent_rating,
                initial_fen=request.initial_fen,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/games/{game_id}")
    async def get_game(game_id: str) -> dict[str, Any]:
        try:
            return games.snapshot(games.require_session(game_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="game not found") from exc

    @api.post("/api/games/{game_id}/move")
    async def make_move(game_id: str, request: MoveRequest) -> dict[str, Any]:
        try:
            return await games.submit_human_move(game_id, request.move)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="game not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/games/{game_id}/resign")
    async def resign(game_id: str) -> dict[str, Any]:
        try:
            return await games.resign(game_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="game not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/games/{game_id}/resume")
    async def resume(game_id: str) -> dict[str, Any]:
        try:
            return await games.resume_game(game_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="game not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/games/{game_id}/timeline")
    async def timeline(
        game_id: str,
        after: int = Query(default=-1, ge=-1),
        limit: int = Query(default=512, ge=1, le=5000),
        exact: bool = False,
    ) -> dict[str, Any]:
        if runtime_repository.get_game(game_id) is None:
            raise HTTPException(status_code=404, detail="game not found")
        effective_limit = min(limit, 128) if exact else limit
        frames = games.timeline_payload(
            game_id,
            after_sequence=after,
            limit=effective_limit,
            include_arrays=exact,
        )
        return {
            "game_id": game_id,
            "frames": frames,
            "exact_arrays_included": exact,
            "next_after": frames[-1]["sequence"] if frames else after,
            "page_limit": effective_limit,
            "requested_limit": limit,
        }

    @api.get("/api/games/{game_id}/timeline/{sequence}")
    async def timeline_frame(game_id: str, sequence: int) -> dict[str, Any]:
        if runtime_repository.get_game(game_id) is None:
            raise HTTPException(status_code=404, detail="game not found")
        frames = games.timeline_payload(
            game_id,
            after_sequence=sequence - 1,
            limit=1,
            include_arrays=True,
        )
        if not frames or frames[0]["sequence"] != sequence:
            raise HTTPException(status_code=404, detail="timeline frame not found")
        return frames[0]

    @api.get("/api/encoding/inspect")
    async def inspect_encoding(fen: str = Query(...)) -> dict[str, Any]:
        import chess

        try:
            board = chess.Board(fen)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ChessPositionEncoder().encode(board).as_dict()

    @api.websocket("/ws/games/{game_id}")
    async def game_socket(websocket: WebSocket, game_id: str) -> None:
        try:
            session = games.require_session(game_id)
        except KeyError:
            await websocket.close(code=4404, reason="game not found")
            return
        await hub.connect(game_id, websocket)
        await websocket.send_json({"type": "snapshot", "game": games.snapshot(session)})
        try:
            while True:
                raw = await websocket.receive_json()
                try:
                    command = WebSocketCommand.model_validate(raw)
                    if command.type == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif command.type == "move":
                        if not command.move:
                            raise ValueError("move command requires UCI move")
                        await games.submit_human_move(game_id, command.move)
                    elif command.type == "resign":
                        await games.resign(game_id)
                except (ValueError, KeyError) as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            await hub.disconnect(game_id, websocket)

    return api


app = create_app()
