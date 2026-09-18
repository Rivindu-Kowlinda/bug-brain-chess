from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from policy import FlyAgent


def checkpoint_identity(agent: FlyAgent) -> dict[str, Any]:
    """Bind weights to the directed graph, signs, interfaces and rate dynamics."""
    digest = hashlib.sha256(agent.graph.dataset_id.encode())
    for name in (
        "node_ids", "edge_index", "edge_weight", "edge_sign", "edge_signed_weight",
        "input_mask", "output_mask",
    ):
        array = getattr(agent.graph, name)
        digest.update(name.encode())
        if array is None:
            digest.update(b"none")
        else:
            canonical = np.ascontiguousarray(array)
            digest.update(str((canonical.shape, canonical.dtype)).encode())
            digest.update(canonical.tobytes())
    return {
        "graph_sha256": digest.hexdigest(),
        "dynamics": {
            "leak": agent.dynamics.leak,
            "gain": agent.dynamics.gain,
            "steps_per_move": agent.steps_per_move,
        },
    }


def load_checkpoint(
    agent: FlyAgent,
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    expected_state_mode: str = "connectome",
) -> dict[str, Any]:
    """Load trainable interfaces only after validating the fixed graph identity."""

    resolved = Path(path).expanduser().resolve()
    payload = torch.load(resolved, map_location=map_location, weights_only=False)
    if int(payload.get("format_version", -1)) != 2:
        raise ValueError("unsupported checkpoint format; regenerate with graph-bound format v2")
    checkpoint_nodes = np.asarray(payload.get("graph_node_ids"), dtype=np.int64)
    if not np.array_equal(checkpoint_nodes, agent.graph.node_ids):
        raise ValueError("checkpoint node IDs/order do not match the loaded connectome")
    identity = checkpoint_identity(agent)
    if payload.get("graph_sha256") != identity["graph_sha256"]:
        raise ValueError("checkpoint directed graph, signs or input/output masks do not match")
    if payload.get("state_mode") != expected_state_mode:
        raise ValueError("checkpoint state mode does not match the requested policy provider")
    if expected_state_mode == "connectome" and payload.get("dynamics") != identity["dynamics"]:
        raise ValueError("checkpoint rate dynamics do not match the runtime configuration")
    # Validate both modules before changing either live module. A malformed
    # checkpoint must not leave the process half-loaded.
    copy.deepcopy(agent.policy).load_state_dict(payload["policy_state_dict"], strict=True)
    copy.deepcopy(agent.input_adapter).load_state_dict(
        payload["input_adapter_state_dict"], strict=True
    )
    agent.policy.load_state_dict(payload["policy_state_dict"], strict=True)
    agent.input_adapter.load_state_dict(payload["input_adapter_state_dict"], strict=True)
    return {
        "path": str(resolved),
        "created_at": payload.get("created_at"),
        "game_id": payload.get("game_id"),
        "dataset": payload.get("dataset"),
        "training_steps": payload.get("training_steps", 0),
        "training_kind": payload.get("training_kind", "legacy_or_postgame_replay"),
        "state_mode": payload.get("state_mode", "connectome"),
        "graph_sha256": payload["graph_sha256"],
        "fixed_connectome": payload.get("fixed_connectome", True),
        "recurrent_topology_used": payload.get("recurrent_topology_used", True),
    }
