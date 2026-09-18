from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from connectome import ConnectomeGraph


@dataclass(slots=True)
class BrainTrace:
    """Exact states emitted by one recurrent reasoning run."""

    states: Tensor
    deltas: Tensor
    input_current: Tensor
    start_step: int
    step_ms: tuple[float, ...]

    @property
    def final_state(self) -> Tensor:
        return self.states[-1]

    def detached(self) -> BrainTrace:
        return BrainTrace(
            states=self.states.detach().cpu(),
            deltas=self.deltas.detach().cpu(),
            input_current=self.input_current.detach().cpu(),
            start_step=self.start_step,
            step_ms=self.step_ms,
        )

    @property
    def propagation_ms(self) -> float:
        return float(sum(self.step_ms))


class SparseRateDynamics(nn.Module):
    """Leaky rate dynamics using the fixed MaleCNS adjacency as a sparse tensor.

    Biological fields are the directed topology and unsigned synapse counts.
    The log transform, row normalization, signs, leak, gain, bias and ``tanh``
    activation are engineered and surfaced by :meth:`provenance`.
    """

    def __init__(
        self,
        graph: ConnectomeGraph,
        *,
        leak: float = 0.32,
        gain: float = 0.88,
        sign_policy: str = "engineered_hash_80e20i",
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if not 0 < leak <= 1:
            raise ValueError("leak must be in (0, 1]")
        if gain <= 0:
            raise ValueError("gain must be positive")
        self.graph = graph
        self.leak = float(leak)
        self.gain = float(gain)
        self.sign_policy = sign_policy
        if graph.edge_signed_weight is not None:
            self.effective_sign_policy = "processed_engineered_edge_signed_weight"
        elif graph.edge_sign is not None:
            self.effective_sign_policy = "processed_engineered_edge_sign"
        else:
            self.effective_sign_policy = sign_policy
        recurrent = self._make_recurrent(graph, sign_policy, device)
        self.register_buffer("recurrent", recurrent)
        self.register_buffer(
            "bias", torch.zeros(graph.node_count, dtype=torch.float32, device=device)
        )

    @staticmethod
    def _make_recurrent(
        graph: ConnectomeGraph,
        sign_policy: str,
        device: str | torch.device,
    ) -> Tensor:
        pre = graph.edge_index[0]
        post = graph.edge_index[1]
        if graph.edge_signed_weight is not None:
            signed_magnitude = graph.edge_signed_weight.astype(np.float64)
        elif graph.edge_sign is not None:
            signed_magnitude = np.log1p(
                graph.edge_weight.astype(np.float64)
            ) * graph.edge_sign.astype(np.float64)
        else:
            magnitude = np.log1p(graph.edge_weight.astype(np.float64))
            if sign_policy == "all_excitatory":
                signs = np.ones(graph.node_count, dtype=np.float64)
            elif sign_policy == "engineered_hash_80e20i":
                # Stable per-presynaptic-neuron Dale-like assignment. This is a
                # dynamics assumption, not an inferred transmitter/receptor label.
                hashed = np.asarray(graph.node_ids, dtype=np.uint64) * np.uint64(
                    11400714819323198485
                )
                signs = np.where(hashed % np.uint64(5) == 0, -1.0, 1.0)
            else:
                raise ValueError(f"unknown sign_policy: {sign_policy}")
            signed_magnitude = magnitude * signs[pre]
        magnitude = np.abs(signed_magnitude)
        row_sum = np.zeros(graph.node_count, dtype=np.float64)
        np.add.at(row_sum, post, magnitude)
        values = (signed_magnitude / np.maximum(row_sum[post], 1.0)).astype(np.float32)
        # torch sparse.mm computes target/post rows from source/pre columns.
        indices = torch.as_tensor(np.vstack([post, pre]), dtype=torch.long, device=device)
        tensor = torch.sparse_coo_tensor(
            indices,
            torch.as_tensor(values, dtype=torch.float32, device=device),
            (graph.node_count, graph.node_count),
            device=device,
            check_invariants=True,
        )
        return tensor.coalesce()

    def initial_state(self) -> Tensor:
        return torch.zeros(self.graph.node_count, dtype=torch.float32, device=self.bias.device)

    def step(self, state: Tensor, input_current: Tensor) -> Tensor:
        if state.shape != (self.graph.node_count,):
            raise ValueError(f"state must have shape ({self.graph.node_count},)")
        if input_current.shape != state.shape:
            raise ValueError("input_current must have the same shape as state")
        recurrent_drive = torch.sparse.mm(self.recurrent, state.unsqueeze(1)).squeeze(1)
        target = torch.tanh(self.gain * (recurrent_drive + input_current + self.bias))
        return state + self.leak * (target - state)

    def run(
        self,
        input_current: Tensor,
        *,
        state: Tensor | None = None,
        steps: int = 12,
        start_step: int = 0,
    ) -> BrainTrace:
        if steps < 1:
            raise ValueError("steps must be at least one")
        current = self.initial_state() if state is None else state.to(self.bias.device)
        drive = input_current.to(device=self.bias.device, dtype=torch.float32)
        states: list[Tensor] = []
        deltas: list[Tensor] = []
        step_ms: list[float] = []
        for _ in range(steps):
            started = perf_counter()
            next_state = self.step(current, drive)
            step_ms.append((perf_counter() - started) * 1000.0)
            states.append(next_state)
            deltas.append(next_state - current)
            current = next_state
        # No summarized or separately generated activation exists: this tensor is
        # both the decision state and the visualization/recording source.
        return BrainTrace(
            states=torch.stack(states),
            deltas=torch.stack(deltas),
            input_current=drive,
            start_step=int(start_step),
            step_ms=tuple(step_ms),
        )

    def provenance(self) -> dict[str, object]:
        return {
            "biological": {
                "dataset": self.graph.dataset_id,
                "topology": "directed pre-to-post edges",
                "weight": self.graph.metadata.get("weight_semantics"),
                "node_ids_retained": True,
            },
            "engineered": {
                "model": "leaky_rate_recurrent",
                "weight_transform": "log1p_then_postsynaptic_row_normalized",
                "sign_policy": self.effective_sign_policy,
                "activation": "tanh",
                "leak": self.leak,
                "gain": self.gain,
            },
        }
