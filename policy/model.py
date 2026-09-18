from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from connectome import ConnectomeGraph
from encoding import MOVE_SPACE_SIZE, ChessPositionEncoder


class ChessInputAdapter(nn.Module):
    """Trainable chess-feature adapter targeting an explicit neuron population."""

    def __init__(
        self,
        graph: ConnectomeGraph,
        *,
        input_neurons: int = 512,
        seed: int = 7202026,
    ) -> None:
        super().__init__()
        count = min(max(1, int(input_neurons)), graph.node_count)
        # Spread interfaces across the retained topology. When region metadata
        # exists this covers regions better than a contiguous arbitrary prefix.
        if graph.input_mask is not None and np.any(graph.input_mask):
            candidates = np.flatnonzero(graph.input_mask)
            offsets = np.linspace(
                0, candidates.size - 1, min(count, candidates.size), dtype=np.int64
            )
            selected = candidates[offsets]
            selection_strategy = "processed_input_mask"
        else:
            selected = np.linspace(0, graph.node_count - 1, count, dtype=np.int64)
            selected = np.unique(selected)
            selection_strategy = "evenly_spaced_across_retained_graph"
        self.register_buffer("neuron_indices", torch.from_numpy(selected))
        self.projection = nn.Linear(ChessPositionEncoder.feature_size, selected.size)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            nn.init.xavier_uniform_(self.projection.weight, gain=0.25)
            nn.init.zeros_(self.projection.bias)
        self.node_count = graph.node_count
        self.selection_strategy = selection_strategy

    def forward(self, encoded_position: Tensor) -> Tensor:
        if encoded_position.shape[-1] != ChessPositionEncoder.feature_size:
            raise ValueError(
                f"encoded position must have {ChessPositionEncoder.feature_size} features"
            )
        projected = 0.65 * torch.tanh(self.projection(encoded_position))
        current = torch.zeros(self.node_count, dtype=projected.dtype, device=projected.device)
        return current.scatter(0, self.neuron_indices.to(projected.device), projected)

    def provenance(self, graph: ConnectomeGraph) -> dict[str, object]:
        indices = self.neuron_indices.detach().cpu().numpy()
        return {
            "engineered": True,
            "selection_strategy": self.selection_strategy,
            "input_neuron_count": int(indices.size),
            "input_node_ids": graph.node_ids[indices].tolist(),
            "trainable": True,
        }


class ConnectomePolicy(nn.Module):
    """Compact trainable policy/value interface over exact connectome state.

    Adaptive pooling avoids a dense parameter matrix proportional to the full
    MaleCNS neuron count. Move embeddings use the universal 20,480 action IDs,
    but only legal rows are scored during play and training.
    """

    def __init__(
        self,
        graph: ConnectomeGraph | None = None,
        *,
        hidden_size: int = 64,
        pooled_neurons: int = 256,
        seed: int = 7202026,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.pooled_neurons = int(pooled_neurons)
        if graph is not None and graph.output_mask is not None and np.any(graph.output_mask):
            output_indices = np.flatnonzero(graph.output_mask).astype(np.int64)
            self.readout_strategy = "processed_output_mask"
        elif graph is not None:
            output_indices = np.arange(graph.node_count, dtype=np.int64)
            self.readout_strategy = "all_retained_neurons_no_output_mask"
        else:
            output_indices = np.empty(0, dtype=np.int64)
            self.readout_strategy = "all_state_neurons_no_graph_contract"
        self.register_buffer("output_indices", torch.from_numpy(output_indices))
        self.state_projection = nn.Sequential(
            nn.LayerNorm(self.pooled_neurons + 4),
            nn.Linear(self.pooled_neurons + 4, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
        )
        self.move_embeddings = nn.Embedding(MOVE_SPACE_SIZE, self.hidden_size)
        self.move_bias = nn.Embedding(MOVE_SPACE_SIZE, 1)
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.GELU(),
            nn.Linear(self.hidden_size // 2, 1),
            nn.Tanh(),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1)
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight, gain=0.3)
                    nn.init.zeros_(module.bias)
            nn.init.normal_(self.move_embeddings.weight, mean=0.0, std=0.018)
            nn.init.zeros_(self.move_bias.weight)

    def encode_state(self, state: Tensor) -> Tensor:
        if self.output_indices.numel():
            indices = self.output_indices.to(state.device)
            if state.shape[-1] <= int(indices.max()):
                raise ValueError("state is smaller than the configured output population")
            state = state.index_select(-1, indices)
        if state.ndim == 1:
            source = state.view(1, 1, -1)
            pooled = F.adaptive_avg_pool1d(source, self.pooled_neurons).view(-1)
            summary = torch.stack(
                [state.mean(), state.std(unbiased=False), state.amax(), state.amin()]
            )
            return self.state_projection(torch.cat([pooled, summary]))
        if state.ndim != 2:
            raise ValueError("state must have shape [neurons] or [batch, neurons]")
        pooled = F.adaptive_avg_pool1d(state.unsqueeze(1), self.pooled_neurons).squeeze(1)
        summary = torch.stack(
            [
                state.mean(dim=1),
                state.std(dim=1, unbiased=False),
                state.amax(dim=1),
                state.amin(dim=1),
            ],
            dim=1,
        )
        return self.state_projection(torch.cat([pooled, summary], dim=1))

    def legal_logits(self, state: Tensor, legal_indices: Tensor) -> tuple[Tensor, Tensor]:
        context = self.encode_state(state)
        embeddings = self.move_embeddings(legal_indices)
        bias = self.move_bias(legal_indices).squeeze(-1)
        if context.ndim == 1:
            logits = torch.mv(embeddings, context) / self.hidden_size**0.5 + bias
        else:
            if legal_indices.ndim != 2:
                raise ValueError("batched state requires batched legal_indices")
            logits = torch.einsum("blh,bh->bl", embeddings, context) / self.hidden_size**0.5 + bias
        return logits, self.value_head(context).squeeze(-1)

    def full_logits(self, state: Tensor) -> tuple[Tensor, Tensor]:
        indices = torch.arange(MOVE_SPACE_SIZE, device=state.device)
        return self.legal_logits(state, indices)

    def provenance(self) -> dict[str, object]:
        return {
            "engineered": True,
            "readout_strategy": self.readout_strategy,
            "readout_neuron_count": int(self.output_indices.numel()),
            "pooled_neurons": self.pooled_neurons,
            "hidden_size": self.hidden_size,
        }
