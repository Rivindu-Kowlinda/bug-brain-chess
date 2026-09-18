from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


class ConnectomeValidationError(ValueError):
    """Raised when a processed connectome violates the runtime contract."""


@dataclass(slots=True)
class ConnectomeGraph:
    """A directed, weighted connectome in compact integer-index form.

    ``edge_index[0]`` is the presynaptic/source index and ``edge_index[1]`` is
    the postsynaptic/target index. ``edge_weight`` retains biological synapse
    counts for MaleCNS artifacts. Any sign or normalization used by the neural
    dynamics is an engineered transform and is deliberately not stored here as
    if it were biological data.
    """

    node_ids: np.ndarray
    edge_index: np.ndarray
    edge_weight: np.ndarray
    coordinates: np.ndarray
    region_ids: np.ndarray
    region_names: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None
    neuron_types: np.ndarray | None = None
    superclasses: np.ndarray | None = None
    input_mask: np.ndarray | None = None
    output_mask: np.ndarray | None = None
    edge_sign: np.ndarray | None = None
    edge_signed_weight: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.node_ids = np.asarray(self.node_ids, dtype=np.int64)
        self.edge_index = np.asarray(self.edge_index, dtype=np.int64)
        self.edge_weight = np.asarray(self.edge_weight, dtype=np.float32)
        self.coordinates = np.asarray(self.coordinates, dtype=np.float32)
        self.region_ids = np.asarray(self.region_ids, dtype=np.int32)
        self.region_names = np.asarray(self.region_names, dtype=str)
        if self.neuron_types is not None:
            self.neuron_types = np.asarray(self.neuron_types, dtype=str)
        if self.superclasses is not None:
            self.superclasses = np.asarray(self.superclasses, dtype=str)
        if self.input_mask is not None:
            self.input_mask = np.asarray(self.input_mask, dtype=bool)
        if self.output_mask is not None:
            self.output_mask = np.asarray(self.output_mask, dtype=bool)
        if self.edge_sign is not None:
            self.edge_sign = np.asarray(self.edge_sign, dtype=np.float32)
        if self.edge_signed_weight is not None:
            self.edge_signed_weight = np.asarray(self.edge_signed_weight, dtype=np.float32)
        self.validate()

    @property
    def node_count(self) -> int:
        return int(self.node_ids.shape[0])

    @property
    def edge_count(self) -> int:
        return int(self.edge_weight.shape[0])

    @property
    def is_synthetic(self) -> bool:
        # Treat every graph without verified biological provenance as a
        # non-biological runtime. This fail-closed definition prevents a
        # metadata omission from turning an arbitrary graph into "MaleCNS".
        return not self.is_biological

    @property
    def is_biological(self) -> bool:
        return (
            self.metadata.get("biological") is True
            and self.metadata.get("provenance_verified") is True
            and self.metadata.get("synthetic") is not True
        )

    @property
    def dataset_id(self) -> str:
        return str(self.metadata.get("dataset", "unknown"))

    def validate(self) -> None:
        n = self.node_ids.shape[0]
        if self.node_ids.ndim != 1 or n == 0:
            raise ConnectomeValidationError("node_ids must be a non-empty 1-D array")
        if np.unique(self.node_ids).shape[0] != n:
            raise ConnectomeValidationError("node_ids must be unique")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ConnectomeValidationError("edge_index must have shape [2, edge_count]")
        if self.edge_index.shape[1] != self.edge_weight.shape[0]:
            raise ConnectomeValidationError("edge_index and edge_weight sizes differ")
        if not np.all(np.isfinite(self.edge_weight)):
            raise ConnectomeValidationError("edge_weight contains NaN or infinity")
        if np.any(self.edge_weight < 0):
            raise ConnectomeValidationError(
                "biological edge_weight must be unsigned; apply engineered signs in dynamics"
            )
        if self.edge_index.size:
            low = int(self.edge_index.min())
            high = int(self.edge_index.max())
            if low < 0 or high >= n:
                raise ConnectomeValidationError(
                    f"edge_index outside [0, {n}): observed [{low}, {high}]"
                )
        if self.coordinates.shape != (n, 3):
            raise ConnectomeValidationError("coordinates must have shape [node_count, 3]")
        if self.region_ids.shape != (n,):
            raise ConnectomeValidationError("region_ids must have shape [node_count]")
        if self.region_names.ndim != 1 or self.region_names.size == 0:
            raise ConnectomeValidationError("region_names must be a non-empty 1-D array")
        if np.any(self.region_ids < 0) or np.any(self.region_ids >= self.region_names.size):
            raise ConnectomeValidationError("region_ids contain an unknown region index")
        for name, values in (
            ("neuron_types", self.neuron_types),
            ("superclasses", self.superclasses),
            ("input_mask", self.input_mask),
            ("output_mask", self.output_mask),
        ):
            if values is not None and values.shape != (n,):
                raise ConnectomeValidationError(f"{name} must have shape [node_count]")
        for name, values in (
            ("edge_sign", self.edge_sign),
            ("edge_signed_weight", self.edge_signed_weight),
        ):
            if values is not None and values.shape != (self.edge_count,):
                raise ConnectomeValidationError(f"{name} must have shape [edge_count]")
        if self.edge_sign is not None and (
            not np.all(np.isfinite(self.edge_sign))
            or np.any(self.edge_sign < -1.0)
            or np.any(self.edge_sign > 1.0)
        ):
            raise ConnectomeValidationError("edge_sign must be finite and within [-1, +1]")

    def degree(self) -> tuple[np.ndarray, np.ndarray]:
        """Return weighted outgoing and incoming biological synapse counts."""

        outgoing = np.zeros(self.node_count, dtype=np.float64)
        incoming = np.zeros(self.node_count, dtype=np.float64)
        np.add.at(outgoing, self.edge_index[0], self.edge_weight)
        np.add.at(incoming, self.edge_index[1], self.edge_weight)
        return outgoing, incoming

    def normalized_coordinates(self) -> np.ndarray:
        """Return display coordinates without changing retained raw soma coordinates."""

        coords = self.coordinates.astype(np.float32, copy=True)
        valid = np.all(np.isfinite(coords), axis=1)
        if not np.any(valid):
            return np.zeros_like(coords)
        centre = np.nanmedian(coords[valid], axis=0)
        coords[valid] -= centre
        scale = float(np.nanpercentile(np.linalg.norm(coords[valid], axis=1), 95))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        coords[valid] /= scale
        # Missing somata remain explicit in metadata, but get a stable origin for WebGL.
        coords[~valid] = 0.0
        return coords

    def summary(self) -> dict[str, Any]:
        valid_coordinates = int(np.all(np.isfinite(self.coordinates), axis=1).sum())
        return {
            "dataset": self.dataset_id,
            "source_path": self.source_path,
            "synthetic": self.is_synthetic,
            "biological": self.is_biological,
            "provenance_verified": bool(self.metadata.get("provenance_verified", False)),
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "coordinate_count": valid_coordinates,
            "region_count": int(self.region_names.size),
            "input_population_count": int(self.input_mask.sum())
            if self.input_mask is not None
            else None,
            "output_population_count": int(self.output_mask.sum())
            if self.output_mask is not None
            else None,
            "engineered_edge_signs": self.edge_sign is not None,
            "metadata": self.metadata,
        }
