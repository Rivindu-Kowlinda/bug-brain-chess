from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from .graph import ConnectomeGraph, ConnectomeValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_MANIFEST = PROJECT_ROOT / "connectome/dataset_manifest.json"
DEFAULT_CONNECTOME_CANDIDATES = (
    PROJECT_ROOT / "connectome/data/processed/malecns_v1_runtime.npz",
    PROJECT_ROOT / "connectome/data/processed/malecns_v1_connectome.npz",
    PROJECT_ROOT / "connectome/data/processed/malecns_v1_descending.npz",
)

_SOURCE_CHECKSUM_FIELDS = {
    "annotations": "annotations_sha256",
    "neurotransmitters": "neurotransmitters_sha256",
    "weights": "weights_sha256",
}


def _scalar_text(value: np.ndarray | str | bytes | None) -> str:
    if value is None:
        return "{}"
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ConnectomeValidationError("metadata_json must be a scalar UTF-8 string")
        value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json_object(path: Path, *, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConnectomeValidationError(f"invalid {description} at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConnectomeValidationError(f"{description} at {path} must contain a JSON object")
    return value


def _validate_provenance(
    path: Path,
    metadata: dict[str, Any],
    *,
    node_count: int,
    edge_count: int,
) -> dict[str, Any]:
    """Classify an artifact without ever inferring biological provenance.

    Explicit synthetic/engineered artifacts are accepted as non-biological.
    A biological MaleCNS derivative must match the repository's locked source
    checksums and its own adjacent SHA-256 sidecar. This does not claim that the
    engineered reduction is part of the upstream release; it proves which
    locked release inputs and local build artifact are being used.
    """

    result = dict(metadata)
    synthetic = result.get("synthetic") is True
    biological = result.get("biological") is True
    if synthetic:
        if biological:
            raise ConnectomeValidationError(
                "connectome metadata cannot declare both synthetic and biological"
            )
        dataset = result.get("dataset")
        if not isinstance(dataset, str) or not dataset.strip():
            raise ConnectomeValidationError(
                "synthetic/development connectome metadata must include a dataset label"
            )
        result.update(
            {
                "biological": False,
                "provenance_verified": False,
                "provenance_status": "explicit_non_biological_artifact",
            }
        )
        return result

    if not biological:
        raise ConnectomeValidationError(
            "connectome provenance is unproven: metadata must explicitly declare either "
            "biological=true or synthetic=true"
        )

    manifest = _read_json_object(DATASET_MANIFEST, description="dataset manifest")
    expected_dataset = manifest.get("dataset")
    if result.get("dataset") != expected_dataset:
        raise ConnectomeValidationError(
            f"biological connectome dataset must be {expected_dataset!r}; "
            f"observed {result.get('dataset')!r}"
        )
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ConnectomeValidationError("dataset manifest is missing its files object")
    for source_name, metadata_field in _SOURCE_CHECKSUM_FIELDS.items():
        source = files.get(source_name)
        expected = source.get("sha256") if isinstance(source, dict) else None
        observed = result.get(metadata_field)
        if not isinstance(expected, str) or observed != expected:
            raise ConnectomeValidationError(
                f"biological connectome provenance mismatch for {metadata_field}: "
                f"expected the locked {source_name} checksum"
            )
    for field, observed in (("node_count", node_count), ("edge_count", edge_count)):
        if result.get(field) != observed:
            raise ConnectomeValidationError(
                f"biological connectome metadata {field}={result.get(field)!r} "
                f"does not match artifact value {observed}"
            )

    sidecar_path = path.with_suffix(".metadata.json")
    if not sidecar_path.is_file():
        raise ConnectomeValidationError(
            f"biological connectome requires a verified artifact sidecar: {sidecar_path}"
        )
    sidecar = _read_json_object(sidecar_path, description="connectome artifact sidecar")
    for field in (
        "dataset",
        "biological",
        "node_count",
        "edge_count",
        *_SOURCE_CHECKSUM_FIELDS.values(),
    ):
        if sidecar.get(field) != result.get(field):
            raise ConnectomeValidationError(
                f"connectome sidecar field {field!r} does not match embedded metadata"
            )
    artifact_sha256 = _sha256(path)
    if sidecar.get("output_sha256") != artifact_sha256:
        raise ConnectomeValidationError(
            "connectome artifact SHA-256 does not match its provenance sidecar"
        )
    result.update(
        {
            "synthetic": False,
            "provenance_verified": True,
            "provenance_status": "verified_malecns_derivative",
            "artifact_sha256": artifact_sha256,
            "provenance_sidecar": str(sidecar_path),
        }
    )
    return result


def load_npz(path: str | Path) -> ConnectomeGraph:
    """Load the safe, pickle-free MaleCNS runtime NPZ contract.

    Required keys are ``node_ids``, ``edge_index`` and ``edge_weight``.
    Coordinates/regions are optional only to permit older derived artifacts;
    their absence is represented explicitly rather than invented.
    """

    resolved = Path(path).expanduser().resolve()
    try:
        archive = np.load(resolved, allow_pickle=False)
    except ValueError as exc:
        raise ConnectomeValidationError(
            f"{resolved} requires pickle or contains unsupported arrays; refusing unsafe load"
        ) from exc
    with archive:
        missing = {"node_ids", "edge_index", "edge_weight"} - set(archive.files)
        if missing:
            raise ConnectomeValidationError(f"{resolved} is missing keys: {sorted(missing)}")
        node_ids = archive["node_ids"]
        edge_index = archive["edge_index"]
        if edge_index.ndim == 2 and edge_index.shape[1] == 2 and edge_index.shape[0] != 2:
            edge_index = edge_index.T
        edge_weight = archive["edge_weight"]
        n = int(node_ids.shape[0])
        coordinates = (
            archive["coordinates"]
            if "coordinates" in archive.files
            else (
                archive["coords"]
                if "coords" in archive.files
                else np.full((n, 3), np.nan, dtype=np.float32)
            )
        )
        if "region_ids" in archive.files:
            region_ids = archive["region_ids"]
            region_names = archive["region_names"] if "region_names" in archive.files else None
        elif "regions" in archive.files:
            raw_regions = np.asarray(archive["regions"])
            if raw_regions.dtype.kind in "iu":
                region_ids = raw_regions
                region_names = archive["region_names"] if "region_names" in archive.files else None
            else:
                region_names, region_ids = np.unique(raw_regions.astype(str), return_inverse=True)
        else:
            region_ids = np.zeros(n, dtype=np.int32)
            region_names = None
        if region_names is None:
            region_names = np.asarray(
                [f"region_{index}" for index in range(int(np.max(region_ids, initial=0)) + 1)],
                dtype="U32",
            )
        try:
            metadata_key = (
                "metadata_json"
                if "metadata_json" in archive.files
                else ("metadata" if "metadata" in archive.files else None)
            )
            if metadata_key is None:
                raise ConnectomeValidationError(
                    f"{resolved} has no metadata; refusing to infer biological provenance"
                )
            metadata = json.loads(_scalar_text(archive[metadata_key]))
        except json.JSONDecodeError as exc:
            raise ConnectomeValidationError("metadata_json is not valid JSON") from exc
        for key in ("dataset", "version", "selection", "checksums"):
            if key in archive.files and key not in metadata:
                metadata[key] = _scalar_text(archive[key])
        unsafe_optional: list[str] = []

        def optional_array(name: str) -> np.ndarray | None:
            if name not in archive.files:
                return None
            try:
                return archive[name]
            except ValueError:
                # Older processors accidentally emitted optional annotation text
                # as pickle-backed object arrays. Never enable pickle for them;
                # retain the biological numeric graph and flag omitted labels.
                unsafe_optional.append(name)
                return None

        neuron_types = optional_array("types")
        superclasses = optional_array("superclass")
        input_mask = archive["input_mask"] if "input_mask" in archive.files else None
        output_mask = archive["output_mask"] if "output_mask" in archive.files else None
        edge_sign = archive["edge_sign"] if "edge_sign" in archive.files else None
        edge_signed_weight = (
            archive["edge_signed_weight"] if "edge_signed_weight" in archive.files else None
        )
    if not isinstance(metadata, dict):
        raise ConnectomeValidationError("metadata_json must decode to an object")
    metadata = _validate_provenance(
        resolved,
        metadata,
        node_count=n,
        edge_count=int(np.asarray(edge_weight).shape[0]),
    )
    metadata.setdefault("weight_semantics", "directed_unsigned_synapse_count")
    if unsafe_optional:
        metadata["ignored_unsafe_object_arrays"] = unsafe_optional
    return ConnectomeGraph(
        node_ids=node_ids,
        edge_index=edge_index,
        edge_weight=edge_weight,
        coordinates=coordinates,
        region_ids=region_ids,
        region_names=region_names,
        metadata=metadata,
        source_path=str(resolved),
        neuron_types=neuron_types,
        superclasses=superclasses,
        input_mask=input_mask,
        output_mask=output_mask,
        edge_sign=edge_sign,
        edge_signed_weight=edge_signed_weight,
    )


def synthetic_connectome(node_count: int = 4096, seed: int = 7202026) -> ConnectomeGraph:
    """Create a deterministic test/development graph, never presented as MaleCNS."""

    if node_count < 16:
        raise ValueError("synthetic node_count must be at least 16")
    rng = np.random.default_rng(seed)
    # A directed small-world-like ring plus sparse long-range projections. This is
    # deliberately an engineering fallback, not a biological reconstruction.
    ring_width = min(4, node_count - 1)
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    base = np.arange(node_count, dtype=np.int64)
    for offset in range(1, ring_width + 1):
        sources.append(base)
        targets.append((base + offset) % node_count)
        sources.append(base)
        targets.append((base - offset) % node_count)
    random_edges = max(node_count * 3, 1)
    sources.append(rng.integers(0, node_count, size=random_edges, dtype=np.int64))
    targets.append(rng.integers(0, node_count, size=random_edges, dtype=np.int64))
    edge_index = np.vstack([np.concatenate(sources), np.concatenate(targets)])
    keep = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, keep]
    weights = rng.lognormal(mean=1.2, sigma=0.75, size=edge_index.shape[1]).astype(np.float32)
    theta = np.linspace(0, 8 * np.pi, node_count, endpoint=False, dtype=np.float32)
    coordinates = np.column_stack(
        [np.cos(theta), np.sin(theta), np.linspace(-1, 1, node_count, dtype=np.float32)]
    ).astype(np.float32)
    region_ids = (np.arange(node_count) % 8).astype(np.int32)
    region_names = np.asarray([f"synthetic_region_{i}" for i in range(8)], dtype="U20")
    return ConnectomeGraph(
        node_ids=-(np.arange(node_count, dtype=np.int64) + 1),
        edge_index=edge_index,
        edge_weight=weights,
        coordinates=coordinates,
        region_ids=region_ids,
        region_names=region_names,
        metadata={
            "dataset": "synthetic-development-graph",
            "synthetic": True,
            "biological": False,
            "provenance_verified": False,
            "provenance_status": "explicit_non_biological_artifact",
            "seed": seed,
            "warning": "NOT MaleCNS; deterministic fallback for tests/development only",
            "weight_semantics": "engineered_positive_weight",
        },
        source_path=None,
        neuron_types=np.asarray(["synthetic"] * node_count, dtype="U9"),
        superclasses=np.asarray(["synthetic"] * node_count, dtype="U9"),
        input_mask=np.arange(node_count) % 8 == 0,
        output_mask=np.arange(node_count) % 8 == 7,
    )


def load_connectome(
    path: str | Path | None = None,
    *,
    allow_synthetic: bool = False,
    synthetic_nodes: int = 4096,
    seed: int = 7202026,
) -> ConnectomeGraph:
    """Load an explicit/default MaleCNS NPZ or a loudly labelled fallback."""

    explicit = path or os.environ.get("BUGBRAIN_CONNECTOME_PATH")
    if explicit:
        resolved = Path(explicit).expanduser()
        if not resolved.exists():
            if not allow_synthetic:
                raise FileNotFoundError(resolved)
            reason = f"configured connectome not found: {resolved}"
        else:
            return load_npz(resolved)
    else:
        for candidate in DEFAULT_CONNECTOME_CANDIDATES:
            if candidate.exists():
                return load_npz(candidate)
        reason = "no processed MaleCNS NPZ was found"

    if not allow_synthetic:
        raise FileNotFoundError(reason)
    warnings.warn(
        f"{reason}; using deterministic synthetic graph. This runtime is NOT biological MaleCNS.",
        RuntimeWarning,
        stacklevel=2,
    )
    graph = synthetic_connectome(synthetic_nodes, seed)
    graph.metadata["fallback_reason"] = reason
    return graph
