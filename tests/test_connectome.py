from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from backend.config import Settings
from connectome import ConnectomeGraph, ConnectomeValidationError
from connectome.loader import (
    DATASET_MANIFEST,
    load_connectome,
    load_npz,
    synthetic_connectome,
)


def _official_provenance(node_count: int, edge_count: int) -> dict[str, object]:
    manifest = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    return {
        "dataset": manifest["dataset"],
        "biological": True,
        "synthetic": False,
        "node_count": node_count,
        "edge_count": edge_count,
        "annotations_sha256": manifest["files"]["annotations"]["sha256"],
        "neurotransmitters_sha256": manifest["files"]["neurotransmitters"]["sha256"],
        "weights_sha256": manifest["files"]["weights"]["sha256"],
    }


def _write_sidecar(path, metadata: dict[str, object]) -> None:
    sidecar = {
        **metadata,
        "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_suffix(".metadata.json").write_text(json.dumps(sidecar), encoding="utf-8")


def test_npz_loader_preserves_biological_contract(tmp_path):
    path = tmp_path / "male.npz"
    metadata = _official_provenance(node_count=3, edge_count=2)
    np.savez_compressed(
        path,
        node_ids=np.asarray([101, 202, 303], dtype=np.int64),
        edge_index=np.asarray([[0, 1], [1, 2]], dtype=np.int64),
        edge_weight=np.asarray([12, 7], dtype=np.float32),
        coordinates=np.arange(9, dtype=np.float32).reshape(3, 3),
        region_ids=np.asarray([0, 1, 1], dtype=np.int32),
        region_names=np.asarray(["brain", "vnc"], dtype="U5"),
        input_mask=np.asarray([True, False, False]),
        output_mask=np.asarray([False, False, True]),
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    _write_sidecar(path, metadata)
    graph = load_npz(path)
    assert graph.dataset_id == "male-cns:v1.0"
    assert not graph.is_synthetic
    assert graph.is_biological
    assert graph.metadata["provenance_verified"] is True
    assert graph.node_count == 3
    assert graph.edge_count == 2
    assert graph.edge_index.tolist() == [[0, 1], [1, 2]]
    assert graph.edge_weight.tolist() == [12.0, 7.0]
    assert graph.input_mask.tolist() == [True, False, False]


def test_npz_loader_rejects_metadata_less_or_unproven_biological_artifacts(tmp_path):
    base = {
        "node_ids": np.asarray([101, 202], dtype=np.int64),
        "edge_index": np.asarray([[0], [1]], dtype=np.int64),
        "edge_weight": np.asarray([3], dtype=np.float32),
    }
    metadata_less = tmp_path / "metadata-less.npz"
    np.savez_compressed(metadata_less, **base)
    with pytest.raises(ConnectomeValidationError, match="no metadata"):
        load_npz(metadata_less)

    assertion_only = tmp_path / "assertion-only.npz"
    np.savez_compressed(
        assertion_only,
        **base,
        metadata_json=np.asarray(json.dumps({"dataset": "male-cns:v1.0", "biological": True})),
    )
    with pytest.raises(ConnectomeValidationError, match="provenance mismatch"):
        load_npz(assertion_only)


def test_npz_loader_accepts_only_explicitly_labelled_non_biological_artifact(tmp_path):
    path = tmp_path / "development.npz"
    np.savez_compressed(
        path,
        node_ids=np.asarray([101, 202], dtype=np.int64),
        edge_index=np.asarray([[0], [1]], dtype=np.int64),
        edge_weight=np.asarray([3], dtype=np.float32),
        metadata_json=np.asarray(
            json.dumps(
                {
                    "dataset": "local-development-fixture",
                    "biological": False,
                    "synthetic": True,
                }
            )
        ),
    )

    graph = load_npz(path)
    assert graph.is_synthetic
    assert not graph.is_biological
    assert graph.metadata["provenance_status"] == "explicit_non_biological_artifact"


def test_npz_loader_rejects_artifact_when_sidecar_checksum_does_not_match(tmp_path):
    path = tmp_path / "tampered.npz"
    metadata = _official_provenance(node_count=2, edge_count=1)
    np.savez_compressed(
        path,
        node_ids=np.asarray([101, 202], dtype=np.int64),
        edge_index=np.asarray([[0], [1]], dtype=np.int64),
        edge_weight=np.asarray([3], dtype=np.float32),
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    _write_sidecar(path, metadata)
    sidecar = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    sidecar["output_sha256"] = "0" * 64
    path.with_suffix(".metadata.json").write_text(json.dumps(sidecar), encoding="utf-8")

    with pytest.raises(ConnectomeValidationError, match="artifact SHA-256"):
        load_npz(path)


def test_synthetic_fallback_is_deterministic_and_explicit():
    first = synthetic_connectome(32, seed=7)
    second = synthetic_connectome(32, seed=7)
    assert first.is_synthetic
    assert first.dataset_id == "synthetic-development-graph"
    assert "NOT MaleCNS" in first.metadata["warning"]
    np.testing.assert_array_equal(first.edge_index, second.edge_index)
    np.testing.assert_allclose(first.edge_weight, second.edge_weight)


def test_synthetic_runtime_requires_explicit_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("BUGBRAIN_ALLOW_SYNTHETIC", raising=False)
    settings = Settings.load(tmp_path / "no-config.json")
    assert settings.connectome.allow_synthetic is False
    with pytest.raises(FileNotFoundError):
        load_connectome(tmp_path / "missing.npz")
    with pytest.warns(RuntimeWarning, match="NOT biological MaleCNS"):
        fallback = load_connectome(
            tmp_path / "missing.npz",
            allow_synthetic=True,
            synthetic_nodes=16,
        )
    assert fallback.is_synthetic
    assert fallback.metadata["fallback_reason"].startswith("configured connectome not found")


def test_graph_rejects_negative_biological_weights():
    with pytest.raises(ConnectomeValidationError, match="unsigned"):
        ConnectomeGraph(
            node_ids=np.arange(2),
            edge_index=np.asarray([[0], [1]]),
            edge_weight=np.asarray([-1]),
            coordinates=np.zeros((2, 3)),
            region_ids=np.zeros(2),
            region_names=np.asarray(["x"]),
        )
