#!/usr/bin/env python3
"""Derive a documented, responsive runtime graph from the full MaleCNS v1.0 graph.

The source graph is never rewritten. Selection uses real traced neurons with real
soma coordinates, a 5-synapse reliability threshold, weighted-degree core nodes,
and explicit sensory/ascending/descending coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "connectome" / "data" / "raw"
DEFAULT_OUTPUT = ROOT / "connectome" / "data" / "processed" / "malecns_v1_runtime.npz"
ANNOTATIONS = RAW / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NEUROTRANSMITTERS = RAW / "body-neurotransmitters-male-cns-v1.0.feather"
WEIGHTS = RAW / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"


def index_of(sorted_ids: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positions = np.searchsorted(sorted_ids, values)
    inside = positions < len(sorted_ids)
    valid = np.zeros(len(values), dtype=bool)
    valid[inside] = sorted_ids[positions[inside]] == values[inside]
    return positions, valid


def scan_reliable_batches(path: Path, min_weight: int):
    reader = ipc.open_file(pa.memory_map(str(path)))
    for batch_index in range(reader.num_record_batches):
        batch = reader.get_batch(batch_index)
        weights = batch.column(batch.schema.get_field_index("weight")).to_numpy(
            zero_copy_only=False
        )
        # The official v1.0 table is weight-sorted. Keep a safe filter and only
        # stop after a complete batch is below threshold.
        if weights.max(initial=0) < min_weight:
            break
        keep = weights >= min_weight
        if not keep.any():
            continue
        yield (
            batch.column(batch.schema.get_field_index("body_pre")).to_numpy(zero_copy_only=False)[
                keep
            ],
            batch.column(batch.schema.get_field_index("body_post")).to_numpy(zero_copy_only=False)[
                keep
            ],
            weights[keep],
        )


def take_best(mask: np.ndarray, score: np.ndarray, count: int) -> np.ndarray:
    candidates = np.flatnonzero(mask)
    if len(candidates) <= count:
        return candidates
    local = np.argpartition(score[candidates], -count)[-count:]
    return candidates[local]


def transmitter_sign(name: object) -> float:
    value = str(name or "").strip().lower()
    if value in {"gaba", "glutamate"}:
        return -1.0
    if value == "acetylcholine":
        return 1.0
    if value in {"dopamine", "octopamine", "serotonin", "tyramine"}:
        return 0.35
    return 0.5


def build(node_count: int, min_weight: int, output: Path) -> dict[str, object]:
    started = time.perf_counter()
    annotations = feather.read_table(ANNOTATIONS).to_pandas()
    annotations = annotations[
        (annotations["status"] == "Traced")
        & annotations["somaLocation"].notna()
        & annotations["superclass"].notna()
    ].copy()
    annotations.sort_values("bodyId", inplace=True)
    annotations.drop_duplicates("bodyId", inplace=True)
    eligible_ids = annotations["bodyId"].to_numpy(np.int64, copy=True)
    degree = np.zeros(len(eligible_ids), dtype=np.float64)
    reliable_edges = 0

    for pre, post, weight in scan_reliable_batches(WEIGHTS, min_weight):
        log_weight = np.log1p(weight.astype(np.float64))
        pre_index, pre_valid = index_of(eligible_ids, pre)
        post_index, post_valid = index_of(eligible_ids, post)
        np.add.at(degree, pre_index[pre_valid], log_weight[pre_valid])
        np.add.at(degree, post_index[post_valid], log_weight[post_valid])
        reliable_edges += len(weight)

    superclass = annotations["superclass"].fillna("").astype(str).to_numpy()
    sensory = np.char.find(superclass.astype(str), "sensory") >= 0
    descending = (np.char.find(superclass.astype(str), "descending") >= 0) | (
        np.char.find(superclass.astype(str), "motor") >= 0
    )
    ascending = np.char.find(superclass.astype(str), "ascending") >= 0
    forced = np.unique(
        np.concatenate(
            [
                take_best(sensory, degree, min(640, node_count // 5)),
                take_best(descending, degree, min(640, node_count // 5)),
                take_best(ascending, degree, min(384, node_count // 10)),
            ]
        )
    )
    remaining_count = node_count - len(forced)
    available = np.ones(len(eligible_ids), dtype=bool)
    available[forced] = False
    fill = take_best(available, degree, remaining_count)
    selected_rows = np.unique(np.concatenate([forced, fill]))
    if len(selected_rows) < node_count:
        raise RuntimeError(f"Only selected {len(selected_rows)} of {node_count} requested nodes")
    # When groups overlap, trim only from the unforced degree-ranked tail.
    if len(selected_rows) > node_count:
        forced_set = set(forced.tolist())
        extras = sorted(
            (row for row in selected_rows if row not in forced_set),
            key=lambda row: degree[row],
            reverse=True,
        )
        selected_rows = np.array(list(forced) + extras[: node_count - len(forced)], dtype=np.int64)

    selected = annotations.iloc[selected_rows].copy()
    selected.sort_values("bodyId", inplace=True)
    node_ids = selected["bodyId"].to_numpy(np.int64, copy=True)
    edge_pre: list[np.ndarray] = []
    edge_post: list[np.ndarray] = []
    edge_magnitude: list[np.ndarray] = []
    for pre, post, weight in scan_reliable_batches(WEIGHTS, min_weight):
        pre_index, pre_valid = index_of(node_ids, pre)
        post_index, post_valid = index_of(node_ids, post)
        keep = pre_valid & post_valid & (pre != post)
        if keep.any():
            edge_pre.append(pre_index[keep].astype(np.int32))
            edge_post.append(post_index[keep].astype(np.int32))
            edge_magnitude.append(weight[keep].astype(np.float32))
    if not edge_pre:
        raise RuntimeError("No induced edges selected")
    pre_index = np.concatenate(edge_pre)
    post_index = np.concatenate(edge_post)
    magnitude = np.concatenate(edge_magnitude)

    nt = feather.read_table(NEUROTRANSMITTERS, columns=["body", "consensus_nt"]).to_pandas()
    nt.drop_duplicates("body", inplace=True)
    nt_map = dict(zip(nt["body"], nt["consensus_nt"], strict=False))
    transmitter = np.array(
        [str(nt_map.get(int(body), "unknown") or "unknown") for body in node_ids]
    )
    signs = np.array([transmitter_sign(value) for value in transmitter], dtype=np.float32)
    edge_sign = signs[pre_index]
    edge_signed_weight = np.log1p(magnitude) * edge_sign

    coords = np.vstack(
        selected["somaLocation"].map(lambda value: np.asarray(value, dtype=np.float32))
    )
    regions = np.array(
        [
            str(neuromere) if pd.notna(neuromere) else str(superclass_value)
            for neuromere, superclass_value in zip(
                selected["somaNeuromere"], selected["superclass"], strict=False
            )
        ]
    )
    selected_superclass = np.asarray(
        selected["superclass"].fillna("unassigned").astype(str).to_numpy(), dtype=str
    )
    # Peripheral sensory somata are outside the imaged CNS and therefore mostly
    # lack somaLocation. The engineered chess interface targets selected sensory
    # neurons where present plus anatomically intact ascending populations.
    input_mask = (np.char.find(selected_superclass.astype(str), "sensory") >= 0) | (
        np.char.find(selected_superclass.astype(str), "ascending") >= 0
    )
    output_mask = (np.char.find(selected_superclass.astype(str), "descending") >= 0) | (
        np.char.find(selected_superclass.astype(str), "motor") >= 0
    )

    source_checksums = json.loads((ROOT / "connectome" / "dataset_manifest.json").read_text())[
        "files"
    ]
    metadata = {
        "dataset": "male-cns:v1.0",
        "biological": True,
        "selection": "traced_soma_weighted_core_with_sensory_ascending_descending_coverage",
        "node_count": int(len(node_ids)),
        "edge_count": int(len(magnitude)),
        "source_edge_count": 151856684,
        "source_annotation_count": 211577,
        "eligible_traced_coordinate_neurons": int(len(eligible_ids)),
        "reliable_source_edges_scanned": int(reliable_edges),
        "minimum_synapse_weight": int(min_weight),
        "coordinate_space": "MaleCNS EM somaLocation, 8 nm voxel units",
        "input_interface_nodes": int(input_mask.sum()),
        "output_interface_nodes": int(output_mask.sum()),
        "edge_weight_field": "raw biological synapse count",
        "engineered_dynamics_weight": "sign(consensus neurotransmitter) * log1p(synapse_count)",
        "sign_mapping_engineered": {
            "gaba": -1.0,
            "glutamate": -1.0,
            "acetylcholine": 1.0,
            "monoamines": 0.35,
            "unknown": 0.5,
        },
        "annotations_sha256": source_checksums["annotations"]["sha256"],
        "neurotransmitters_sha256": source_checksums["neurotransmitters"]["sha256"],
        "weights_sha256": source_checksums["weights"]["sha256"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        node_ids=node_ids,
        edge_index=np.stack([pre_index, post_index]),
        edge_weight=magnitude,
        edge_magnitude=magnitude,
        edge_sign=edge_sign,
        edge_signed_weight=edge_signed_weight.astype(np.float32),
        coords=coords,
        regions=regions,
        superclass=selected_superclass,
        types=np.asarray(selected["type"].fillna("").astype(str).to_numpy(), dtype=str),
        instances=np.asarray(selected["instance"].fillna("").astype(str).to_numpy(), dtype=str),
        neurotransmitter=np.asarray(transmitter, dtype=str),
        input_mask=input_mask,
        output_mask=output_mask,
        metadata=np.array(json.dumps(metadata, sort_keys=True)),
    )
    metadata["output"] = str(output.relative_to(ROOT))
    metadata["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    metadata["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4096)
    parser.add_argument("--min-weight", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    for required in (ANNOTATIONS, NEUROTRANSMITTERS, WEIGHTS):
        if not required.exists():
            raise SystemExit(f"Missing {required}; run scripts/acquire_malecns.py")
    result = build(args.nodes, args.min_weight, args.output.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
