#!/usr/bin/env python3
"""Build a small, reproducible display atlas from real MaleCNS geometry.

No context point or shell vertex participates in the neural simulation. Meshes
are vertex-cluster decimated; coordinates stay in native 8 nm voxel units.
"""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "connectome/data/raw"
OUT = ROOT / "frontend/public/anatomy"
BASE = "https://storage.googleapis.com/flyem-male-cns/rois"
SOURCES = {
    "brain": f"{BASE}/brain-shell-v2.2/mesh/brain-shell.ngmesh",
    "cord": f"{BASE}/vnc-shell-v2/mesh/vnc-shell.ngmesh",
}
SOURCE_HASHES = {
    "brain": "2384cb173dd5aa928f29b372a6f9f478f8b5b8dfcd4dc863face6e8e7b98e55e",
    "cord": "53cc7f8802e8abbc5b41c105a56f7d5c4a5782462536f8efdf80afaa3f44131c",
}
CORD_CLASSES = {
    "ascending_neuron", "efferent_ascending", "sensory_ascending",
    "vnc_intrinsic", "vnc_motor", "vnc_sensory", "vnc_efferent", "vnc_endocrine", "vnc_tbc",
}


def decimate_mesh(data: bytes, cell_nm: float = 4800) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic spatial vertex clustering, never synthetic shape fitting."""
    count = struct.unpack_from("<I", data)[0]
    vertices = np.frombuffer(data, dtype="<f4", count=count * 3, offset=4).reshape(-1, 3)
    faces = np.frombuffer(data, dtype="<u4", offset=4 + count * 12).reshape(-1, 3)
    if faces.max() >= count or not np.isfinite(vertices).all():
        raise ValueError("Invalid upstream mesh")
    _, inverse = np.unique(np.floor(vertices / cell_nm).astype(np.int32), axis=0,
                           return_inverse=True)
    sizes = np.bincount(inverse)
    compact = np.column_stack([
        np.bincount(inverse, weights=vertices[:, axis]) / sizes for axis in range(3)
    ])
    triangles = inverse[faces]
    keep = ((triangles[:, 0] != triangles[:, 1]) & (triangles[:, 0] != triangles[:, 2])
            & (triangles[:, 1] != triangles[:, 2]))
    triangles = triangles[keep]
    # Deduplicate independent of winding while retaining the source orientation.
    _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    return (compact / 8).astype("<f4"), triangles[np.sort(first)].astype("<u4")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = {
        "dataset": "male-cns:v1.0", "license": "CC BY 4.0",
        "credit": "FlyEM / HHMI Janelia and MaleCNS collaborators",
        "source_page": "https://male-cns.janelia.org/download/",
        "coordinate_units": "native 8 nm voxels",
        "display_only": True,
        "decimation": "4800 nm spatial vertex clustering; no invented anatomy",
        "meshes": {},
    }
    for name, url in SOURCES.items():
        cached = RAW / f"{name}-shell.ngmesh"
        if not cached.exists():
            print(f"Downloading {name} shell", flush=True)
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
                cached.write_bytes(response.read())
        data = cached.read_bytes()
        if hashlib.sha256(data).hexdigest() != SOURCE_HASHES[name]:
            raise ValueError(f"{name} shell checksum mismatch; refusing stale/partial data")
        vertices, faces = decimate_mesh(data)
        output = OUT / f"{name}-shell.bin"
        output.write_bytes(struct.pack("<II", len(vertices), len(faces))
                           + vertices.tobytes() + faces.tobytes())
        provenance["meshes"][name] = {
            "source": url, "source_sha256": hashlib.sha256(data).hexdigest(),
            "vertices": len(vertices), "triangles": len(faces),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }
        print(f"{name}: {len(vertices):,} vertices, {len(faces):,} triangles", flush=True)

    annotation_path = RAW / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    manifest = json.loads((ROOT / "connectome/dataset_manifest.json").read_text())
    annotation_hash = hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    if annotation_hash != manifest["files"]["annotations"]["sha256"]:
        raise ValueError("Annotation source checksum mismatch")
    annotations = feather.read_table(annotation_path).to_pandas()
    valid = annotations[(annotations.status == "Traced") & annotations.somaLocation.notna()
                        & annotations.superclass.notna()].drop_duplicates("bodyId")
    cord_mask = valid.superclass.isin(CORD_CLASSES)
    for name, selection, limit in [("brain", valid[~cord_mask], 28000),
                                    ("cord", valid[cord_mask], 6000)]:
        selection = selection.sort_values("bodyId")
        # Spatially unbiased, fixed-seed subsampling; only authentic soma points.
        rng = np.random.default_rng(20260915)
        take = np.sort(rng.choice(len(selection), min(limit, len(selection)), replace=False))
        points = np.stack(selection.iloc[take].somaLocation).astype("<f4")
        (OUT / f"{name}-somas.bin").write_bytes(points.tobytes())
        provenance[f"{name}_context"] = {"eligible": len(selection), "shown": len(points)}
    provenance["annotations_sha256"] = hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
