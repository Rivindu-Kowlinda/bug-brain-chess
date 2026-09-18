"""The browser's context geometry must stay finite, compact and source-attributed."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "frontend/public/anatomy"


def test_real_anatomy_assets_are_valid_and_checksummed():
    provenance = json.loads((ASSETS / "provenance.json").read_text())
    assert provenance["display_only"] is True
    assert provenance["license"] == "CC BY 4.0"
    for name in ("brain", "cord"):
        data = (ASSETS / f"{name}-shell.bin").read_bytes()
        count, triangles = struct.unpack_from("<II", data)
        assert count == provenance["meshes"][name]["vertices"]
        assert triangles == provenance["meshes"][name]["triangles"]
        assert len(data) == 8 + count * 12 + triangles * 12
        assert len(data) < 2_000_000
        assert hashlib.sha256(data).hexdigest() == provenance["meshes"][name]["sha256"]
        vertices = np.frombuffer(data, dtype="<f4", count=count * 3, offset=8)
        indices = np.frombuffer(data, dtype="<u4", offset=8 + count * 12)
        assert np.isfinite(vertices).all()
        assert indices.max() < count


def test_context_points_are_separate_from_the_neural_runtime():
    provenance = json.loads((ASSETS / "provenance.json").read_text())
    for name in ("brain", "cord"):
        data = np.frombuffer((ASSETS / f"{name}-somas.bin").read_bytes(), dtype="<f4")
        assert len(data) == provenance[f"{name}_context"]["shown"] * 3
        assert np.isfinite(data).all()
        assert provenance[f"{name}_context"]["shown"] < provenance[f"{name}_context"]["eligible"]
