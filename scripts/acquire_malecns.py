#!/usr/bin/env python3
"""Download and checksum the public MaleCNS v1.0 flat-connectome inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "connectome" / "dataset_manifest.json"
RAW = ROOT / "connectome" / "data" / "raw"


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, spec: dict[str, object], force: bool) -> None:
    target = RAW / str(spec["filename"])
    expected_hash = str(spec["sha256"])
    expected_bytes = int(spec["bytes"])
    if target.exists() and not force:
        if target.stat().st_size == expected_bytes and sha256(target) == expected_hash:
            print(f"verified {name}: {target.name}")
            return
        raise RuntimeError(f"Existing {target} does not match the v1.0 manifest; use --force.")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")

    print(f"downloading {name} from {spec['url']}")
    # GCS supports byte ranges. Resume partial transfers and retry because large
    # public objects can occasionally close a standard-library HTTPS stream.
    for attempt in range(1, 9):
        received = temporary.stat().st_size if temporary.exists() else 0
        headers = {"User-Agent": "bugbrain-chess/0.1"}
        if received:
            headers["Range"] = f"bytes={received}-"
        request = urllib.request.Request(str(spec["url"]), headers=headers)  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=90) as response:  # noqa: S310
                if received and response.status != 206:
                    temporary.unlink(missing_ok=True)
                    received = 0
                    mode = "wb"
                else:
                    mode = "ab" if received else "wb"
                with temporary.open(mode) as stream:
                    while chunk := response.read(8 * 1024 * 1024):
                        stream.write(chunk)
                        received += len(chunk)
                        percent = min(100.0, received / expected_bytes * 100)
                        print(
                            f"\r{name}: {percent:5.1f}% "
                            f"({received / 1e6:.1f}/{expected_bytes / 1e6:.1f} MB)",
                            end="",
                        )
            if temporary.stat().st_size == expected_bytes:
                break
            raise OSError(f"transfer stopped at {temporary.stat().st_size} bytes")
        except (OSError, TimeoutError) as error:
            if attempt == 8:
                raise RuntimeError(f"Download failed after {attempt} attempts: {error}") from error
            print(f"\nretrying {name} ({attempt}/8): {error}")
            time.sleep(min(2**attempt, 20))
    print()
    if temporary.stat().st_size != expected_bytes:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Byte count mismatch for {name}")
    actual = sha256(temporary)
    if actual != expected_hash:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {name}: {actual}")
    temporary.replace(target)
    print(f"verified {name}: sha256={actual}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace existing files")
    parser.add_argument("--without-weights", action="store_true", help="only fetch metadata tables")
    parser.add_argument("--verify-only", action="store_true", help="never access the network")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    selected = ["annotations", "neurotransmitters"]
    if not args.without_weights:
        selected.append("weights")
    for name in selected:
        spec = manifest["files"][name]
        target = RAW / spec["filename"]
        if args.verify_only:
            valid = (
                target.exists()
                and target.stat().st_size == spec["bytes"]
                and sha256(target) == spec["sha256"]
            )
            if not valid:
                print(f"invalid or missing: {target}", file=sys.stderr)
                return 1
            print(f"verified {name}: {target.name}")
        else:
            download(name, spec, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
