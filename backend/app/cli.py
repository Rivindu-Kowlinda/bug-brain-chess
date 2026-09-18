from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Bug Brain Chess API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "Explicit graph-compatible policy checkpoint to load. Equivalent to "
            "BUGBRAIN_CHECKPOINT_PATH and never inferred from the checkpoint directory."
        ),
    )
    args = parser.parse_args()

    if args.checkpoint is not None:
        os.environ["BUGBRAIN_CHECKPOINT_PATH"] = str(args.checkpoint.expanduser().resolve())

    import uvicorn

    source_root = Path(__file__).resolve().parents[2]
    source_folders = (
        "backend",
        "brain",
        "policy",
        "encoding",
        "connectome",
        "training",
        "elo",
        "evaluation",
        "chess",
    )
    uvicorn.run(
        "backend.app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        reload_dirs=[str(source_root / name) for name in source_folders] if args.reload else None,
        reload_excludes=[".venv/*", "node_modules/*", "frontend/*", "tests/*"]
        if args.reload
        else None,
    )


if __name__ == "__main__":
    main()
