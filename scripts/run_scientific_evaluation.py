#!/usr/bin/env python3
"""Run the controlled Bug Brain topology comparison and persist JSON results."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from connectome.loader import load_connectome  # noqa: E402
from evaluation.scientific import ExperimentBudget, run_scientific_comparison  # noqa: E402


def _checkpoint(value: str) -> tuple[str, Path]:
    try:
        name, raw_path = value.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("checkpoint must be VARIANT=PATH") from exc
    allowed = {
        "male_cns",
        "degree_preserving_rewire",
        "generic_recurrent",
        "conventional_feed_forward",
    }
    if name not in allowed:
        raise argparse.ArgumentTypeError(f"checkpoint variant must be one of {sorted(allowed)}")
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise argparse.ArgumentTypeError(f"checkpoint not found: {path}")
    return name, path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare MaleCNS, degree-preserving rewire, generic recurrent, "
            "feed-forward and search controls under matched budgets."
        )
    )
    parser.add_argument("--connectome", type=Path)
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicitly allow the labeled development graph if MaleCNS data is unavailable.",
    )
    parser.add_argument("--synthetic-nodes", type=int, default=256)
    parser.add_argument("--positions", type=int, default=16)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=100)
    parser.add_argument("--recurrent-steps", type=int, default=12)
    parser.add_argument("--search-depth", type=int, default=2)
    parser.add_argument("--move-time-ms", type=float, default=1_000.0)
    parser.add_argument("--stockfish-nodes", type=int, default=8_000)
    parser.add_argument("--stockfish", type=Path, help="Optional explicit Stockfish binary.")
    parser.add_argument(
        "--no-stockfish",
        action="store_true",
        help="Skip engine judging; engine-dependent fields will be null.",
    )
    parser.add_argument("--blunder-threshold-cp", type=float, default=100.0)
    parser.add_argument("--rewire-swaps-per-edge", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7_202_026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        type=_checkpoint,
        metavar="VARIANT=PATH",
        help="Load an interface checkpoint for one arm; repeat as needed.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--print-json", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    graph = load_connectome(
        args.connectome,
        allow_synthetic=args.allow_synthetic,
        synthetic_nodes=args.synthetic_nodes,
        seed=args.seed,
    )
    budget = ExperimentBudget(
        seed=args.seed,
        positions=args.positions,
        games=args.games,
        max_plies=args.max_plies,
        recurrent_steps=args.recurrent_steps,
        search_depth=args.search_depth,
        move_time_ms=args.move_time_ms,
        stockfish_nodes=args.stockfish_nodes,
        blunder_threshold_cp=args.blunder_threshold_cp,
    )
    report = run_scientific_comparison(
        graph,
        budget=budget,
        checkpoints=dict(args.checkpoint),
        stockfish_path=args.stockfish,
        use_stockfish=not args.no_stockfish,
        device=args.device,
        swaps_per_edge=args.rewire_swaps_per_edge,
    )
    created_at = datetime.now(UTC)
    report["created_at"] = created_at.isoformat()
    output = (
        args.output.expanduser().resolve()
        if args.output
        else PROJECT_ROOT
        / "recordings"
        / "experiments"
        / f"scientific-{created_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.print_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            json.dumps(
                {
                    "report": str(output),
                    "source_dataset": graph.dataset_id,
                    "biological_source": not graph.is_synthetic,
                    "stockfish_reference": report["stockfish_reference"]["available"],
                    "variants": list(report["results"]),
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
