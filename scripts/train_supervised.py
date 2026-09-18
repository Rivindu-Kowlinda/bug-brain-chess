#!/usr/bin/env python3
"""Train Bug Brain interfaces from PGN moves or offline Stockfish labels."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from connectome import degree_preserving_rewire  # noqa: E402
from connectome.loader import load_connectome  # noqa: E402
from evaluation.scientific import generic_recurrent_control  # noqa: E402
from policy import FlyAgent  # noqa: E402
from training.supervised_bootstrap import (  # noqa: E402
    SupervisedBootstrapTrainer,
    apply_stockfish_labels,
    load_pgn_samples,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Supervised policy/value bootstrapping with a frozen recurrent topology. "
            "Use identical arguments for controlled topology arms."
        )
    )
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--connectome", type=Path)
    parser.add_argument(
        "--topology",
        choices=(
            "male_cns",
            "degree_preserving_rewire",
            "generic_recurrent",
            "conventional_feed_forward",
        ),
        default="male_cns",
    )
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--synthetic-nodes", type=int, default=256)
    parser.add_argument("--max-positions", type=int, default=2_000)
    parser.add_argument("--max-games", type=int)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--value-weight", type=float, default=0.35)
    parser.add_argument("--recurrent-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7_202_026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--stockfish-labels",
        action="store_true",
        help="Replace played-move/result labels with offline Stockfish move/value labels.",
    )
    parser.add_argument("--stockfish", type=Path)
    parser.add_argument("--stockfish-nodes", type=int, default=8_000)
    parser.add_argument("--rewire-swaps-per-edge", type=float, default=1.0)
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--print-json", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source_graph = load_connectome(
        args.connectome,
        allow_synthetic=args.allow_synthetic,
        synthetic_nodes=args.synthetic_nodes,
        seed=args.seed,
    )
    if args.topology == "degree_preserving_rewire":
        graph = degree_preserving_rewire(
            source_graph,
            swaps_per_edge=args.rewire_swaps_per_edge,
            seed=args.seed + 101,
        )
    elif args.topology == "generic_recurrent":
        graph = generic_recurrent_control(source_graph, seed=args.seed + 202)
    else:
        graph = source_graph
    state_mode = "feed_forward" if args.topology == "conventional_feed_forward" else "connectome"
    samples, dataset_summary = load_pgn_samples(
        args.pgn,
        max_positions=args.max_positions,
        max_games=args.max_games,
        seed=args.seed,
    )
    label_provenance: dict[str, object] = {
        "kind": "pgn_played_move_and_game_result",
        "pgn_path": str(args.pgn.expanduser().resolve()),
        "dataset_summary": dataset_summary.as_dict(),
    }
    if args.stockfish_labels:
        samples, teacher = apply_stockfish_labels(
            samples,
            path=args.stockfish,
            nodes=args.stockfish_nodes,
        )
        label_provenance = {
            **teacher,
            "source_pgn_path": str(args.pgn.expanduser().resolve()),
            "dataset_summary": dataset_summary.as_dict(),
        }
    agent = FlyAgent(
        graph,
        seed=args.seed,
        steps_per_move=args.recurrent_steps,
        search_depth=1,
        policy_mix=1.0,
        search_mix=0.0,
        device=args.device,
    )
    trainer = SupervisedBootstrapTrainer(
        agent,
        learning_rate=args.learning_rate,
        value_weight=args.value_weight,
        seed=args.seed,
        state_mode=state_mode,
    )
    training_report = trainer.fit(
        samples,
        epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        label_provenance=label_provenance,
        run_name=f"{args.topology}-supervised",
    )
    created_at = datetime.now(UTC)
    report = {
        "schema_version": 1,
        "created_at": created_at.isoformat(),
        "protocol": "fixed-topology-supervised-bootstrap",
        "seed": args.seed,
        "topology_arm": args.topology,
        "source_graph": source_graph.summary(),
        "effective_graph": graph.summary(),
        "dataset": dataset_summary.as_dict(),
        "optimization_budget": {
            "epochs": args.epochs,
            "retained_positions": len(samples),
            "optimizer_steps": len(samples) * args.epochs,
            "learning_rate": args.learning_rate,
            "value_weight": args.value_weight,
            "recurrent_steps": args.recurrent_steps,
            "state_mode": state_mode,
        },
        "training": training_report.as_dict(),
    }
    output = (
        args.output.expanduser().resolve()
        if args.output
        else PROJECT_ROOT
        / "recordings"
        / "experiments"
        / f"training-{args.topology}-{created_at.strftime('%Y%m%dT%H%M%SZ')}.json"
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
                    "checkpoint": training_report.checkpoint,
                    "topology": args.topology,
                    "samples": training_report.samples,
                    "optimizer_steps": training_report.optimizer_steps,
                    "before": training_report.before,
                    "after": training_report.after,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
