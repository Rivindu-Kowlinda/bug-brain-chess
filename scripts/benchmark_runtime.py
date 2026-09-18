#!/usr/bin/env python3
"""Profile real Bug Brain decisions and persist a reproducible JSON report."""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

import chess

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from connectome.loader import load_connectome  # noqa: E402
from policy import FlyAgent  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectome", type=Path)
    parser.add_argument("--decisions", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--search-depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7_202_026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    return parser


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summary(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "p95": percentile(values, 0.95),
        "minimum": min(values),
        "maximum": max(values),
    }


def peak_rss_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


def run_decisions(agent: FlyAgent, count: int) -> list[dict[str, Any]]:
    board = chess.Board()
    state = agent.initial_state()
    step = 0
    records: list[dict[str, Any]] = []
    for index in range(count):
        if board.is_game_over(claim_draw=True):
            board.reset()
            state = agent.initial_state()
            step = 0
        decision = agent.decide(board, state=state, step=step)
        records.append(
            {
                "index": index,
                "ply": board.ply(),
                "move": decision.move.uci(),
                "propagation_ms": decision.propagation_ms,
                "policy_ms": decision.policy_ms,
                "search_ms": decision.search_ms,
                "decision_ms": decision.decision_ms,
                "search_nodes": decision.search_nodes,
                "neural_steps": len(decision.trace.states),
                "exact_state_values": int(decision.next_state.numel()),
            }
        )
        board.push(decision.move)
        state = decision.next_state
        step = decision.next_step
    return records


def main() -> int:
    args = build_parser().parse_args()
    if args.decisions < 1 or args.warmup < 0:
        raise SystemExit("--decisions must be positive and --warmup cannot be negative")
    graph = load_connectome(args.connectome, allow_synthetic=False, seed=args.seed)
    agent = FlyAgent(
        graph,
        steps_per_move=args.steps,
        search_depth=args.search_depth,
        seed=args.seed,
        device=args.device,
    )
    if args.warmup:
        run_decisions(agent, args.warmup)
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    records = run_decisions(agent, args.decisions)
    wall_seconds = time.perf_counter() - wall_started
    cpu_seconds = time.process_time() - cpu_started
    fields = ("propagation_ms", "policy_ms", "search_ms", "decision_ms")
    created_at = datetime.now(UTC)
    report = {
        "schema_version": 1,
        "created_at": created_at.isoformat(),
        "protocol": "bugbrain-local-runtime-benchmark",
        "graph": {
            "dataset": graph.dataset_id,
            "biological": not graph.is_synthetic,
            "node_count": graph.node_count,
            "edge_count": graph.edge_count,
            "source_path": graph.source_path,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": str(agent.device),
            "torch_threads": torch.get_num_threads(),
            "decisions": args.decisions,
            "warmup_decisions": args.warmup,
            "recurrent_steps_per_decision": args.steps,
            "search_depth": args.search_depth,
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": cpu_seconds,
            "process_cpu_to_wall_ratio": cpu_seconds / wall_seconds if wall_seconds else None,
            "peak_rss_bytes": peak_rss_bytes(),
        },
        "timing_ms": {
            field: summary([float(record[field]) for record in records]) for field in fields
        },
        "decisions": records,
        "notes": [
            "CPU-to-wall ratio may exceed 1 when tensor kernels use multiple CPU threads.",
            "Browser FPS and HTTP/WebSocket payload sizes are separate presentation metrics.",
        ],
    }
    output = (
        args.output.expanduser().resolve()
        if args.output
        else PROJECT_ROOT
        / "recordings"
        / "experiments"
        / f"performance-{created_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(output),
                "graph": report["graph"],
                "runtime": report["runtime"],
                "timing_ms": report["timing_ms"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
