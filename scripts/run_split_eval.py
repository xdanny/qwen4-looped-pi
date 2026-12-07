#!/usr/bin/env python3
"""Run a baseline or candidate arm over a preregistered split using our live vLLM server."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from qwen4_looped_pi.colab_ledger import atomic_json, query_colab_usage
from qwen4_looped_pi.data_pipeline import PROTOCOL, ROOT, materialize_external
from qwen4_looped_pi.eval_runner import _roster
from qwen4_looped_pi.pi_pier_agent import EpisodeBudget, PiDeepSWEHarness, TaskSpec


def load_spec(row: dict, external_cache: Path) -> TaskSpec:
    if row.get("source") == "deepswe" or (ROOT / "refs/deep-swe/tasks" / row["task_id"]).is_dir():
        return TaskSpec.load(ROOT / "refs/deep-swe/tasks" / row["task_id"])
    tdir = external_cache / row["task_id"]
    if not (tdir / "task.toml").is_file():
        materialize_external(row["task_id"], tdir)
    return TaskSpec.load(tdir, base_commit=row["base_commit"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["external_dev_8", "external_dev_24", "external_gate_16", "deepswe_panel_24", "deepswe_113"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--policy", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    proto = json.loads(Path(PROTOCOL).read_text())
    roster = _roster(proto, args.split)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_cache = ROOT / "jobs/external_cache"
    ext_cache.mkdir(parents=True, exist_ok=True)

    budget = EpisodeBudget.for_effort(args.effort)
    harness = PiDeepSWEHarness(upstream=args.upstream, model=args.model, api_key=args.api_key)
    policy = args.policy or args.model

    usage_start = query_colab_usage()
    t0 = time.monotonic()
    print(f"[eval] split={args.split} ({len(roster)} tasks) arm={args.arm} effort={args.effort} workers={args.workers} start_bal={usage_start.balance}", flush=True)

    results = {}

    def run_one(idx: int, row: dict) -> tuple[str, dict]:
        tid = row["task_id"]
        t_out = out_dir / tid
        res_file = t_out / "result.json"
        if res_file.is_file():
            r = json.loads(res_file.read_text())
            if r.get("classification") != "transport_error":
                print(f"  [cached {idx+1}/{len(roster)}] {tid}: reward={r.get('reward')} cls={r.get('classification')}", flush=True)
                return tid, r
            # Single clean retry on transport_error
            t_out = out_dir / f"{tid}__retry1"
        elif t_out.exists():
            import shutil
            shutil.rmtree(t_out)
        if t_out.exists():
            import shutil
            shutil.rmtree(t_out)
        spec = load_spec(row, ext_cache)
        t_s = time.monotonic()
        try:
            r = harness.run(spec, t_out, effort=args.effort, budget=budget, seed=args.seed, policy=policy)
        except Exception as exc:
            r = dict(task_id=tid, reward=None, classification="transport_error", detail=str(exc), wall_seconds=time.monotonic() - t_s)
            t_out.mkdir(parents=True, exist_ok=True)
            atomic_json(t_out / "result.json", r)
        if t_out.name.endswith("__retry1"):
            atomic_json(out_dir / tid / "result.json", r)
        print(
            f"  [{idx+1}/{len(roster)}] {tid} ({row['language']}): reward={r.get('reward')} cls={r.get('classification')} "
            f"turns={r.get('turns')} out_tok={r.get('output_tokens')} wall={r.get('wall_seconds', 0):.1f}s",
            flush=True,
        )
        return tid, r

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, i, row) for i, row in enumerate(roster)]
        for fut in as_completed(futs):
            tid, r = fut.result()
            results[tid] = r

    usage_end = query_colab_usage()
    wall = time.monotonic() - t0
    cu_spent = float(usage_start.balance - usage_end.balance)
    solves = sum(1 for r in results.values() if r.get("reward") == 1)
    graded = sum(1 for r in results.values() if r.get("reward") in (0, 1))
    cls_counts = {}
    for r in results.values():
        c = r.get("classification", "unknown")
        cls_counts[c] = cls_counts.get(c, 0) + 1

    summary = {
        "split": args.split,
        "arm": args.arm,
        "model": args.model,
        "policy": policy,
        "effort": args.effort,
        "n_tasks": len(roster),
        "graded": graded,
        "solves": solves,
        "solve_rate_pct": round(100.0 * solves / len(roster), 2),
        "classifications": cls_counts,
        "wall_seconds": round(wall, 1),
        "cu_start": float(usage_start.balance),
        "cu_end": float(usage_end.balance),
        "cu_spent": round(cu_spent, 3),
        "cu_per_task": round(cu_spent / max(1, len(roster)), 4),
        "mean_output_tokens": round(sum(r.get("output_tokens", 0) or 0 for r in results.values()) / max(1, len(results)), 1),
        "mean_turns": round(sum(r.get("turns", 0) or 0 for r in results.values()) / max(1, len(results)), 1),
        "tasks": results,
    }
    atomic_json(out_dir / "summary.json", summary)
    print(f"\n=== SUMMARY {args.split} / {args.arm} ({args.effort}) ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
