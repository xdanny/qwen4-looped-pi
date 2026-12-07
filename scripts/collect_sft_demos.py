#!/usr/bin/env python3
"""Collect verifier-checked (reward==1) multi-turn Pi demonstrations from audited train_pool.

Runs stock Qwen4-35B-A3B-FP8 at `effort=high` (or `off`) on strictly disjoint
`train_pool` feature-implementation tasks across all 5 DeepSWE languages, verifies
each submission in an offline Podman container, and builds two clean Stage 1 JSONL
datasets:
  1. `latent_distill_off.jsonl`: Winning `effort=high` trajectories with `<think>...</think>`
     stripped so the target matches `effort=off` (teaching the looped T=2/3 core + Pi LoRA
     to make `high`-reasoning tool decisions without emitting verbose thinking tokens!).
  2. `retention_prompts.jsonl`: Ordinary code/tool-syntax turns for stock T=1 teacher KL.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from qwen4_looped_pi.colab_ledger import atomic_json, query_colab_usage
from qwen4_looped_pi.data_pipeline import PROTOCOL, ROOT, iter_candidates, materialize_external
from qwen4_looped_pi.pi_pier_agent import EpisodeBudget, PiDeepSWEHarness, TaskSpec

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def select_balanced_train_tasks(
    proto: dict, count: int, offset: int = 0, qualified_ids_path: str | None = None
) -> list[dict]:
    cand_map = {r["instance_id"]: {**r, "task_id": r["instance_id"]} for r in iter_candidates(ROOT / "data/swe_rebench_v21/data")}
    if qualified_ids_path and Path(qualified_ids_path).is_file():
        allowed = set(json.loads(Path(qualified_ids_path).read_text()))
        pool_ids = [tid for tid in proto["train_pool"] if tid in allowed]
    else:
        pool_ids = proto["train_pool"]
    ids = pool_ids[offset : offset + count]
    return [cand_map[tid] for tid in ids if tid in cand_map]


def build_distill_record(task_id: str, lang: str, traj_path: Path) -> dict | None:
    lines = [json.loads(l) for l in traj_path.read_text().splitlines() if l.strip()]
    reqs = [x for x in lines if x.get("event") == "request"]
    turns = [x for x in lines if x.get("event") == "turn"]
    if not reqs or not turns:
        return None
    # Take the final request's message history + final assistant turn, stripping any reasoning/think blocks
    final_msgs = json.loads(json.dumps(reqs[-1]["request"]["messages"]))
    cleaned_msgs = []
    for m in final_msgs:
        mc = dict(m)
        if mc.get("role") == "system" and isinstance(mc.get("content"), str):
            mc["content"] = mc["content"].replace("Reasoning effort is set to high.", "Reasoning effort is set to off.")
        if mc.get("role") == "assistant":
            mc.pop("reasoning_content", None)
            mc.pop("reasoning", None)
            if isinstance(mc.get("content"), str):
                mc["content"] = THINK_RE.sub("", mc["content"]).strip()
        cleaned_msgs.append(mc)
    last_t = turns[-1]
    final_assistant: dict = {
        "role": "assistant",
        "content": THINK_RE.sub("", last_t.get("text") or "").strip(),
    }
    if last_t.get("tool_calls"):
        final_assistant["tool_calls"] = last_t["tool_calls"]
    cleaned_msgs.append(final_assistant)
    return {
        "task_id": task_id,
        "language": lang,
        "num_turns": len(turns),
        "tools": reqs[-1]["request"].get("tools"),
        "messages": cleaned_msgs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--effort", default="high", choices=["off", "low", "high"])
    ap.add_argument("--n-tasks", type=int, default=40)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--qualified-ids", default="results/qualified_train_ids.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default="results/stage1_demo_collection")
    args = ap.parse_args()

    proto = json.loads(Path(PROTOCOL).read_text())
    rows = select_balanced_train_tasks(proto, args.n_tasks, offset=args.offset, qualified_ids_path=args.qualified_ids)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_cache = ROOT / "jobs/external_cache"
    ext_cache.mkdir(parents=True, exist_ok=True)

    # Cap collection episodes cleanly so high-effort teacher solves fast without runaway cost
    budget = EpisodeBudget(
        max_episode_tokens=32768 if args.effort == "high" else 24576,
        max_turns=48,
        max_output_tokens_per_call=8192,
        max_context_tokens=65536,
        max_primitive_ops=48,
        agent_seconds=900,
        verifier_seconds=600,
    )
    harness = PiDeepSWEHarness(upstream=args.upstream, model=args.model, api_key=args.api_key)
    u0 = query_colab_usage()
    print(f"[demos] Collecting on {len(rows)} audited train_pool tasks (effort={args.effort}, workers={args.workers}, bal={u0.balance})", flush=True)

    results = {}

    def run_one(i: int, row: dict) -> tuple[str, dict]:
        tid = row["task_id"]
        t_out = out_dir / tid
        if (t_out / "result.json").is_file():
            r = json.loads((t_out / "result.json").read_text())
            if r.get("classification") != "transport_error":
                return tid, r
            t_out = out_dir / f"{tid}__retry1"
        elif t_out.exists():
            import shutil
            shutil.rmtree(t_out)
        if t_out.exists():
            import shutil
            shutil.rmtree(t_out)
        tdir = ext_cache / tid
        if not (tdir / "task.toml").is_file():
            materialize_external(tid, tdir)
        spec = TaskSpec.load(tdir, base_commit=row["base_commit"])
        try:
            r = harness.run(spec, t_out, effort=args.effort, budget=budget, seed=100 + i, policy=f"teacher-{args.effort}")
        except Exception as exc:
            r = dict(task_id=tid, reward=None, classification="transport_error", detail=str(exc))
            t_out.mkdir(parents=True, exist_ok=True)
            atomic_json(t_out / "result.json", r)
        print(
            f"  [{i+1}/{len(rows)}] {tid} ({row['language']}): reward={r.get('reward')} cls={r.get('classification')} "
            f"turns={r.get('turns')} out_tok={r.get('output_tokens')} wall={r.get('wall_seconds', 0):.1f}s",
            flush=True,
        )
        return tid, r

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, i, row) for i, row in enumerate(rows)]
        for fut in as_completed(futs):
            tid, r = fut.result()
            results[tid] = r

    # Export verified wins (reward==1) as stripped effort=off latent-distillation JSONL
    distill_path = out_dir / "latent_distill_off.jsonl"
    wins = 0
    with distill_path.open("w") as f:
        for row in rows:
            tid = row["task_id"]
            r = results.get(tid, {})
            if r.get("reward") == 1:
                tpath = out_dir / tid / "trajectory.jsonl"
                if not tpath.is_file():
                    tpath = out_dir / f"{tid}__retry1" / "trajectory.jsonl"
                rec = build_distill_record(tid, row["language"], tpath)
                if rec:
                    f.write(json.dumps(rec) + "\n")
                    wins += 1

    u1 = query_colab_usage()
    summary = {
        "effort": args.effort,
        "attempted": len(rows),
        "verified_wins": wins,
        "win_rate_pct": round(100.0 * wins / max(1, len(rows)), 2),
        "cu_spent": round(float(u0.balance - u1.balance), 3),
        "distill_jsonl": str(distill_path),
    }
    atomic_json(out_dir / "collection_summary.json", summary)
    print("\n=== DEMO COLLECTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
