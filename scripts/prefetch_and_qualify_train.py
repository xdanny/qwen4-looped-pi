#!/usr/bin/env python3
"""Prefetch Podman images for external_dev_24 and balanced train_pool tasks on CPU (0 CU)."""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from qwen4_looped_pi.colab_ledger import atomic_json
from qwen4_looped_pi.data_pipeline import PROTOCOL, ROOT, iter_candidates, materialize_external
from qwen4_looped_pi.pi_pier_agent import TaskSpec


def pull_image(image: str) -> bool:
    if subprocess.run(["podman", "image", "exists", image], capture_output=True).returncode == 0:
        return True
    return subprocess.run(["podman", "pull", "-q", image], capture_output=True).returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-count", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    proto = json.loads(Path(PROTOCOL).read_text())
    ext_cache = ROOT / "jobs/external_cache"
    ext_cache.mkdir(parents=True, exist_ok=True)

    cand_map = {r["instance_id"]: {**r, "task_id": r["instance_id"]} for r in iter_candidates(ROOT / "data/swe_rebench_v21/data")}
    ext_rows = proto["external_dev_24"]
    train_ids = proto["train_pool"][: args.train_count]
    train_rows = [cand_map[tid] for tid in train_ids if tid in cand_map]

    print(f"[prefetch] Materializing + pulling {len(ext_rows)} external_dev_24 + {len(train_rows)} train_pool images...", flush=True)

    def prep_row(tag: str, row: dict) -> tuple[str, str, bool]:
        tid = row["task_id"]
        tdir = ext_cache / tid
        if not (tdir / "task.toml").is_file():
            materialize_external(tid, tdir, oracle=False)
        spec = TaskSpec.load(tdir, base_commit=row["base_commit"])
        ok = pull_image(spec.image)
        return tag, tid, ok

    jobs = [("ext", r) for r in ext_rows] + [("train", r) for r in train_rows]
    counts = {"ext_ok": 0, "train_ok": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(prep_row, tag, r) for tag, r in jobs]
        for fut in as_completed(futs):
            tag, tid, ok = fut.result()
            if ok:
                counts[f"{tag}_ok"] += 1
            print(f"  [{tag}] {tid}: pull={'ok' if ok else 'FAIL'}", flush=True)

    summary = {"ext_ready": counts["ext_ok"], "ext_total": len(ext_rows), "train_ready": counts["train_ok"], "train_total": len(train_rows)}
    atomic_json(ROOT / "results/prefetch_summary.json", summary)
    print(f"[prefetch] DONE: {summary}", flush=True)


if __name__ == "__main__":
    main()
