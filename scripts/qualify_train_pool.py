#!/usr/bin/env python3
"""Run offline nop=0 and oracle=1 qualification on prefetched train_pool tasks (0 CU)."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from qwen4_looped_pi.colab_ledger import atomic_json
from qwen4_looped_pi.data_pipeline import PROTOCOL, ROOT, qualify_task_podman


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--receipts", default="results/qualified_train_receipts.json")
    args = ap.parse_args()

    proto = json.loads(Path(PROTOCOL).read_text())
    task_ids = proto["train_pool"][: args.count]
    receipts_path = Path(args.receipts)
    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(receipts_path.read_text()) if receipts_path.is_file() else {}

    print(f"[qualify] Qualifying {len(task_ids)} train_pool tasks (already done: {len(existing)})...", flush=True)

    def run_one(idx: int, tid: str) -> tuple[str, dict]:
        if tid in existing and "admitted" in existing[tid]:
            return tid, existing[tid]
        try:
            rec = qualify_task_podman(
                tid,
                receipts=receipts_path,
                protocol=PROTOCOL,
                parquet_dir=ROOT / "data/swe_rebench_v21/data",
            )
            return tid, rec
        except Exception as exc:
            return tid, {"task_id": tid, "admitted": False, "error": str(exc)}

    results = dict(existing)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, i, tid) for i, tid in enumerate(task_ids)]
        for fut in as_completed(futs):
            tid, rec = fut.result()
            results[tid] = rec
            print(f"  [qualify] {tid}: admitted={rec.get('admitted')} err={rec.get('error', '')[:80]}", flush=True)

    admitted = sum(1 for v in results.values() if isinstance(v, dict) and v.get("admitted") is True)
    print(f"[qualify] COMPLETE: {admitted}/{len(task_ids)} admitted", flush=True)


if __name__ == "__main__":
    main()
