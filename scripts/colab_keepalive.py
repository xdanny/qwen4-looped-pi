#!/usr/bin/env python3
"""Keep a Colab Jupyter kernel active while background vLLM/training runs."""

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="qwen4-gpu")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--max-minutes", type=int, default=180)
    args = ap.parse_args()

    t0 = time.monotonic()
    while (time.monotonic() - t0) < args.max_minutes * 60:
        code = (
            "import subprocess, time; "
            "gpu=subprocess.check_output('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, text=True).strip(); "
            "print(f'[hb {time.strftime(\"%H:%M:%S\")}] {gpu}', flush=True)"
        )
        r = subprocess.run(["colab", "exec", "-s", args.session, "--timeout", "45"], input=code, text=True, capture_output=True)
        ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
        if r.returncode != 0:
            print(f"[{ts}] Keepalive FAILED rc={r.returncode}: {r.stderr.strip()[:200]}", flush=True)
            return 1
        print(f"[{ts}] {r.stdout.strip()}", flush=True)
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
