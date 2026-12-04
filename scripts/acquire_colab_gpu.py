#!/usr/bin/env python3
"""Politely probe Colab for a high-performance GPU (G4 -> H100 -> A100-80GB).

Exits 0 immediately once one session is acquired and probed, keeping the session
alive under `--session-name` so the orchestrator can start Phase 0 right away.
Never creates a second session if one already exists.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone


CANDIDATES = [
    ("G4", ["--gpu", "G4"]),
    ("H100", ["--gpu", "H100"]),
    ("A100-hm", ["--gpu", "A100", "--high-mem"]),
]


def run(cmd: list[str], env_extra: dict[str, str] | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%SZ")


def check_balance() -> tuple[float, int]:
    r = run(["colab", "usage"], timeout=30)
    bal = -1.0
    active = 0
    for line in r.stdout.splitlines():
        if "Current balance:" in line:
            try:
                bal = float(line.split(":")[1].strip().split()[0])
            except Exception:
                pass
        if "Active assignments:" in line:
            try:
                active = int(line.split(":")[1].strip())
            except Exception:
                pass
    return bal, active


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="qwen4-gpu")
    ap.add_argument("--max-rounds", type=int, default=60)
    ap.add_argument("--round-sleep", type=int, default=20)
    ap.add_argument("--min-balance", type=float, default=133.05)
    ap.add_argument("--probe-script", default="scripts/colab_env_probe.py")
    ap.add_argument("--phase", default="phase0_hw_vllm_parity_probe")
    ap.add_argument("--upper-rate", type=float, default=15.0)
    ap.add_argument("--next-batch-hours", type=float, default=0.5)
    ap.add_argument("--shutdown-lag-hours", type=float, default=0.1)
    ap.add_argument("--ledger", default="configs/budget_ledger.json")
    args = ap.parse_args()

    sys.path.insert(0, str(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")))
    from qwen4_looped_pi.colab_ledger import ColabLedger
    ledger = ColabLedger(args.ledger)

    bal, active = check_balance()
    print(f"[{now()}] Starting GPU probe: balance={bal:.2f} CU, active={active}", flush=True)
    if bal > 0 and bal < args.min_balance:
        print(f"[{now()}] ABORT: balance {bal:.2f} < floor {args.min_balance:.2f}", flush=True)
        return 2
    if active > 0:
        print(f"[{now()}] Existing active assignment detected; checking sessions...", flush=True)
        print(run(["colab", "sessions"], timeout=30).stdout, flush=True)
        return 0

    reservation = ledger.begin_session(
        args.phase,
        upper_rate=args.upper_rate,
        next_batch_hours=args.next_batch_hours,
        shutdown_lag_hours=args.shutdown_lag_hours,
        policy=f"acquire:{args.session}",
    )
    print(f"[{now()}] Ledger reserved phase={args.phase} id={reservation['id']}", flush=True)

    for rnd in range(1, args.max_rounds + 1):
        for label, flags in CANDIDATES:
            print(f"[{now()}] Round {rnd}/{args.max_rounds}: trying {label}...", flush=True)
            res = run(
                ["colab", "new", "-s", args.session, *flags],
                env_extra={"COLAB_CLI_ASSIGN_RETRIES": "0"},
                timeout=90,
            )
            if res.returncode == 0:
                print(f"[{now()}] ACQUIRED {label} as session '{args.session}'!", flush=True)
                print(res.stdout, flush=True)
                u = run(["colab", "usage"], timeout=30)
                print("=== USAGE ===\n" + u.stdout.strip(), flush=True)
                if os.path.exists(args.probe_script):
                    p = run(["colab", "exec", "-s", args.session, "-f", args.probe_script], timeout=120)
                    print("=== PROBE ===\n" + p.stdout.strip(), flush=True)
                    if p.stderr.strip():
                        print("=== PROBE STDERR ===\n" + p.stderr.strip(), flush=True)
                return 0
            err_tail = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["unknown"]
            print(f"[{now()}]   {label} unavailable: {err_tail[0]}", flush=True)
        time.sleep(args.round_sleep)

    ledger.end_session(reservation["id"], note="exhausted GPU probe without assignment")
    print(f"[{now()}] Exhausted {args.max_rounds} rounds without GPU assignment.", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
