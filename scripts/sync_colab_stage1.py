#!/usr/bin/env python3
"""Continuously mirror Colab Stage 1 intermediate checkpoints and raw logs locally."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def colab_exec(session: str, code: str, timeout: int = 45) -> tuple[int, str]:
    p = subprocess.run(
        ["timeout", str(timeout + 10), "colab", "exec", "-s", session, "--timeout", str(timeout)],
        input=code,
        text=True,
        capture_output=True,
    )
    return p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")


def colab_download(session: str, remote: str, local: Path, timeout: int = 120) -> bool:
    local.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        p = subprocess.run(
            ["timeout", str(timeout), "colab", "download", "-s", session, remote, str(local)],
            text=True,
            capture_output=True,
        )
        if p.returncode == 0 and local.is_file() and local.stat().st_size > 0:
            return True
        time.sleep(3 * (attempt + 1))
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="qwen4-gpu")
    ap.add_argument("--remote-ckpt-dir", required=True)
    ap.add_argument("--remote-out-dir", required=True)
    ap.add_argument("--remote-log", required=True)
    ap.add_argument("--local-ckpt-dir", type=Path, required=True)
    ap.add_argument("--local-log", type=Path, required=True)
    ap.add_argument("--poll-seconds", type=int, default=120)
    args = ap.parse_args()

    args.local_ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.local_log.parent.mkdir(parents=True, exist_ok=True)
    synced: set[str] = set()

    while True:
        rc, out = colab_exec(
            args.session,
            f"""
import os, subprocess
ps = subprocess.run("pgrep -f '[c]olab_stage1_train.py'", shell=True).returncode == 0
ckpts = sorted(os.listdir({args.remote_ckpt_dir!r})) if os.path.isdir({args.remote_ckpt_dir!r}) else []
ckpts = [c for c in ckpts if not c.startswith(".") and os.path.isfile(os.path.join({args.remote_ckpt_dir!r}, c, "profile.json"))]
finals = []
if os.path.isdir({args.remote_out_dir!r}):
    for sub in ("loop_only_s1", "joint_s1_warmup"):
        if os.path.isfile(os.path.join({args.remote_out_dir!r}, sub, "profile.json")):
            finals.append(sub)
print("RUNNING:", ps)
print("CKPTS:", ",".join(ckpts))
print("FINALS:", ",".join(finals))
""",
        )
        if rc == 0:
            colab_download(args.session, args.remote_log, args.local_log, timeout=60)
            running = "RUNNING: True" in out
            for line in out.splitlines():
                if line.startswith("CKPTS:"):
                    for name in [x for x in line.split(":", 1)[1].strip().split(",") if x]:
                        if name not in synced:
                            tar_remote = f"/tmp/sync_{name}.tar.gz"
                            rc2, _ = colab_exec(
                                args.session,
                                f"import subprocess; subprocess.run(['tar', '-czf', {tar_remote!r}, '-C', {args.remote_ckpt_dir!r}, {name!r}], check=True)",
                                timeout=60,
                            )
                            local_tar = args.local_ckpt_dir / f"{name}.tar.gz"
                            if rc2 == 0 and colab_download(args.session, tar_remote, local_tar):
                                subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(args.local_ckpt_dir)], check=True)
                                synced.add(name)
                                print(f"[sync] Downloaded checkpoint {name} -> {args.local_ckpt_dir / name}", flush=True)
                elif line.startswith("FINALS:"):
                    for sub in [x for x in line.split(":", 1)[1].strip().split(",") if x]:
                        key = f"final:{sub}"
                        if key not in synced:
                            tar_remote = f"/tmp/sync_final_{sub}.tar.gz"
                            rc2, _ = colab_exec(
                                args.session,
                                f"import subprocess; subprocess.run(['tar', '-czf', {tar_remote!r}, '-C', {args.remote_out_dir!r}, {sub!r}], check=True)",
                                timeout=60,
                            )
                            local_tar = args.local_ckpt_dir / f"{sub}.tar.gz"
                            if rc2 == 0 and colab_download(args.session, tar_remote, local_tar):
                                subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(args.local_ckpt_dir)], check=True)
                                synced.add(key)
                                print(f"[sync] Downloaded FINAL {sub} -> {args.local_ckpt_dir / sub}", flush=True)
            if not running:
                print(f"[sync] Stage 1 process finished. Total synced: {sorted(synced)}", flush=True)
                break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
