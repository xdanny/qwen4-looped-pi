#!/usr/bin/env python3
"""Boot vllm_qwen4_loop with an optional profile.json override on Colab and run a split eval."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
sys.path.insert(0, str(ROOT / "scripts"))

from run_rlvr_iterations import colab_exec_retry, start_vllm_loop, stop_vllm


def make_remote_profile(session: str, base_profile: str, out_profile: str, overrides: dict) -> str:
    code = f"""
import json, pathlib
base = pathlib.Path({base_profile!r})
out = pathlib.Path({out_profile!r})
cfg = json.loads(base.read_text())
ov = {overrides!r}
for k, v in ov.items():
    cfg[k] = v
    if isinstance(cfg.get("loop_config"), dict) and k in cfg["loop_config"]:
        cfg["loop_config"][k] = v
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cfg, indent=2) + "\\n")
print("WROTE_PROFILE:" + str(out), flush=True)
"""
    out = colab_exec_retry(session, code, timeout=45)
    if "WROTE_PROFILE:" not in out:
        raise RuntimeError(f"Failed writing remote profile {out_profile}: {out}")
    return out_profile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="qwen4-gpu")
    ap.add_argument("--base-profile", required=True, help="Remote profile.json on Colab")
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--split", required=True, choices=["external_dev_8", "external_dev_24", "external_gate_16", "deepswe_panel_24", "deepswe_113"])
    ap.add_argument("--effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--overrides", default="{}", help="JSON dict of profile.json overrides")
    ap.add_argument("--remote-profile-out", default="", help="Optional path for derived remote profile.json")
    ap.add_argument("--reuse-running", action="store_true", help="Reuse /content/vllm_connection.json if already serving --served-name")
    ap.add_argument("--keep-vllm", action="store_true", help="Leave vLLM running after eval finishes")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    overrides = json.loads(args.overrides)
    if overrides:
        base_parent = str(Path(args.base_profile).parent)
        remote_prof = args.remote_profile_out or f"{base_parent}/profile_{args.served_name}.json"
        make_remote_profile(args.session, args.base_profile, remote_prof, overrides)
    else:
        remote_prof = args.base_profile

    conn = None
    if args.reuse_running:
        chk = colab_exec_retry(
            args.session,
            "import os; print(open('/content/vllm_connection.json').read().strip() if os.path.exists('/content/vllm_connection.json') else 'NONE', flush=True)",
            timeout=30,
        )
        for line in chk.splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                c = json.loads(line)
                if c.get("model") == args.served_name:
                    conn = c
                    print(f"[eval-driver] Reusing warm vLLM ({args.served_name})", flush=True)
                    break

    if conn is None:
        stop_vllm(args.session)
        conn = start_vllm_loop(args.session, remote_prof, args.served_name)

    cmd = [
        PY,
        "-u",
        str(ROOT / "scripts/run_split_eval.py"),
        "--split", args.split,
        "--arm", args.arm,
        "--upstream", conn["tunnel_url"] + "/v1",
        "--model", args.served_name,
        "--api-key", conn["api_key"],
        "--effort", args.effort,
        "--workers", str(args.workers),
        "--seed", str(args.seed),
        "--out-dir", args.out_dir,
    ]
    print("[eval-driver] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    if not args.keep_vllm:
        stop_vllm(args.session)


if __name__ == "__main__":
    main()
