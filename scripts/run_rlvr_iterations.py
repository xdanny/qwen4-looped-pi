#!/usr/bin/env python3
"""Automated alternating single-GPU Stage 2 RLVR loop on Colab + xdlink Podman workers.

For each iteration i in [start_iter .. end_iter]:
  1. Launch vllm_qwen4_loop on Colab serving the current snapshot (T=2 or T=3).
  2. Collect a fresh on-policy rollout block via scripts/run_rlvr_block.py over
     unseen qualified train_pool tasks -> results/rlvr/block_{i:04d}.tar.gz.
  3. Upload block_{i:04d}.tar.gz, stop vLLM cleanly, launch colab_stage2_rlvr_update.py
     detached into /content/rlvr_{i:04d}.log, and wait until lp-{i:04d} publishes.
  4. Download lp-{i:04d} locally to checkpoints/rlvr/lp-{i:04d}.
  5. Every --eval-every updates, evaluate on external_dev_8 (effort=off) via vLLM.
  6. Enforce hard Colab CU balance floor (>= --min-balance-cu) before every step.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
sys.path.insert(0, str(ROOT / "src"))

from qwen4_looped_pi.colab_ledger import atomic_json, query_colab_usage


def colab_exec_retry(session: str, code: str, *, timeout: int = 45, retries: int = 5) -> str:
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            r = subprocess.run(
                ["timeout", str(timeout + 15), "colab", "exec", "-s", session, "--timeout", str(timeout)],
                input=code,
                text=True,
                capture_output=True,
                timeout=timeout + 25,
            )
            if r.returncode == 0:
                return r.stdout
            last_err = f"rc={r.returncode} stderr={r.stderr[-300:]}"
        except subprocess.TimeoutExpired:
            last_err = "host timeout"
        print(f"  [colab_exec retry {attempt}/{retries}] {last_err}", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError(f"colab exec failed after {retries} retries: {last_err}")


def colab_upload_retry(session: str, local: Path, remote: str, *, retries: int = 4) -> None:
    for attempt in range(1, retries + 1):
        r = subprocess.run(
            ["colab", "upload", "-s", session, str(local), remote],
            text=True,
            capture_output=True,
            timeout=180,
        )
        if r.returncode == 0:
            return
        print(f"  [colab_upload retry {attempt}/{retries}] rc={r.returncode} {r.stderr[-200:]}", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError(f"colab upload failed for {local} -> {remote}")


def colab_download_retry(session: str, remote: str, local: Path, *, retries: int = 4) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        r = subprocess.run(
            ["colab", "download", "-s", session, remote, str(local)],
            text=True,
            capture_output=True,
            timeout=180,
        )
        if r.returncode == 0 and local.is_file():
            return
        print(f"  [colab_download retry {attempt}/{retries}] rc={r.returncode} {r.stderr[-200:]}", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError(f"colab download failed for {remote} -> {local}")


def start_vllm_loop(session: str, remote_profile: str, served_name: str) -> dict:
    print(f"\n[loop] Starting vllm_qwen4_loop ({served_name}) with {remote_profile}...", flush=True)
    # Run colab_serve_vllm.py detached so websocket glitches never abort startup!
    launch_code = f"""
import os, subprocess, time
env = os.environ.copy()
env["QWEN4_LOOP_PROFILE"] = {remote_profile!r}
env["SERVED_MODEL_NAME"] = {served_name!r}
env["VLLM_EXTRA_ARGS"] = ""
env["PYTHONPATH"] = "/content/qwen4_looped_pi/src:/content/qwen4_looped_pi"
subprocess.run("rm -f /content/vllm_connection.json /content/serve_launch.log", shell=True)
subprocess.Popen(
    ["python3", "-u", "/content/qwen4_looped_pi/scripts/colab_serve_vllm.py"],
    env=env,
    stdout=open("/content/serve_launch.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
time.sleep(3)
print("LAUNCHED_SERVE_WRAPPER", flush=True)
"""
    colab_exec_retry(session, launch_code, timeout=45)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 600:
        time.sleep(20)
        out = colab_exec_retry(
            session,
            """
import os, subprocess
if os.path.exists("/content/vllm_connection.json"):
    print("CONN_READY:" + open("/content/vllm_connection.json").read().strip(), flush=True)
else:
    ps = subprocess.run("pgrep -f '[c]olab_serve_vllm.py'", shell=True).returncode
    tail = open("/content/serve_launch.log").read()[-400:] if os.path.exists("/content/serve_launch.log") else ""
    print(f"WAITING ps={ps} tail={tail!r}", flush=True)
""",
            timeout=45,
        )
        m = re.search(r"CONN_READY:(\{.*\})", out, re.S)
        if m:
            info = json.loads(m.group(1))
            print(f"[loop] vLLM READY: {info}", flush=True)
            return info
        if "WAITING ps=1" in out:
            raise RuntimeError(f"colab_serve_vllm.py exited early: {out}")
    raise TimeoutError("Timed out waiting for vllm_qwen4_loop startup")


def stop_vllm(session: str) -> None:
    colab_exec_retry(
        session,
        """
import subprocess, time
subprocess.run("pkill -9 -f '[v]llm serve' || true; pkill -9 -f '[v]llm.entrypoints' || true; pkill -9 -f 'VLLM' || true; pkill -9 -f '[c]loudflared' || true", shell=True)
time.sleep(3)
pids = subprocess.check_output("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True, text=True).split()
for pid in pids:
    subprocess.run(f"kill -9 {pid} || true", shell=True)
time.sleep(2)
print(subprocess.check_output("nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader", shell=True, text=True).strip(), flush=True)
""",
        timeout=45,
    )


def cosine_lr(step: int, total: int, start_lr: float, end_lr: float) -> float:
    if total <= 1:
        return start_lr
    frac = min(1.0, max(0.0, (step - 1) / (total - 1)))
    return end_lr + 0.5 * (start_lr - end_lr) * (1.0 + math.cos(math.pi * frac))


def build_update_flags(
    *,
    depth: int = 2,
    behavioral_shaping: bool = False,
    v42b_shaping: bool = False,
    mini_batches: int = 1,
    g_state_mult: float = 3.0,
    kl_beta: float = 0.0,
    lam_prog_rl: float = 0.0,
    margin_prog_rl: float = 0.002,
    unlock_loop_step0: bool = False,
    ref_snapshot: str = "",
    head_chunk: int = 256,
    max_grad_norm: float = 1.0,
) -> str:
    if int(mini_batches) < 1:
        raise ValueError("mini_batches must be >= 1")
    if v42b_shaping:
        shaping_flag = "--v42b-shaping"
    elif behavioral_shaping:
        shaping_flag = "--behavioral-shaping"
    else:
        shaping_flag = "--efficiency-shaping"
    return (
        f"{shaping_flag} "
        f"--default-depth {depth} "
        f"--head-chunk {head_chunk} "
        f"--g-state-mult {g_state_mult:.6g} "
        f"--kl-beta {kl_beta:.6g} "
        f"--lam-prog-rl {lam_prog_rl:.6g} "
        f"--margin-prog-rl {margin_prog_rl:.6g} "
        + (f"--mini-batches {int(mini_batches)} " if int(mini_batches) > 1 else "")
        + (f"--max-grad-norm {max_grad_norm:.6g} " if float(max_grad_norm) != 1.0 else "")
        + ("--unlock-loop-step0 " if unlock_loop_step0 else "")
        + (f"--ref-snapshot {ref_snapshot} " if ref_snapshot else "")
    )


def build_collect_cmd(
    args: argparse.Namespace,
    *,
    upstream: str,
    served_name: str,
    api_key: str,
    local_snap: Path,
    it: int,
    block_dir: Path,
    archive: Path,
) -> list[str]:
    cmd = [
        PY,
        str(ROOT / "scripts/run_rlvr_block.py"),
        "--upstream", upstream,
        "--model", served_name,
        "--api-key", api_key,
        "--snapshot", str(local_snap),
        "--arm", "LP",
        "--depth", str(args.depth),
        "--effort", "off",
        "--k", str(args.k),
        "--target-mixed-groups", str(args.target_mixed_groups),
        "--max-all-solved-groups", str(args.max_all_solved_groups),
        "--max-groups", str(args.max_groups),
        "--max-ops", str(args.max_ops),
        "--max-episode-tokens", str(args.max_episode_tokens),
        "--max-context-tokens", str(args.max_context_tokens),
        "--temperature", "0.8",
        "--top-p", "1.0",
        "--top-k", "-1",
        "--workers", str(args.workers),
        "--qualified-ids", args.qualified_ids,
        "--receipts-dir", "results/qualified_train_receipts.json",
        "--scheduler-state", args.scheduler_state,
        "--seed", str(2000 + it * 17),
        "--out-dir", str(block_dir),
        "--archive", str(archive),
    ]
    if int(getattr(args, "max_zero_solve_contrast_groups", 0)) > 0:
        cmd += ["--max-zero-solve-contrast-groups", str(int(args.max_zero_solve_contrast_groups))]
    if bool(getattr(args, "v42b_shaping", False)):
        cmd += ["--v42b-shaping"]
    return cmd


def run_colab_update(
    session: str,
    iter_idx: int,
    remote_batch: str,
    remote_snapshot: str,
    remote_out: str,
    pi_lr: float,
    loop_lr: float,
    *,
    arm: str = "LP",
    opt_state: str = "/content/runs/rlvr/opt_lp.pt",
    attach: bool = False,
    depth: int = 2,
    behavioral_shaping: bool = False,
    v42b_shaping: bool = False,
    mini_batches: int = 1,
    g_state_mult: float = 3.0,
    kl_beta: float = 0.0,
    lam_prog_rl: float = 0.0,
    margin_prog_rl: float = 0.002,
    unlock_loop_step0: bool = False,
    ref_snapshot: str = "",
    head_chunk: int = 256,
    max_grad_norm: float = 1.0,
) -> dict:
    log_path = f"/content/rlvr_{iter_idx:04d}.log"
    extra_update_flags = build_update_flags(
        depth=depth,
        behavioral_shaping=behavioral_shaping,
        v42b_shaping=v42b_shaping,
        mini_batches=mini_batches,
        g_state_mult=g_state_mult,
        kl_beta=kl_beta,
        lam_prog_rl=lam_prog_rl,
        margin_prog_rl=margin_prog_rl,
        unlock_loop_step0=unlock_loop_step0,
        ref_snapshot=ref_snapshot,
        head_chunk=head_chunk,
        max_grad_norm=max_grad_norm,
    )
    if not attach:
        launch = f"""
import subprocess, time
subprocess.run("pkill -f '[c]olab_stage2_rlvr_update.py' || true; sleep 2; rm -rf {remote_out} && mkdir -p $(dirname {remote_out})", shell=True)
cmd = (
    "nohup env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
    "PYTHONPATH=/content/qwen4_looped_pi/src:/content/qwen4_looped_pi "
    "python3 -u /content/qwen4_looped_pi/scripts/colab_stage2_rlvr_update.py "
    "--mode qwen4_fp8 "
    "--protocol /content/qwen4_looped_pi/configs/eval_protocol.json "
    "--model-dir /content/models/Qwen4-35B-A3B-FP8 "
    "--batch {remote_batch} "
    "--snapshot {remote_snapshot} "
    "--out-dir {remote_out} "
    "--arm {arm} "
    "--objective gspo "
    "{extra_update_flags}"
    "--gspo-clip-low 0.85 --gspo-clip-high 1.15 "
    "--pi-lr {pi_lr:.6g} --loop-lr {loop_lr:.6g} "
    "--optimizer-state {opt_state} "
    "--unload-prelude "
    "> {log_path} 2>&1 &"
)
subprocess.run(cmd, shell=True, check=True)
time.sleep(4)
ps = subprocess.run("pgrep -f '[c]olab_stage2_rlvr_update.py'", shell=True, capture_output=True, text=True).stdout.strip()
print("UPDATE_PID:" + (ps or "NONE"), flush=True)
"""
        print(f"[loop] Launching Colab RLVR Update {iter_idx} (pi_lr={pi_lr:.2e}, loop_lr={loop_lr:.2e})...", flush=True)
        out = colab_exec_retry(session, launch, timeout=45)
        print(out.strip(), flush=True)
        if "UPDATE_PID:NONE" in out:
            raise RuntimeError(f"Update {iter_idx} exited immediately")
    else:
        print(f"[loop] Attaching to already-running Colab RLVR Update {iter_idx} ({log_path})...", flush=True)

    t0 = time.monotonic()
    while time.monotonic() - t0 < 10800:
        time.sleep(90)
        chk = colab_exec_retry(
            session,
            f"""
import os, subprocess
ps = subprocess.run("pgrep -f '[c]olab_stage2_rlvr_update.py'", shell=True).returncode
done = os.path.isfile("{remote_out}/profile.json")
lines = open("{log_path}").read().splitlines() if os.path.exists("{log_path}") else []
tail = "\\n".join(lines[-4:])
print(f"STATE ps={{ps}} done={{done}} lines={{len(lines)}}\\n{{tail}}", flush=True)
""",
            timeout=45,
        )
        print(f"  [update {iter_idx} @ {(time.monotonic()-t0)/60:.1f}m] {chk.strip()}", flush=True)
        if "done=True" in chk:
            # Read full final JSON / stats
            st = colab_exec_retry(
                session,
                f"""
import json, pathlib, subprocess
p = pathlib.Path("{remote_out}/stats.json")
if p.is_file():
    print("STATS_JSON:" + p.read_text().strip(), flush=True)
else:
    print("LOG_TAIL:" + open("{log_path}").read()[-1500:], flush=True)
subprocess.run("tar -czf /content/lp-{iter_idx:04d}.tar.gz -C $(dirname {remote_out}) lp-{iter_idx:04d}", shell=True, check=True)
""",
                timeout=60,
            )
            m = re.search(r"STATS_JSON:(\{.*\})", st, re.S)
            return json.loads(m.group(1)) if m else {"raw": st}
        if "ps=1 done=False" in chk:
            err = colab_exec_retry(session, f"print(open({log_path!r}).read()[-2500:], flush=True)", timeout=45)
            raise RuntimeError(f"Update {iter_idx} failed without publishing:\n{err}")
    raise TimeoutError(f"Update {iter_idx} timed out after 180 min")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="qwen4-gpu")
    ap.add_argument("--start-iter", type=int, required=True)
    ap.add_argument("--end-iter", type=int, required=True)
    ap.add_argument("--total-iters", type=int, default=16)
    ap.add_argument("--init-remote-snapshot", required=True)
    ap.add_argument("--init-local-snapshot", required=True)
    ap.add_argument("--qualified-ids", default="results/rlvr/unseen_qualified_ids.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--target-mixed-groups", type=int, default=4)
    ap.add_argument("--max-all-solved-groups", type=int, default=1)
    ap.add_argument(
        "--max-zero-solve-contrast-groups",
        type=int,
        default=0,
        help="Opt-in: admit up to N high-contrast 0/k shaping groups (spread >= 0.08, weight 0.25)",
    )
    ap.add_argument("--max-groups", type=int, default=8)
    ap.add_argument("--max-ops", type=int, default=40)
    ap.add_argument("--max-episode-tokens", type=int, default=12288)
    ap.add_argument("--max-context-tokens", type=int, default=28672)
    ap.add_argument("--pi-lr-start", type=float, default=2.0e-5)
    ap.add_argument("--pi-lr-end", type=float, default=6.0e-6)
    ap.add_argument("--loop-lr-start", type=float, default=2.5e-6)
    ap.add_argument("--loop-lr-end", type=float, default=8.0e-7)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--min-balance-cu", type=float, default=360.0)
    ap.add_argument("--min-mixed-groups", type=int, default=2)
    ap.add_argument("--run-subdir", default="rlvr")
    ap.add_argument("--scheduler-state", default="results/rlvr/scheduler_state.json")
    ap.add_argument("--attach-first-update", action="store_true")
    ap.add_argument("--reuse-first-block", action="store_true")
    ap.add_argument("--depth", type=int, default=2, choices=(1, 2, 3))
    ap.add_argument("--behavioral-shaping", action="store_true")
    ap.add_argument(
        "--v42b-shaping",
        action="store_true",
        help="Opt-in: v4.2b shaping (prefix-dup bash, edit-then-verify +0.03, solved-only op-eff +0.05)",
    )
    ap.add_argument(
        "--mini-batches",
        type=int,
        default=1,
        help="Opt-in: split active groups into N GSPO optimizer steps per block (default 1)",
    )
    ap.add_argument("--g-state-mult", type=float, default=3.0)
    ap.add_argument("--kl-beta", type=float, default=0.0)
    ap.add_argument("--lam-prog-rl", type=float, default=0.0)
    ap.add_argument("--margin-prog-rl", type=float, default=0.002)
    ap.add_argument("--unlock-loop-step0", action="store_true")
    ap.add_argument(
        "--ref-snapshot",
        default="",
        help="Optional remote reference snapshot path for --kl-beta > 0 (e.g. re-anchored lp-0004)",
    )
    ap.add_argument("--head-chunk", type=int, default=256)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    args = ap.parse_args(argv)
    if args.max_zero_solve_contrast_groups < 0:
        ap.error("--max-zero-solve-contrast-groups must be >= 0")
    if args.mini_batches < 1:
        ap.error("--mini-batches must be >= 1")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)

    remote_snap = args.init_remote_snapshot
    local_snap = Path(args.init_local_snapshot)
    run_local = ROOT / "results" / args.run_subdir
    ckpt_local = ROOT / "checkpoints" / args.run_subdir
    run_local.mkdir(parents=True, exist_ok=True)
    ckpt_local.mkdir(parents=True, exist_ok=True)
    history_path = run_local / "iterations_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else []
    live_conn: tuple[str, dict] | None = None

    for it in range(args.start_iter, args.end_iter + 1):
        u = query_colab_usage()
        print(f"\n================ RLVR ITERATION {it}/{args.end_iter} (bal={u.balance:.2f} CU) ================", flush=True)
        if float(u.balance) < args.min_balance_cu:
            print(f"[loop] STOP: balance {u.balance:.2f} < min_balance_cu {args.min_balance_cu:.2f}", flush=True)
            break

        # 1-2. Start vLLM + collect block (skip if attaching to already-running update)
        block_dir = run_local / f"block_{it:04d}"
        archive = run_local / f"block_{it:04d}.tar.gz"
        attach_now = args.attach_first_update and (it == args.start_iter)
        reuse_now = args.reuse_first_block and (it == args.start_iter)
        if attach_now or reuse_now:
            batch_meta = json.loads((block_dir / "batch.json").read_text())
            remote_batch = f"/content/{args.run_subdir}_block_{it:04d}.tar.gz"
            if reuse_now:
                stop_vllm(args.session)
        else:
            if live_conn is not None and live_conn[0] == remote_snap:
                conn = live_conn[1]
                served_name = conn["model"]
                print(f"[loop] Reusing already-warm vLLM server ({served_name})", flush=True)
            else:
                served_name = f"qwen4-{args.run_subdir}-{it-1:04d}-t{args.depth}"
                conn = start_vllm_loop(args.session, f"{remote_snap}/profile.json", served_name)
            live_conn = None
            upstream = conn["tunnel_url"] + "/v1"
            api_key = conn["api_key"]

            collect_cmd = build_collect_cmd(
                args,
                upstream=upstream,
                served_name=served_name,
                api_key=api_key,
                local_snap=local_snap,
                it=it,
                block_dir=block_dir,
                archive=archive,
            )
            print("[loop] Running rollout collection:", " ".join(collect_cmd), flush=True)
            rc = subprocess.run(collect_cmd).returncode
            if rc != 0 or not archive.is_file():
                raise RuntimeError(f"Rollout collection failed for block {it} (rc={rc})")
            batch_meta = json.loads((block_dir / "batch.json").read_text())
            print(f"[loop] Block {it} stats:", json.dumps(batch_meta.get("stats")), flush=True)
            if batch_meta.get("stats", {}).get("mixed_groups", 0) < args.min_mixed_groups:
                print(
                    f"[loop] SKIP UPDATE {it}: mixed_groups={batch_meta['stats'].get('mixed_groups')} < {args.min_mixed_groups} "
                    "(preserving policy & warm server!)",
                    flush=True,
                )
                live_conn = (remote_snap, conn)
                continue

            remote_batch = f"/content/{args.run_subdir}_block_{it:04d}.tar.gz"
            colab_upload_retry(args.session, archive, remote_batch)
            stop_vllm(args.session)
        pi_lr = cosine_lr(it, args.total_iters, args.pi_lr_start, args.pi_lr_end)
        loop_lr = cosine_lr(it, args.total_iters, args.loop_lr_start, args.loop_lr_end)
        remote_out = f"/content/runs/{args.run_subdir}/lp-{it:04d}"
        opt_state = f"/content/runs/{args.run_subdir}/opt_lp.pt"
        stats = run_colab_update(
            args.session, it, remote_batch, remote_snap, remote_out, pi_lr, loop_lr,
            opt_state=opt_state, attach=attach_now,
            depth=args.depth,
            behavioral_shaping=args.behavioral_shaping,
            v42b_shaping=args.v42b_shaping,
            mini_batches=args.mini_batches,
            g_state_mult=args.g_state_mult,
            kl_beta=args.kl_beta,
            lam_prog_rl=args.lam_prog_rl,
            margin_prog_rl=args.margin_prog_rl,
            unlock_loop_step0=args.unlock_loop_step0,
            ref_snapshot=args.ref_snapshot,
            head_chunk=args.head_chunk,
            max_grad_norm=args.max_grad_norm,
        )

        # 4. Download updated checkpoint and raw Colab log locally
        local_tar = ckpt_local / f"lp-{it:04d}.tar.gz"
        colab_download_retry(args.session, f"/content/lp-{it:04d}.tar.gz", local_tar)
        subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(ckpt_local)], check=True)
        try:
            colab_download_retry(args.session, f"/content/rlvr_{it:04d}.log", ROOT / "logs" / "colab" / f"{args.run_subdir}_rlvr_{it:04d}.log", retries=2)
        except Exception:
            pass
        local_snap = ckpt_local / f"lp-{it:04d}"
        remote_snap = remote_out

        # 5. Optional periodic external_dev_8 checkpoint evaluation
        eval_summary = None
        if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.end_iter):
            eval_served = f"qwen4-{args.run_subdir}-{it:04d}-t{args.depth}"
            econn = start_vllm_loop(args.session, f"{remote_snap}/profile.json", eval_served)
            live_conn = (remote_snap, econn)
            eval_out = run_local / f"eval_ext8_lp_{it:04d}"
            eval_cmd = [
                PY,
                str(ROOT / "scripts/run_split_eval.py"),
                "--split", "external_dev_8",
                "--arm", f"LP_u{it:02d}_t{args.depth}",
                "--upstream", econn["tunnel_url"] + "/v1",
                "--model", eval_served,
                "--api-key", econn["api_key"],
                "--effort", "off",
                "--workers", str(args.workers),
                "--out-dir", str(eval_out),
            ]
            subprocess.run(eval_cmd, check=True)
            eval_summary = json.loads((eval_out / "summary.json").read_text())
            print(
                f"[loop] EVAL ext8 @ lp-{it:04d}: solves={eval_summary['solves']}/8 "
                f"({eval_summary['solve_rate_pct']}%) turns={eval_summary['mean_turns']} cls={eval_summary['classifications']}",
                flush=True,
            )

        u_end = query_colab_usage()
        rec = {
            "iteration": it,
            "pi_lr": pi_lr,
            "loop_lr": loop_lr,
            "block_stats": batch_meta.get("stats"),
            "update_stats": stats,
            "eval_ext8": {k: v for k, v in eval_summary.items() if k != "tasks"} if eval_summary else None,
            "cu_start": float(u.balance),
            "cu_end": float(u_end.balance),
            "cu_spent": round(float(u.balance - u_end.balance), 3),
        }
        history.append(rec)
        atomic_json(history_path, history)
        print(f"[loop] Iteration {it} COMPLETE (spent {rec['cu_spent']} CU, bal={u_end.balance:.2f} CU)", flush=True)


if __name__ == "__main__":
    main()
