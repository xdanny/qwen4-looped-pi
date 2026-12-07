#!/usr/bin/env python3
"""Local (xdlink) Stage 2 RLVR rollout-block collector with online difficulty scheduling.

Runs PiDeepSWEHarness over audited qualified_train_ids.json tasks with full-support RL
sampling (temperature=0.8, top_p=1.0, top_k=-1), tracks per-task rolling solves/attempts
to retire easy tasks (2x consecutive all-solved), quarantine hard tasks (2x consecutive
all-failed), and prioritize borderline mixed-outcome tasks, then packages the admitted
groups + qualified.json receipts into a compact block.tar.gz ready for
scripts/colab_stage2_rlvr_update.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from qwen4_looped_pi.colab_ledger import atomic_json
from qwen4_looped_pi.config import ProfileManifest
from qwen4_looped_pi.data_pipeline import (
    PROTOCOL,
    TrainingTraceAudit,
    iter_candidates,
    materialize_external,
)
from qwen4_looped_pi.pi_pier_agent import EpisodeBudget, PiDeepSWEHarness, TaskSpec
from qwen4_looped_pi.training_rlvr import shaped_reward, snapshot_id

ARCHIVE_FILENAMES = frozenset(
    {
        "batch.json",
        "result.json",
        "trajectory.jsonl",
        "training_audit.json",
        "qualified.json",
    }
)


class DifficultyScheduler:
    """Online difficulty scheduler tracking rolling solves/attempts across RLVR blocks."""

    def __init__(
        self,
        state: dict | None = None,
        *,
        retire_streak: int = 2,
        quarantine_streak: int = 2,
        quarantine_blocks: int = 10,
        borderline_cooldown: int = 4,
    ):
        self.retire_streak = retire_streak
        self.quarantine_streak = quarantine_streak
        self.quarantine_blocks = quarantine_blocks
        self.borderline_cooldown = borderline_cooldown
        data = state if state is not None else {}
        self.block_index: int = int(data.get("block_index", 0))
        self.cursor: int = int(data.get("cursor", 0))
        self.tasks: dict[str, dict] = {
            tid: dict(entry) for tid, entry in (data.get("tasks") or {}).items()
        }

    @classmethod
    def load(
        cls,
        path: Path | None,
        *,
        retire_streak: int = 2,
        quarantine_streak: int = 2,
        quarantine_blocks: int = 10,
        borderline_cooldown: int = 4,
    ) -> "DifficultyScheduler":
        if path is not None and Path(path).is_file():
            state = json.loads(Path(path).read_text())
        else:
            state = None
        return cls(
            state,
            retire_streak=retire_streak,
            quarantine_streak=quarantine_streak,
            quarantine_blocks=quarantine_blocks,
            borderline_cooldown=borderline_cooldown,
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "block_index": self.block_index,
            "cursor": self.cursor,
            "tasks": self.tasks,
        }

    def save(self, path: Path) -> None:
        atomic_json(Path(path), self.to_dict())

    def _entry(self, task_id: str) -> dict:
        if task_id not in self.tasks:
            self.tasks[task_id] = {
                "attempts": 0,
                "solves": 0,
                "blocks_seen": 0,
                "consecutive_all_solved": 0,
                "consecutive_all_failed": 0,
                "retired": False,
                "quarantine_until_block": 0,
                "last_block": -1,
                "last_outcome": None,
                "borderline": False,
            }
        return self.tasks[task_id]

    def record_group(
        self, task_id: str, rewards: list[int], *, block_index: int | None = None
    ) -> str:
        if not rewards or any(r not in (0, 1) for r in rewards):
            raise ValueError(f"Expected nonempty binary rewards for {task_id}, got {rewards!r}")
        b = self.block_index if block_index is None else block_index
        entry = self._entry(task_id)
        k = len(rewards)
        solves = sum(int(r) for r in rewards)
        entry["attempts"] += k
        entry["solves"] += solves
        entry["blocks_seen"] += 1
        entry["last_block"] = b

        if solves == k:
            entry["consecutive_all_solved"] += 1
            entry["consecutive_all_failed"] = 0
            entry["borderline"] = False
            entry["last_outcome"] = "all_solved"
            if entry["consecutive_all_solved"] >= self.retire_streak:
                entry["retired"] = True
            return "all_solved"
        if solves == 0:
            entry["consecutive_all_failed"] += 1
            entry["consecutive_all_solved"] = 0
            entry["borderline"] = False
            entry["last_outcome"] = "all_failed"
            if entry["consecutive_all_failed"] >= self.quarantine_streak:
                entry["quarantine_until_block"] = b + self.quarantine_blocks
            return "all_failed"
        entry["consecutive_all_solved"] = 0
        entry["consecutive_all_failed"] = 0
        entry["borderline"] = True
        entry["last_outcome"] = "mixed"
        return "mixed"

    def is_eligible(self, task_id: str, *, block_index: int | None = None) -> bool:
        b = self.block_index if block_index is None else block_index
        entry = self.tasks.get(task_id)
        if not entry:
            return True
        if entry.get("retired"):
            return False
        if int(entry.get("quarantine_until_block", 0)) > b:
            return False
        return True

    def next_task(
        self,
        available_tasks: list[dict],
        *,
        exclude: set[str] | None = None,
        priority_ids: set[str] | None = None,
        block_index: int | None = None,
    ) -> dict | None:
        b = self.block_index if block_index is None else block_index
        excluded = exclude or set()
        priority = priority_ids or set()

        ready_borderline = []
        unseen_priority = []
        unseen_regular = []
        fallback = []

        for pool_idx, row in enumerate(available_tasks):
            tid = row["task_id"]
            if tid in excluded or not self.is_eligible(tid, block_index=b):
                continue
            entry = self.tasks.get(tid)
            if entry is None or entry.get("blocks_seen", 0) == 0:
                if tid in priority:
                    unseen_priority.append((pool_idx, row))
                else:
                    unseen_regular.append((pool_idx, row))
            elif entry.get("borderline") and (b - int(entry.get("last_block", -1))) >= self.borderline_cooldown:
                ready_borderline.append((int(entry["blocks_seen"]), int(entry["last_block"]), pool_idx, row))
            else:
                tier = 0 if entry.get("borderline") else 1
                fallback.append((tier, int(entry.get("last_block", -1)), int(entry.get("blocks_seen", 0)), pool_idx, row))

        if ready_borderline:
            ready_borderline.sort(key=lambda item: (item[0], item[1], item[2]))
            return ready_borderline[0][3]
        if unseen_priority:
            return unseen_priority[0][1]
        if unseen_regular:
            return unseen_regular[0][1]
        if fallback:
            fallback.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            return fallback[0][4]
        return None

    def advance_block(self, tasks_attempted: int) -> tuple[int, int]:
        start_cursor = self.cursor
        next_cursor = start_cursor + max(1, int(tasks_attempted))
        self.cursor = next_cursor
        self.block_index += 1
        return start_cursor, next_cursor

    def summary(self) -> dict:
        retired = sum(1 for e in self.tasks.values() if e.get("retired"))
        quarantined = sum(
            1
            for e in self.tasks.values()
            if not e.get("retired") and int(e.get("quarantine_until_block", 0)) > self.block_index
        )
        borderline = sum(
            1 for e in self.tasks.values() if not e.get("retired") and e.get("borderline")
        )
        return {
            "block_index": self.block_index,
            "cursor": self.cursor,
            "tracked_tasks": len(self.tasks),
            "retired": retired,
            "quarantined": quarantined,
            "borderline": borderline,
        }


def load_qualified_tasks(
    protocol_path: Path,
    qualified_ids_path: Path,
    receipts_dir: Path,
    parquet_dir: Path | None,
) -> list[dict]:
    proto = json.loads(Path(protocol_path).read_text())
    pool_order = list(proto["train_pool"])
    qualified_ids = set(json.loads(Path(qualified_ids_path).read_text()))
    cand_map = {
        row["instance_id"]: {**row, "task_id": row["instance_id"]}
        for row in iter_candidates(parquet_dir)
    }
    tasks = []
    for tid in pool_order:
        if tid not in qualified_ids or tid not in cand_map:
            continue
        receipt = Path(receipts_dir) / tid / "qualified.json"
        if not receipt.is_file():
            continue
        tasks.append(cand_map[tid])
    return tasks


def load_priority_ids(path: Path | None) -> set[str]:
    if path is None or not Path(path).is_file():
        return set()
    text = Path(path).read_text().strip()
    if not text:
        return set()
    if text.startswith("["):
        return {str(x) for x in json.loads(text)}
    ids = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, str):
            ids.add(obj)
        elif isinstance(obj, dict) and obj.get("task_id"):
            ids.add(str(obj["task_id"]))
    return ids


def package_block_archive(block_dir: Path, archive_path: Path, *, root_name: str = "block") -> Path:
    """Bundle batch.json, episode traces/audits, and qualified.json receipts into block.tar.gz."""
    block_dir = Path(block_dir).resolve()
    archive_path = Path(archive_path).resolve()
    if not (block_dir / "batch.json").is_file():
        raise ValueError(f"Missing batch.json in {block_dir}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p
        for p in block_dir.rglob("*")
        if p.is_file() and p.name in ARCHIVE_FILENAMES and p.resolve() != archive_path
    )
    if sum(1 for p in files if p.name == "batch.json") != 1:
        raise ValueError(f"Expected exactly one batch.json in {block_dir}")

    with tempfile.NamedTemporaryFile(dir=archive_path.parent, prefix=".block-", suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tarfile.open(tmp_path, "w:gz") as tar:
            for file_path in files:
                rel = file_path.relative_to(block_dir).as_posix()
                tar.add(file_path, arcname=f"{root_name}/{rel}")
        os.replace(tmp_path, archive_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return archive_path


def _deterministic_seed(base_seed: int, block_index: int, task_idx: int, replicate: int) -> int:
    digest = hashlib.sha256(f"{base_seed}|{block_index}|{task_idx}|{replicate}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def _load_episode_for_shaping(result: dict, result_path: Path) -> dict:
    """Hydrate turn samples from sibling trajectory.jsonl when not already embedded in result."""
    if "samples" in result:
        return result
    traj_name = result.get("trajectory")
    if not traj_name:
        return result
    traj_path = result_path.parent / traj_name
    if not traj_path.is_file():
        return result
    turns = []
    for line in traj_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("event") == "turn":
            turns.append(rec)
    return {**result, "samples": turns}


def collect_rlvr_block(
    *,
    tasks: list[dict],
    scheduler: DifficultyScheduler,
    out_dir: Path,
    policy: str,
    renderer_hash: str,
    arm: str,
    depth: int,
    receipts_dir: Path | None,
    run_episode,
    auditor=None,
    k: int = 4,
    target_mixed_groups: int = 4,
    max_all_solved_groups: int = 2,
    max_zero_solve_contrast_groups: int = 0,
    zero_solve_contrast_min_spread: float = 0.08,
    zero_solve_contrast_weight: float = 0.25,
    v42b_shaping: bool | None = None,
    max_groups: int = 12,
    workers: int = 4,
    seed: int = 1,
    priority_ids: set[str] | None = None,
    sampling: dict | None = None,
    archive_path: Path | None = None,
    start_cursor: int | None = None,
) -> dict:
    """Collect one on-policy RLVR block with online difficulty scheduling and archive packaging."""
    if not tasks:
        raise ValueError("No qualified training tasks available for RLVR block collection")
    if (
        k < 2
        or target_mixed_groups < 1
        or max_groups < 1
        or workers < 1
        or max_zero_solve_contrast_groups < 0
        or zero_solve_contrast_weight <= 0.0
    ):
        raise ValueError("Invalid RLVR collection counts")
    if arm == "P" and depth not in (1, 2):
        raise ValueError("Arm P allows depth 1 or 2")
    if arm == "LP" and depth not in (2, 3):
        raise ValueError("Arm LP allows depth 2 or 3")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    block_idx = scheduler.block_index
    if start_cursor is not None:
        scheduler.cursor = int(start_cursor)

    used_in_block: set[str] = set()
    mixed_groups: list[list[str]] = []
    all_solved_groups: list[list[str]] = []
    all_failed_groups: list[list[str]] = []
    zero_solve_contrast_candidates: list[tuple[float, int, str, list[str], int]] = []
    discarded_infra: list[list[str]] = []
    admitted_task_ids: set[str] = set()
    group_records: list[dict] = []
    use_v42b_for_contrast = True if v42b_shaping is None else bool(v42b_shaping)
    t0 = time.monotonic()

    tasks_attempted = 0
    for attempt_idx in range(max_groups):
        if len(mixed_groups) >= target_mixed_groups:
            break
        row = scheduler.next_task(tasks, exclude=used_in_block, priority_ids=priority_ids, block_index=block_idx)
        if row is None:
            break
        tid = row["task_id"]
        used_in_block.add(tid)
        tasks_attempted += 1
        group_dir = out_dir / f"group-{attempt_idx:02d}-{tid}"

        def _run_rep(rep: int):
            dest = group_dir / str(rep)
            dest.mkdir(parents=True, exist_ok=True)
            rng_seed = _deterministic_seed(seed, block_idx, attempt_idx, rep)
            try:
                res = run_episode(row, dest, rep, rng_seed)
            except Exception as exc:
                res = dict(
                    task_id=tid,
                    policy=policy,
                    turns=0,
                    output_tokens=0,
                    classification="transport_error",
                    detail=str(exc),
                    seed=rng_seed,
                    reward=None,
                )
                atomic_json(dest / "result.json", res)
            return res, dest / "result.json"

        with ThreadPoolExecutor(max_workers=min(workers, k)) as pool:
            rep_outcomes = list(pool.map(_run_rep, range(k)))

        rel_paths = [p.relative_to(out_dir).as_posix() for _, p in rep_outcomes]
        complete = all(
            r.get("turns")
            and r.get("output_tokens")
            and r.get("classification") != "transport_error"
            and r.get("reward") in (0, 1)
            for r, _ in rep_outcomes
        )
        if not complete:
            discarded_infra.append(rel_paths)
            group_records.append(
                dict(task_id=tid, language=row.get("language"), outcome="infrastructure_error", rewards=[r.get("reward") for r, _ in rep_outcomes])
            )
            continue

        if auditor is not None:
            audits = [auditor.screen(path) for _, path in rep_outcomes]
            if not all(a.get("admitted") for a in audits):
                discarded_infra.append(rel_paths)
                # Quarantine audit-rejected tasks in scheduler so they never stall cursor 0
                st = scheduler.tasks.setdefault(tid, {"attempts": 0, "solves": 0, "blocks_seen": 0, "consecutive_all_solved": 0, "consecutive_all_failed": 0, "retired": False, "quarantine_until_block": 0, "last_block": block_idx, "last_outcome": "audit_rejected", "borderline": False})
                st["retired"] = True
                st["last_outcome"] = "audit_rejected"
                group_records.append(
                    dict(task_id=tid, language=row.get("language"), outcome="audit_rejected", rewards=[r["reward"] for r, _ in rep_outcomes])
                )
                continue

        rewards = [int(r["reward"]) for r, _ in rep_outcomes]
        outcome = scheduler.record_group(tid, rewards, block_index=block_idx)
        rec = dict(
            task_id=tid,
            language=row.get("language"),
            outcome=outcome,
            rewards=rewards,
            mean_ops=round(sum(r.get("primitive_ops", 0) for r, _ in rep_outcomes) / k, 2),
            mean_out_tokens=round(sum(r.get("output_tokens", 0) for r, _ in rep_outcomes) / k, 1),
        )
        rec_idx = len(group_records)
        group_records.append(rec)
        if outcome == "mixed":
            mixed_groups.append(rel_paths)
            admitted_task_ids.add(tid)
            rec["group_weight"] = 1.0
        elif outcome == "all_solved":
            if len(all_solved_groups) < max_all_solved_groups:
                all_solved_groups.append(rel_paths)
                admitted_task_ids.add(tid)
                rec["group_weight"] = 1.0
        else:
            all_failed_groups.append(rel_paths)
            if max_zero_solve_contrast_groups > 0:
                shaped_vals = [
                    shaped_reward(
                        _load_episode_for_shaping(r, path),
                        False,
                        behavioral_shaping=not use_v42b_for_contrast,
                        v42b_shaping=use_v42b_for_contrast,
                    )
                    for r, path in rep_outcomes
                ]
                spread = max(shaped_vals) - min(shaped_vals)
                rec["shaping_spread"] = round(spread, 6)
                if spread >= float(zero_solve_contrast_min_spread) - 1e-12:
                    zero_solve_contrast_candidates.append((spread, attempt_idx, tid, rel_paths, rec_idx))

    zero_solve_contrast_groups: list[list[str]] = []
    if max_zero_solve_contrast_groups > 0 and zero_solve_contrast_candidates:
        zero_solve_contrast_candidates.sort(key=lambda item: (-item[0], item[1]))
        for _, _, tid, rel_paths, rec_idx in zero_solve_contrast_candidates[:max_zero_solve_contrast_groups]:
            zero_solve_contrast_groups.append(rel_paths)
            admitted_task_ids.add(tid)
            group_records[rec_idx]["admitted_contrast"] = True
            group_records[rec_idx]["group_weight"] = float(zero_solve_contrast_weight)

    selected_groups = mixed_groups + all_solved_groups + zero_solve_contrast_groups
    selected_group_weights = (
        [1.0] * (len(mixed_groups) + len(all_solved_groups))
        + [float(zero_solve_contrast_weight)] * len(zero_solve_contrast_groups)
    )
    if not selected_groups:
        if all_failed_groups:
            # Keep one completed all-failed group so Stage 2 still runs parity calibration cleanly.
            selected_groups = [all_failed_groups[0]]
            selected_group_weights = [1.0]
            first_tid = json.loads((out_dir / all_failed_groups[0][0]).read_text())["task_id"]
            admitted_task_ids.add(first_tid)
        else:
            raise RuntimeError("No complete valid rollout groups were collected in this block")

    if receipts_dir is not None:
        receipts_root = Path(receipts_dir)
        for tid in sorted(admitted_task_ids):
            src = receipts_root / tid / "qualified.json"
            if src.is_file():
                dst = out_dir / "receipts" / tid / "qualified.json"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)

    prev_cursor, next_cursor = scheduler.advance_block(tasks_attempted)
    completed_groups = len(mixed_groups) + len(all_solved_groups) + len(all_failed_groups)
    zero_std_groups = len(all_solved_groups) + len(all_failed_groups)
    manifest = {
        "policy": policy,
        "arm": arm,
        "depth": depth,
        "block_index": block_idx,
        "start_cursor": prev_cursor,
        "next_cursor": next_cursor,
        "groups": selected_groups,
        "group_weights": selected_group_weights,
        "discarded_infrastructure_groups": discarded_infra,
        "renderer_hash": renderer_hash,
        "sampling": sampling or {},
        "stats": {
            "tasks_attempted": tasks_attempted,
            "completed_groups": completed_groups,
            "mixed_groups": len(mixed_groups),
            "all_solved_groups": len(all_solved_groups),
            "all_failed_groups": len(all_failed_groups),
            "zero_solve_contrast_groups": len(zero_solve_contrast_groups),
            "selected_groups": len(selected_groups),
            "zero_std_rate": round(zero_std_groups / max(1, completed_groups), 4),
            "wall_seconds": round(time.monotonic() - t0, 2),
        },
        "group_records": group_records,
        "scheduler_summary": scheduler.summary(),
    }
    atomic_json(out_dir / "batch.json", manifest)
    archive = package_block_archive(out_dir, archive_path or (out_dir / "block.tar.gz"))
    manifest["archive"] = str(archive)
    return manifest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, help="vLLM /v1 endpoint (loopback or authenticated tunnel)")
    p.add_argument("--model", required=True, help="Served vLLM model identity (e.g. pi-<policy>-t2)")
    p.add_argument("--api-key", default=None)
    p.add_argument("--snapshot", type=Path, required=True, help="Exact adapter snapshot served by vLLM")
    p.add_argument("--arm", choices=("P", "LP"), default="LP")
    p.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="off")
    p.add_argument("--k", type=int, default=4, help="Replicates per task group")
    p.add_argument("--target-mixed-groups", type=int, default=4, help="Mixed-outcome groups to collect")
    p.add_argument(
        "--max-all-solved-groups",
        type=int,
        default=2,
        help="Additional all-solved groups included for floor-clamped efficiency shaping",
    )
    p.add_argument(
        "--max-zero-solve-contrast-groups",
        type=int,
        default=0,
        help="Opt-in: admit up to N high-contrast 0/k groups (shaping spread >= 0.08, weight 0.25)",
    )
    p.add_argument(
        "--v42b-shaping",
        action="store_true",
        help="Use v4.2b shaping (prefix-dup bash + edit-then-verify) when scoring 0/k contrast groups",
    )
    p.add_argument("--max-groups", type=int, default=12, help="Max distinct tasks attempted in this block")
    p.add_argument("--max-ops", type=int, default=40, help="Primitive-operation cap per rollout")
    p.add_argument("--max-turns", type=int, default=None, help="Turn cap per rollout (defaults to --max-ops)")
    p.add_argument("--max-episode-tokens", type=int, default=12288)
    p.add_argument("--max-context-tokens", type=int, default=32768)
    p.add_argument("--max-output-tokens-per-call", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=-1)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--qualified-ids", type=Path, default=ROOT / "results/qualified_train_ids.json")
    p.add_argument("--receipts-dir", type=Path, default=ROOT / "results/qualified_train_receipts.json")
    p.add_argument("--parquet-dir", type=Path, default=ROOT / "data/swe_rebench_v21/data")
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    p.add_argument("--scheduler-state", type=Path, default=None, help="Persistent difficulty scheduler JSON")
    p.add_argument("--priority-tasks", type=Path, default=None, help="Optional JSON/JSONL of priority task IDs")
    p.add_argument("--start-cursor", type=int, default=None)
    p.add_argument("--borderline-cooldown", type=int, default=4)
    p.add_argument("--quarantine-blocks", type=int, default=10)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=None, help="Output block.tar.gz path")
    p.add_argument("--skip-audit", action="store_true")
    args = p.parse_args(argv)

    profile = ProfileManifest.from_json(args.snapshot / "profile.json")
    policy = snapshot_id(args.snapshot)
    if not profile.renderer_hash:
        raise ValueError("Input snapshot profile.json is missing renderer_hash")

    tasks = load_qualified_tasks(args.protocol, args.qualified_ids, args.receipts_dir, args.parquet_dir)
    scheduler = DifficultyScheduler.load(
        args.scheduler_state,
        quarantine_blocks=args.quarantine_blocks,
        borderline_cooldown=args.borderline_cooldown,
    )
    priority_ids = load_priority_ids(args.priority_tasks)

    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": 1.0,
    }
    budget = EpisodeBudget(
        max_episode_tokens=args.max_episode_tokens,
        max_turns=args.max_turns or args.max_ops,
        max_output_tokens_per_call=min(args.max_output_tokens_per_call, args.max_episode_tokens),
        max_context_tokens=args.max_context_tokens,
        max_primitive_ops=args.max_ops,
        agent_seconds=900,
        verifier_seconds=600,
    )
    harness = PiDeepSWEHarness(upstream=args.upstream, model=args.model, api_key=args.api_key)
    auditor = None if args.skip_audit else TrainingTraceAudit(protocol=args.protocol)
    ext_cache = ROOT / "jobs/external_cache"
    ext_cache.mkdir(parents=True, exist_ok=True)

    def run_episode(row: dict, dest: Path, _rep: int, rng_seed: int) -> dict:
        tid = row["task_id"]
        tdir = ext_cache / tid
        if not (tdir / "task.toml").is_file():
            materialize_external(tid, tdir)
        spec = TaskSpec.load(tdir, base_commit=row["base_commit"])
        if spec.deep or spec.image != row["image_name"]:
            raise ValueError(f"Unexpected training task environment for {tid}")
        return harness.run(
            spec,
            dest,
            effort=args.effort,
            budget=budget,
            sampling=sampling,
            seed=rng_seed,
            policy=policy,
            metadata={"depth": args.depth, "renderer_hash": profile.renderer_hash},
        )

    manifest = collect_rlvr_block(
        tasks=tasks,
        scheduler=scheduler,
        out_dir=args.out_dir,
        policy=policy,
        renderer_hash=profile.renderer_hash,
        arm=args.arm,
        depth=args.depth,
        receipts_dir=args.receipts_dir,
        run_episode=run_episode,
        auditor=auditor,
        k=args.k,
        target_mixed_groups=args.target_mixed_groups,
        max_all_solved_groups=args.max_all_solved_groups,
        max_zero_solve_contrast_groups=args.max_zero_solve_contrast_groups,
        v42b_shaping=True if args.v42b_shaping else None,
        max_groups=args.max_groups,
        workers=args.workers,
        seed=args.seed,
        priority_ids=priority_ids,
        sampling=sampling,
        archive_path=args.archive,
        start_cursor=args.start_cursor,
    )
    if args.scheduler_state is not None:
        scheduler.save(args.scheduler_state)
    print(json.dumps(manifest, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
