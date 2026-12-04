#!/usr/bin/env python3
"""Replay one collected vLLM block, check behavior likelihoods, and publish one policy snapshot.

python scripts/colab_stage2_rlvr_update.py --batch block.tar.gz --snapshot runs/s1-v1/joint_s1_warmup \
    --arm LP --objective grpo --out-dir runs/lp-0001
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from qwen4_looped_pi import training_rlvr as rlvr
from qwen4_looped_pi.colab_ledger import atomic_json
from qwen4_looped_pi.config import FP8_MODEL, FP8_REVISION, ProfileManifest
from qwen4_looped_pi.data_pipeline import (
    CANDIDATE_HASH,
    DEEPSWE_REVISION,
    PROTOCOL,
    file_sha,
)
from scripts.colab_stage1_train import (
    TOY_MODEL,
    TOY_VOCAB,
    load_model,
    load_snapshot,
    publish_directory,
    release_memory,
)


@contextmanager
def batch_file(source):
    source = Path(source).resolve()
    if source.is_dir():
        yield source / "batch.json"
    elif source.name == "batch.json":
        yield source
    else:
        with tempfile.TemporaryDirectory(prefix="rollout-") as temp, tarfile.open(source, "r:*") as archive:
            root = Path(temp)
            for entry in archive:
                path = PurePosixPath(entry.name)
                if path.is_absolute() or ".." in path.parts or not (entry.isfile() or entry.isdir()):
                    raise ValueError(f"Invalid rollout archive member {entry.name!r}")
                if entry.isdir() or path.name not in {
                    "batch.json",
                    "result.json",
                    "trajectory.jsonl",
                    "training_audit.json",
                    "qualified.json",
                }:
                    continue
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(entry) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            manifests = list(root.rglob("batch.json"))
            if len(manifests) != 1:
                raise ValueError("A rollout archive must contain one batch.json")
            yield manifests[0]


def portable_groups(batch, root):
    """The xdlink collector stores absolute result paths. Match their full bundle-relative suffix."""
    relative = [p.relative_to(root) for p in root.rglob("result.json")]
    groups, used = [], set()
    for entries in batch["groups"]:
        group = []
        for entry in entries:
            path = PurePosixPath(entry)
            if ".." in path.parts or path.name != "result.json":
                raise ValueError(f"Invalid episode path {entry!r}")
            matches = (
                [r for r in relative if path.parts[-len(r.parts) :] == r.parts]
                if path.is_absolute()
                else [r for r in relative if r == path]
            )
            if len(matches) != 1:
                raise ValueError(f"Cannot locate one bundled episode for {entry!r}")
            result = (root / matches[0]).resolve()
            if not result.is_relative_to(root) or result in used:
                raise ValueError(f"External or repeated rollout episode {entry!r}")
            used.add(result)
            group.append(result)
        groups.append(group)
    return groups


def portable_episode(path, pool, receipts, renderer, vocab_size):
    episode = json.loads(path.read_text())
    task = episode["task_id"]
    if task not in pool:
        raise ValueError(f"Task {task!r} is outside the registered training pool")
    trace = (path.parent / episode["trajectory"]).resolve()
    if trace != path.parent / "trajectory.jsonl":
        raise ValueError("Expected the episode's sibling trajectory.jsonl")
    audit = path.parent / "training_audit.json"
    if receipts is not None:
        episode = rlvr.read_episode(path, pool=pool, receipts=receipts, renderer_hash=renderer)
        provenance = "qualified_and_audited"
    else:
        provenance = "recorded_result"
        if audit.exists():
            recorded = json.loads(audit.read_text())
            expected = {
                "task_id": task,
                "benchmark_revision": DEEPSWE_REVISION,
                "candidate_sha256": CANDIDATE_HASH,
                "trajectory_sha256": file_sha(trace),
                "result_sha256": file_sha(path),
                "patch_sha256": episode["patch_sha256"],
            }
            if recorded["admitted"] is not True or any(recorded.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Training trace audit failed for {path}")
            provenance = "audited_trace"
        with trace.open() as stream:
            episode["samples"] = [t for line in stream if (t := json.loads(line)).get("event") == "turn"]
    turns = episode["samples"]
    if (
        episode["metadata"]["renderer_hash"] != renderer
        or len(turns) != episode["turns"]
        or sum(t["usage"]["completion_tokens"] for t in turns) != episode["output_tokens"]
    ):
        raise rlvr.ParityError(f"Renderer or turn counts differ from {path}")
    for index, turn in enumerate(turns):
        request = turn["request"]
        if (
            turn.get("index", index) != index
            or turn["policy"] != episode["policy"]
            or request["model"] != episode["model"]
            or turn["sampling"] != episode["sampling"]
            or any(k in request and request[k] != v for k, v in turn["sampling"].items())
        ):
            raise rlvr.ParityError("Recorded turn differs from its episode policy or sampler")
        if request.get("min_p") or request.get("logit_bias"):
            raise rlvr.ParityError("Replay does not implement the recorded min_p or logit_bias transform")
        n = len(turn["sampled_token_ids"])
        if (
            not turn.get("replay_ready")
            or n == 0
            or len(turn["chosen_logprobs"]) != n
            or len(turn["greedy_ids"]) != n
            or not all(math.isfinite(x) for x in turn["chosen_logprobs"])
        ):
            raise rlvr.ParityError("Incomplete recorded behavior probabilities or greedy IDs")
        for field in ("prompt_token_ids", "sampled_token_ids", "greedy_ids"):
            if not turn[field] or any(type(i) is not int or not 0 <= i < vocab_size for i in turn[field]):
                raise rlvr.ParityError(f"Invalid {field} in the recorded vocabulary")
    return episode, provenance


def parity_for_tied_groups(bindings, groups):
    # The shared trainer skips homogeneous groups before its parity pass. Calibrate even
    # a no-op block, with the same differentiable replay kernels as a mixed block.
    current, old, greedy, old_greedy = [], [], [], []
    for group in groups:
        for episode in group:
            for t in episode["samples"]:
                lp, top = rlvr.replay_turn(bindings, t, episode["metadata"]["depth"])
                current.append(lp.detach().cpu().double())
                greedy.append(top.detach().cpu())
                old.extend(t["chosen_logprobs"])
                old_greedy.extend(t["greedy_ids"])
                del lp, top
    return rlvr.parity_gate(torch.cat(current), old, torch.cat(greedy), old_greedy)


def clipped_norm(params):
    norms = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def update(args, path, output):
    start = time.monotonic()
    batch = json.loads(path.read_text())
    profile = ProfileManifest.from_json(args.snapshot / "profile.json")
    policy = rlvr.snapshot_id(args.snapshot)
    if (
        batch["policy"] != policy
        or batch["arm"] != args.arm
        or not profile.renderer_hash
        or batch["renderer_hash"] != profile.renderer_hash
    ):
        raise rlvr.ParityError("Batch and input snapshot must agree on policy, arm and renderer")
    if (
        type(batch["start_cursor"]) is not int
        or type(batch["next_cursor"]) is not int
        or not 0 <= batch["start_cursor"] < batch["next_cursor"]
    ):
        raise rlvr.ParityError("Invalid rollout task cursors")
    if (args.mode == "toy") != (profile.base_model == TOY_MODEL):
        raise ValueError("Choose the mode that matches the snapshot base model")
    if profile.loop_cd_omega != 0 or profile.loop_config["carry_suppressed"]:
        raise rlvr.ParityError("RLVR replay requires intact carry and LoopCD omega zero")
    quantized = profile.quantized_checkpoint, profile.quantized_checkpoint_revision
    if args.mode == "qwen4_fp8" and any(quantized) and quantized != (FP8_MODEL, FP8_REVISION):
        raise rlvr.ParityError("The recorded quantization differs from the pinned FP8 training checkpoint")
    registered = json.loads(args.protocol.read_text())
    pool = dict.fromkeys(registered["train_pool"], registered["training_pool_sha256"])
    receipts = args.receipts
    if receipts is None and (path.parent / "receipts").is_dir():
        receipts = path.parent / "receipts"
    groups, provenance = [], set()
    for entries in portable_groups(batch, path.parent):
        group = []
        for result in entries:
            episode, evidence = portable_episode(
                result, pool, receipts, profile.renderer_hash, TOY_VOCAB if args.mode == "toy" else 248320
            )
            group.append(episode)
            provenance.add(evidence)
        groups.append(group)
    rlvr._check_groups(groups, policy, args.arm)
    state_path = args.snapshot / "trainer.pt"
    state = torch.load(state_path, weights_only=True, map_location="cpu") if state_path.exists() else None
    resume = state is not None and state["arm"] == args.arm
    if resume and (
        state["cursor"] != batch["start_cursor"]
        or state["stats"]["objective"] != args.objective
        or state["stats"]["efficiency_shaping"] != args.efficiency_shaping
    ):
        raise rlvr.ParityError("Resume requires the recorded cursor, objective and reward shaping")

    cuda = args.mode == "qwen4_fp8"
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("qwen4_fp8 requires CUDA. Use --mode toy for a CPU run.")
        torch.cuda.reset_peak_memory_stats()
    wrapper = load_model(args.mode, args.model_dir, profile.renderer_hash)
    load_snapshot(wrapper, args.snapshot)
    # Replay chooses each group's logged horizon. Publish a Pi-enabled default for serving.
    wrapper.loop_config = replace(
        wrapper.loop_config,
        pi_enabled=True,
        num_passes=2 if args.arm == "LP" else 1,
        carry_suppressed=False,
        loop_cd_omega=0.0,
    )
    bindings = rlvr.bind_replay(wrapper)
    optimizer = torch.optim.AdamW(
        [
            {"params": bindings.pi, "lr": 2e-5 if args.arm == "LP" else 1e-5},
            {"params": bindings.loop, "lr": 3e-6},
        ],
        weight_decay=0,
    )
    step = state["step"] if resume else 0
    if resume:
        optimizer.load_state_dict(state["optimizer"])
    if state:
        rlvr.restore_rng(state["rng"])
    del state
    stats = rlvr.train_rlvr_update(
        bindings,
        groups,
        optimizer,
        policy=policy,
        arm=args.arm,
        step=step,
        objective=args.objective,
        efficiency_shaping=args.efficiency_shaping,
    )
    if not stats["updated"]:
        stats.update(parity=parity_for_tied_groups(bindings, groups), loss=None, gradient_norm=0.0)
    stats.update(
        gradient_norms_after_clip={"pi": clipped_norm(bindings.pi), "loop": clipped_norm(bindings.loop)},
        provenance=sorted(provenance),
        parent_policy=policy,
        step=step + int(stats["updated"]),
        peak_vram_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else 0,
        update_seconds=time.monotonic() - start,
    )
    rlvr.save_checkpoint(
        output,
        bindings,
        optimizer,
        cursor=batch["next_cursor"],
        step=stats["step"],
        policy=policy,
        stats=stats,
        arm=args.arm,
    )
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("toy", "qwen4_fp8"), default="qwen4_fp8")
    p.add_argument("--model-dir", type=Path, help="Local copy of the pinned official FP8 checkpoint")
    p.add_argument("--batch", required=True, type=Path, help="A rollout directory, batch.json or tar archive")
    p.add_argument(
        "--snapshot", required=True, type=Path, help="The exact directory served during collection"
    )
    p.add_argument("--out-dir", "--output", required=True, type=Path, help="New version of the snapshot")
    p.add_argument("--protocol", type=Path, default=PROTOCOL, help="JSON with the registered training pool")
    p.add_argument(
        "--receipts",
        type=Path,
        help="Validate full audit and qualification receipts. "
        "A receipts/ directory in the batch is picked up automatically.",
    )
    p.add_argument("--arm", choices=("P", "LP"), required=True)
    p.add_argument("--objective", choices=("grpo", "gspo"), default="grpo")
    p.add_argument("--efficiency-shaping", action="store_true")
    args = p.parse_args(argv)
    if args.mode == "toy":
        torch.set_num_threads(1)
    start = time.monotonic()
    try:
        with publish_directory(args.out_dir) as stage, batch_file(args.batch) as path:
            stats = update(args, path, stage)
            stats["wall_seconds"] = time.monotonic() - start
            atomic_json(stage / "stats.json", stats)
    finally:
        release_memory(args.mode == "qwen4_fp8" and torch.cuda.is_initialized())
    print(
        json.dumps(
            {
                **stats,
                "snapshot": str(args.out_dir),
                "policy": rlvr.snapshot_id(args.out_dir),
                "wall_seconds": time.monotonic() - start,
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
