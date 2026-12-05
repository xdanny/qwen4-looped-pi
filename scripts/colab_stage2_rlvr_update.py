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
    # a no-op block using coalesced chains on the same replay path.
    current, old, greedy, old_greedy = [], [], [], []
    for group in groups:
        for episode in group:
            depth = episode["metadata"]["depth"]
            for chain in rlvr.coalesce_prefix_chains(episode["samples"]):
                outs = rlvr.replay_chain(bindings, chain, depth)
                for t, (lp, top) in zip(chain, outs, strict=True):
                    current.append(lp.detach().cpu().double())
                    greedy.append(top.detach().cpu())
                    old.extend(t["chosen_logprobs"])
                    old_greedy.extend(t["greedy_ids"])
                del outs
    current_t = torch.cat(current)
    old_t = torch.as_tensor(old, dtype=torch.float64)
    parity = rlvr.parity_gate(current_t, old_t, torch.cat(greedy), old_greedy)
    return parity, float((current_t - old_t).mean())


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
    if profile.loop_cd_omega != 0 or profile.loop_config.get("carry_suppressed", False) or profile.loop_config.get("anchor_only", False):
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
    batch_group_weights = batch.get("group_weights")
    if batch_group_weights is not None:
        if not isinstance(batch_group_weights, list) or len(batch_group_weights) != len(groups):
            raise rlvr.ParityError("Batch group_weights length does not match groups")
        batch_group_weights = [float(w) for w in batch_group_weights]
        if any(not math.isfinite(w) or w <= 0.0 for w in batch_group_weights):
            raise rlvr.ParityError("Batch group_weights must be finite and positive")

    v42b_shaping = bool(getattr(args, "v42b_shaping", False))
    mini_batches = int(getattr(args, "mini_batches", 1))
    state_source = None
    if args.optimizer_state is not None and args.optimizer_state.is_file():
        state_source = args.optimizer_state
    elif (args.snapshot / "trainer.pt").exists():
        state_source = args.snapshot / "trainer.pt"
    state = torch.load(state_source, weights_only=True, map_location="cpu") if state_source else None
    resume = state is not None and state["arm"] == args.arm
    resolved_cfg = profile.resolved_config()
    prev_behavioral = (
        bool(state["stats"].get("behavioral_shaping", False) or state["stats"].get("v42b_shaping", False))
        if resume
        else False
    )
    curr_behavioral = bool(args.behavioral_shaping or v42b_shaping)
    if resume and (
        state["cursor"] != batch["start_cursor"]
        or state["stats"]["objective"] != args.objective
        or state["stats"]["efficiency_shaping"] != args.efficiency_shaping
        or prev_behavioral != curr_behavioral
    ):
        raise rlvr.ParityError("Resume requires the recorded cursor, objective and reward shaping")

    cuda = args.mode == "qwen4_fp8"
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("qwen4_fp8 requires CUDA. Use --mode toy for a CPU run.")
        torch.cuda.reset_peak_memory_stats()
    # Resolve profile config BEFORE constructing wrapper so both v1 and v2 checkpoints restore cleanly.
    wrapper = load_model(args.mode, args.model_dir, profile.renderer_hash, loop_config=resolved_cfg)
    load_snapshot(wrapper, args.snapshot)
    default_depth = (
        int(args.default_depth)
        if args.default_depth is not None
        else ((3 if resolved_cfg.is_v2 else 2) if args.arm == "LP" else 1)
    )
    wrapper.loop_config = replace(
        wrapper.loop_config,
        pi_enabled=True,
        num_passes=default_depth,
        carry_suppressed=False,
        anchor_only=False,
        anchor_dropout=0.0,
        control_t1=False,
        loop_cd_omega=0.0,
    )

    should_unload = args.unload_prelude if args.unload_prelude is not None else cuda
    vram_after_unload = 0
    if should_unload:
        anchor_map = rlvr.extract_chain_anchors(
            wrapper,
            groups,
            anchor_dir=args.anchor_dir,
            anchor_dtype=torch.bfloat16 if cuda else None,
        )
        rlvr.unload_prelude(wrapper)
        release_memory(cuda)
        vram_after_unload = torch.cuda.memory_allocated() if cuda else 0
        bindings = rlvr.bind_anchor_replay(wrapper, anchor_map)
    else:
        bindings = rlvr.bind_replay(wrapper)

    clip_groups = None
    if resolved_cfg.is_v2:
        param_groups, clip_groups = wrapper.build_v42_param_groups(
            base_lr=args.loop_lr,
            g_state_mult=args.g_state_mult,
            pi_lr=args.pi_lr,
            loop_lora_lr=args.loop_lr,
            weight_decay=0.01,
            freeze_bridge=False,
            freeze_pi=False,
            freeze_loop_lora=not resolved_cfg.has_loop_loras,
        )
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": bindings.pi, "lr": args.pi_lr},
                {"params": bindings.loop, "lr": args.loop_lr},
            ],
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
    step = state["step"] if resume else 0
    if resume:
        optimizer.load_state_dict(state["optimizer"])
        # Re-apply current CLI learning rates so cosine schedules take effect across blocks.
        if resolved_cfg.is_v2:
            n_mixers = max(1, len(resolved_cfg.mixer_layers))
            lr_map = {
                "g_state_base": args.loop_lr * args.g_state_mult,
                "g_mix_base": args.loop_lr,
                "mixer_gamma": args.loop_lr / math.sqrt(float(n_mixers)),
                "pass_rem_dk_norm": 0.4 * args.loop_lr,
                "bridge_2d": args.loop_lr,
                "loop_lora": args.loop_lr,
                "pi_qsa_lora": args.pi_lr,
            }
            for grp in optimizer.param_groups:
                gname = grp.get("group_name")
                if gname in lr_map:
                    grp["lr"] = lr_map[gname]
                    grp["base_lr"] = lr_map[gname]
        else:
            optimizer.param_groups[0]["lr"] = args.pi_lr
            optimizer.param_groups[1]["lr"] = args.loop_lr
    if state:
        rlvr.restore_rng(state["rng"])
    del state

    head_chunk = int(args.head_chunk) if args.head_chunk is not None else (256 if resolved_cfg.is_v2 else 128)
    ref_logprobs = None
    if args.kl_beta > 0.0 and args.ref_snapshot is not None:
        ref_logprobs = rlvr.compute_reference_logprobs(
            wrapper, bindings, groups, ref_snapshot=args.ref_snapshot, head_chunk=head_chunk
        )

    clip_low = args.gspo_clip_low if args.objective == "gspo" else args.grpo_clip_low
    clip_high = args.gspo_clip_high if args.objective == "gspo" else args.grpo_clip_high
    stats = rlvr.train_rlvr_update(
        bindings,
        groups,
        optimizer,
        policy=policy,
        arm=args.arm,
        step=step,
        objective=args.objective,
        efficiency_shaping=args.efficiency_shaping,
        behavioral_shaping=args.behavioral_shaping,
        v42b_shaping=v42b_shaping,
        group_weights=batch_group_weights,
        mini_batches=mini_batches,
        clip_low=clip_low,
        clip_high=clip_high,
        kl_beta=args.kl_beta,
        ref_logprobs=ref_logprobs,
        head_chunk=head_chunk,
        lam_prog_rl=args.lam_prog_rl,
        margin_prog_rl=args.margin_prog_rl,
        clip_groups=clip_groups,
        max_grad_norm=args.max_grad_norm,
        unlock_loop_step0=args.unlock_loop_step0,
    )
    if not stats["updated"]:
        tied_parity, tied_bias = parity_for_tied_groups(bindings, groups)
        stats.update(
            parity=tied_parity,
            mean_logp_bias=tied_bias,
            clip_fraction=0.0,
            mean_kl=0.0,
            loss=None,
            gradient_norm=0.0,
            grad_norm=0.0,
        )
    stats.update(
        gradient_norms_after_clip={"pi": clipped_norm(bindings.pi), "loop": clipped_norm(bindings.loop)},
        provenance=sorted(provenance),
        parent_policy=policy,
        step=step + int(stats.get("optimizer_steps", int(stats["updated"]))),
        pi_lr=args.pi_lr,
        loop_lr=args.loop_lr,
        kl_beta=args.kl_beta,
        prelude_unloaded=should_unload,
        vram_after_prelude_unload_bytes=vram_after_unload,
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
    if args.optimizer_state is not None:
        args.optimizer_state.parent.mkdir(parents=True, exist_ok=True)
        tmp_opt = args.optimizer_state.with_suffix(args.optimizer_state.suffix + ".tmp")
        shutil.copyfile(output / "trainer.pt", tmp_opt)
        tmp_opt.replace(args.optimizer_state)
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
    p.add_argument(
        "--behavioral-shaping",
        action="store_true",
        help="v4.2-Pi bounded anti-silence / anti-dup progress shaping (out_pen=0.0, [-0.12, +0.08])",
    )
    p.add_argument(
        "--v42b-shaping",
        action="store_true",
        help="v4.2b-Pi bounded shaping (prefix-dup bash, edit-then-verify +0.03, solved-only op-eff +0.05, [-0.14, +0.10])",
    )
    p.add_argument(
        "--mini-batches",
        type=int,
        default=1,
        help="Split active groups into N GSPO optimizer steps per block (default 1)",
    )
    p.add_argument("--gspo-clip-low", type=float, default=0.85, help="Lower GSPO sequence ratio clip bound")
    p.add_argument("--gspo-clip-high", type=float, default=1.15, help="Upper GSPO sequence ratio clip bound")
    p.add_argument("--grpo-clip-low", type=float, default=0.8, help="Lower GRPO token ratio clip bound")
    p.add_argument("--grpo-clip-high", type=float, default=1.2, help="Upper GRPO token ratio clip bound")
    p.add_argument("--pi-lr", type=float, default=2e-5, help="Learning rate for Pi QSA LoRA parameters")
    p.add_argument("--loop-lr", type=float, default=3e-6, help="Learning rate for Loop adapter parameters")
    p.add_argument("--g-state-mult", type=float, default=3.0, help="v4.2 g_state_base LR multiplier over --loop-lr")
    p.add_argument("--kl-beta", type=float, default=0.0, help="Optional KL regularization coefficient")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="Per-group gradient norm clip threshold")
    p.add_argument(
        "--lam-prog-rl",
        type=float,
        default=0.0,
        help="v4.2 T=3 Depth-Contrastive progressive margin weight on winning rollouts (e.g. 0.25)",
    )
    p.add_argument(
        "--margin-prog-rl",
        type=float,
        default=0.002,
        help="v4.2 Depth-Contrastive progressive margin in nats (default 0.002)",
    )
    p.add_argument(
        "--unlock-loop-step0",
        action="store_true",
        help="Update v4.2 loop bridge starting from RLVR step 0 (default: step > 0 for v1 compat)",
    )
    p.add_argument("--default-depth", type=int, default=None, help="Serving default num_passes in saved profile.json")
    p.add_argument("--head-chunk", type=int, default=None, help="Chunk size for LM head projection during replay")
    p.add_argument(
        "--ref-snapshot",
        type=Path,
        default=None,
        help="Reference snapshot for --kl-beta > 0 (defaults to --snapshot)",
    )
    p.add_argument(
        "--optimizer-state",
        type=Path,
        default=None,
        help="Optional persistent trainer/optimizer state (.pt) carried across alternating Colab blocks",
    )
    p.add_argument(
        "--unload-prelude",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Extract Prelude anchors under no_grad and free Prelude layers before backward (default: on for qwen4_fp8)",
    )
    p.add_argument(
        "--anchor-dir",
        type=Path,
        default=None,
        help="Optional scratch directory to spill extracted Prelude anchors to disk instead of CPU RAM",
    )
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
