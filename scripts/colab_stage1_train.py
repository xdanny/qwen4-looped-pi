#!/usr/bin/env python3
"""Fit the loop on verified Pi demonstrations and optionally warm-start the Pi adapter.

Supports both legacy `v1` (`--loop-recipe v1`, default) and Open-Channel `v4.2-Pi`
(`--loop-recipe v4.2`, Stage 1A zero-LoRA gate opening + Stage 1B concise-plan Pi warmup).

Examples:
  v1:
    python scripts/colab_stage1_train.py --demos latent_distill_off.jsonl --steps 100 \
        --train-pi-warmup --out-dir runs/s1-v1
  v4.2-Pi:
    python scripts/colab_stage1_train.py --loop-recipe v4.2 --demos data/v42_train.jsonl \
        --dev-demos data/v42_dev.jsonl --steps 60 --train-pi-warmup --pi-steps 35 \
        --out-dir runs/s1-v42
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from mlx_qwen4_loop.serve_mlx import TOKENIZER_FILES, NativeChat
from qwen4_looped_pi import fp8_kernels
from qwen4_looped_pi import training_sft as sft
from qwen4_looped_pi.colab_ledger import atomic_json
from qwen4_looped_pi.config import (
    BASE_REVISION,
    FP8_MODEL,
    FP8_REVISION,
    LoopedQwen4Config,
    ProfileManifest,
)
from qwen4_looped_pi.model import LoopedQwen4MoeWrapper

TOY_MODEL = "local/qwen4-loop-toy"
TOY_REVISION = "cadence40-width32-seed73-v2"
TOY_VOCAB = 97
COLAB_MODEL_DIR = Path("/content/models/Qwen4-35B-A3B-FP8")
_TRAINER_LOCK = threading.Lock()


def toy_configs(recipe: str = "v1", **overrides):
    """Keep the physical visit schedule, all four QSA taps, PLE and the Pi rank."""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    text = Qwen4MoeTextConfig(
        vocab_size=TOY_VOCAB,
        hidden_size=32,
        hc_count=4,
        hc_lowrank=4,
        num_hidden_layers=40,
        layer_types=["indexed_attention" if i % 4 == 3 else "linear_attention" for i in range(40)],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        indexer_head_dim=8,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        split_ngram_parts=2,
        make_ngram_vocab_size_divisible_by=8,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 1],
        },
    )
    text._attn_implementation = "eager"
    if str(recipe).lower() in ("v4.2", "v42", "v2", "qwen4_loop_pi_v2"):
        loop = LoopedQwen4Config.v42(
            hidden_size=32,
            entry_rank=4,
            mixer_rank=4,
            pi_lora_rank=4,
            pi_lora_alpha=8.0,
            **overrides,
        )
    else:
        loop = LoopedQwen4Config(
            hidden_size=32, entry_rank=4, mixer_rank=4, loop_lora_rank=4, loop_lora_alpha=8.0, **overrides
        )
    return text, loop


def load_model(
    mode,
    model_dir,
    renderer_hash,
    *,
    anchor_trimmed=False,
    loop_config: LoopedQwen4Config | None = None,
    recipe: str = "v1",
    config_overrides: dict | None = None,
):
    overrides = dict(config_overrides or {})
    if mode == "toy":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            text, default_loop = toy_configs(recipe=recipe, **overrides)
            cfg = loop_config if loop_config is not None else default_loop
            base = Qwen4MoeForCausalLM(text)
            if anchor_trimmed:
                base.model.embed_tokens = None
                for i in range(cfg.core_start):
                    base.model.layers[i] = None
            return LoopedQwen4MoeWrapper(
                base, cfg, base_model_id=TOY_MODEL, base_revision=TOY_REVISION, renderer_hash=renderer_hash
            )
    if not torch.cuda.is_available():
        raise RuntimeError("qwen4_fp8 requires CUDA. Use --mode toy for a CPU run.")
    if model_dir is None and (COLAB_MODEL_DIR / "model.safetensors.index.json").is_file():
        model_dir = COLAB_MODEL_DIR
    cfg = loop_config if loop_config is not None else LoopedQwen4Config.for_recipe(recipe, **overrides)
    base = fp8_kernels.load_qwen4_fp8(
        model_dir or FP8_MODEL,
        device="cuda",
        revision=FP8_REVISION,
        anchor_trimmed=anchor_trimmed,
        core_start=cfg.core_start,
    )
    if base.config._commit_hash != FP8_REVISION:
        raise ValueError(f"The FP8 checkpoint must match {FP8_REVISION}")
    return LoopedQwen4MoeWrapper(
        base, cfg, base_model_id=FP8_MODEL, base_revision=FP8_REVISION, renderer_hash=renderer_hash
    )


def renderer_id(mode):
    identity = {"native_assets": TOKENIZER_FILES, "toy_vocab": TOY_VOCAB if mode == "toy" else None}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def load_renderer(directory=None):
    if directory is None:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache("Qwen/Qwen4-35B-A3B", "encoding_qwen4.py", revision=BASE_REVISION)
        if isinstance(cached, str) and all((Path(cached).parent / k).is_file() for k in TOKENIZER_FILES):
            directory = Path(cached).parent
    return NativeChat(directory)


def load_snapshot(model, directory):
    profile = ProfileManifest.from_json(directory / "profile.json")
    named = directory / "adapter_model.safetensors"
    if named.exists():
        with named.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != profile.adapter_sha256:
                raise ValueError(f"Adapter SHA-256 mismatch for {named}")
        if profile.adapter_sha256 == profile.pi_sha256 and not (directory / "adapter.safetensors").exists():
            return model.load_adapters(named)
    return model.load_adapters(directory)


def verified_rows(paths):
    rows = []
    for path in paths:
        with Path(path).open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                # The collector filters on reward before writing its record.
                if row.get("reward", 1) != 1 or row.get("classification") == "transport_error":
                    continue
                if not row.get("task_id") or not row.get("messages"):
                    raise ValueError(f"Expected a collected demonstration in {path}")
                rows.append(row)
    return rows


def split_rows(rows, dev_file):
    if dev_file:
        dev = verified_rows([dev_file])
        train = rows
    else:
        tasks = sorted({r["task_id"] for r in rows}, key=lambda t: hashlib.sha256(t.encode()).digest())
        held_out = set(tasks[: max(1, len(tasks) // 10)])
        train = [r for r in rows if r["task_id"] not in held_out]
        dev = [r for r in rows if r["task_id"] in held_out]
    if not train or not dev or {r["task_id"] for r in train} & {r["task_id"] for r in dev}:
        raise ValueError(
            "Provide demonstrations from distinct training and held-out tasks for the carry gate"
        )
    return train, dev


def retention_examples():
    read = {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    call = {"id": "r1", "type": "function", "function": {"name": "read", "arguments": '{"path":"parser.py"}'}}
    return [
        {
            "messages": [
                {"role": "user", "content": "Write a Python function that adds two numbers."},
                {"role": "assistant", "content": "def add(a, b):\n    return a + b"},
            ]
        },
        {
            "tools": [read],
            "messages": [
                {"role": "user", "content": "Read parser.py and report its return value."},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "r1", "content": "def parse(): return 42"},
                {"role": "assistant", "content": "It returns 42."},
            ],
        },
        {
            "tools": [read],
            "messages": [
                {"role": "user", "content": "Implement quoted fields in parser.py. Inspect the file first."}
            ],
        },
    ]


def _compute_plan_edit_weights(renderer, ids: list[int], eligible: list[bool], w_plan: float, w_edit: float) -> list[float]:
    """Assign exact per-token Stage 1B CE weights: `w_plan` on visible pre-tool text, `w_edit` on edit/write calls."""
    weights = [1.0 if flag else 0.0 for flag in eligible]
    if w_plan == 1.0 and w_edit == 1.0:
        return weights
    call_open = getattr(renderer, "call_open", None)
    n = len(ids)
    i = 0
    while i < n:
        if not eligible[i]:
            i += 1
            continue
        j = i
        while j < n and eligible[j]:
            j += 1
        span_ids = ids[i:j]
        tc_offset = None
        if call_open is not None and call_open in span_ids:
            tc_offset = span_ids.index(call_open)
        span_text = renderer.decode(span_ids)
        if tc_offset is None:
            tc_pos = span_text.find("<tool_call>")
            if tc_pos >= 0:
                prefix_text = span_text[:tc_pos]
                tc_offset = len(renderer.tokenize_segment(prefix_text)) if prefix_text.strip() else 0
        if tc_offset is not None:
            if tc_offset > 0 and renderer.decode(span_ids[:tc_offset]).strip():
                for k in range(i, min(j, i + tc_offset)):
                    weights[k] = float(w_plan)
            if "<function=edit>" in span_text or "<function=write>" in span_text:
                for k in range(min(j, i + tc_offset), j):
                    weights[k] = float(w_edit)
        i = j
    return weights


def token_windows(
    renderer,
    row,
    window,
    *,
    retention=False,
    toy=False,
    max_seq_len=None,
    include_token_weights=False,
    w_plan=1.5,
    w_edit=1.5,
):
    """Score each eligible token once. Recompute from position zero through each scored window."""
    if window < 1:
        raise ValueError("The score window must be positive")
    messages = row.get("messages") or [{"role": "user", "content": row["prompt"]}]
    for msg in messages:
        if msg["role"] == "assistant" and (msg.get("reasoning_content") or msg.get("reasoning")):
            raise ValueError("Use the collector's stripped effort=off demonstrations")
    prompt_only = retention and messages[-1]["role"] != "assistant"
    ids, labels = renderer.encoder.render_tokens_and_labels(
        messages,
        row.get("tools"),
        reasoning_effort="off",
        add_generation_prompt=prompt_only,
    )
    eligible = [label != -100 for label in labels]
    if prompt_only:
        ids.append(min(renderer.end))
        eligible = [False] * (len(ids) - 1) + [True]

    raw_weights = None
    if include_token_weights and not retention:
        raw_weights = _compute_plan_edit_weights(renderer, ids, eligible, float(w_plan), float(w_edit))

    if toy:
        ids = [2 if i in renderer.end else 3 + i % (TOY_VOCAB - 3) for i in ids]
    if not any(eligible[1:]):
        raise ValueError("The demonstration has no assistant targets")
    for start in range(1, len(ids), window):
        stop = min(start + window, len(ids))
        selected = eligible[start:stop]
        if not any(selected):
            continue
        end = stop - selected[::-1].index(True)
        if max_seq_len is not None and end > max_seq_len:
            if start >= max_seq_len:
                break
            end = max_seq_len
            if not any(eligible[start:end]):
                break
        mask = [False] * start + eligible[start:end]
        out = {
            "input_ids": [ids[:end]],
            "assistant_mask": [mask if not retention else [False] * end],
            "retention_mask": [mask if retention else [False] * end],
        }
        if raw_weights is not None:
            w_slice = [0.0] * start + raw_weights[start:end]
            out["ce_weights"] = [w_slice]
        yield out


def _resolve_stop_token_ids(renderer, toy: bool) -> tuple[int, ...]:
    if toy:
        return (2,)
    ids: set[int] = set(int(x) for x in renderer.end)
    call_close = getattr(renderer, "call_close", None)
    if isinstance(call_close, int) and call_close >= 0:
        ids.add(call_close)
    return tuple(sorted(ids))


def stage_bindings(args, *, trimmed, loop_config: LoopedQwen4Config | None = None):
    recipe = getattr(args, "loop_recipe", "v1")
    overrides = {}
    if recipe == "v4.2" and loop_config is None:
        overrides = {
            "s_hat_mode": getattr(args, "s_hat_mode", "mul_ref_rms"),
            "pi_pass_mode": getattr(args, "pi_pass_mode", "final_pass_only"),
            "anchor_dropout": float(getattr(args, "anchor_dropout", 0.12)),
        }
    wrapper = load_model(
        args.mode,
        args.model_dir,
        renderer_id(args.mode),
        anchor_trimmed=trimmed,
        loop_config=loop_config,
        recipe=recipe,
        config_overrides=overrides,
    )
    kernel = hashlib.sha256(Path(fp8_kernels.__file__).read_bytes()).hexdigest()
    bindings = sft.bind_stage1(
        wrapper,
        quantization="fp8" if args.mode == "qwen4_fp8" else "toy-fp32",
        kernel_revision=f"{kernel}/{torch.__version__}/{transformers.__version__}/prefill-{args.window}",
    )
    if args.mode == "toy":
        forward = bindings.loop_hidden
        bindings.loop_hidden = lambda anchor, batch, depth, suppressed: forward(
            anchor.float(), batch, depth, suppressed
        )
    return bindings


def document_teacher(bindings, window):
    """Advance the native stock KV, GDN and PLE caches once per token of a single conversation."""
    model = bindings.model
    trunk = model.text_model
    workspaces, states = [], []
    seen = 0
    cache = None

    def capture(_layer, args):
        workspaces.append(args[0].detach().to(device="cpu", dtype=torch.bfloat16))

    def stock(batch):
        nonlocal seen, cache
        ids = batch["input_ids"]
        end = ids.shape[1]
        if end <= seen:
            raise ValueError("Stock prefill windows must advance within the conversation")
        handle = trunk.layers[model.loop_config.core_start].register_forward_pre_hook(capture)
        try:
            for start in range(seen, end, window):
                stop = min(start + window, end)
                positions = batch.get("position_ids")
                out = trunk(
                    input_ids=ids[:, start:stop],
                    attention_mask=batch["attention_mask"][:, :stop],
                    position_ids=positions[..., start:stop] if positions is not None else None,
                    cache=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                states.append(out.last_hidden_state.detach().cpu())
        finally:
            handle.remove()
        seen = end
        return torch.cat(workspaces, dim=1), torch.cat(states, dim=1).to(ids.device)

    return replace(bindings, stock=stock)


def make_anchors(args, directory, streams):
    directory_with_weights = args.model_dir or COLAB_MODEL_DIR
    tokenizer_dir = args.tokenizer_dir
    if tokenizer_dir is None and all(
        (directory_with_weights / name).is_file()
        and hashlib.sha256((directory_with_weights / name).read_bytes()).hexdigest() == expected
        for name, expected in TOKENIZER_FILES.items()
    ):
        tokenizer_dir = directory_with_weights
    renderer = load_renderer(tokenizer_dir)
    teacher = stage_bindings(args, trimmed=False)
    include_w = getattr(args, "loop_recipe", "v1") == "v4.2"
    w_plan = float(getattr(args, "w_plan", 1.5))
    w_edit = float(getattr(args, "w_edit", 1.5))
    paths = []
    for rows, retention in streams:
        stream_paths = []
        for row in rows:
            batches = token_windows(
                renderer,
                row,
                args.window,
                retention=retention,
                toy=args.mode == "toy",
                max_seq_len=getattr(args, "max_seq_len", None),
                include_token_weights=include_w,
                w_plan=w_plan,
                w_edit=w_edit,
            )
            stream_paths.extend(
                sft.produce_prelude_anchors(document_teacher(teacher, args.window), batches, directory)
            )
        paths.append(stream_paths)
    return paths, renderer


def release_memory(cuda):
    gc.collect()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@contextmanager
def publish_directory(destination):
    destination = Path(destination)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Choose a fresh output directory. {destination} already contains data.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".publishing-") as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        yield stage
        os.rename(stage, destination)


def alias_weights(source, alias):
    try:
        os.link(source, alias)
    except OSError:
        shutil.copyfile(source, alias)


def carry_result(report):
    if not all(math.isfinite(report[k]) for k in ("intact_ce", "carry_suppressed_ce", "max_hidden_delta")):
        raise FloatingPointError(f"Nonfinite held-out carry measurement: {report}")
    return {**report, "intact_better": report["intact_ce"] < report["carry_suppressed_ce"]}


def fit_loop(bindings, ce, retention, dev, steps):
    reports = []
    target = bindings

    with _TRAINER_LOCK:
        diagnose = sft.carry_diagnostic

        def gate(bindings, paths, depth=2):
            report = diagnose(bindings, paths, depth)
            if bindings is not target:
                return report
            report = carry_result(report)
            if not reports and not (report["intact_better"] and report["max_hidden_delta"] > 0):
                raise RuntimeError("Carry gate failed before LoRA unlock: " + json.dumps(report))
            reports.append(report)
            return report

        sft.carry_diagnostic = gate
        try:
            history = sft.train_stage1_loop(bindings, ce, retention, dev, steps=steps, lambda_kl=1.0)
        finally:
            sft.carry_diagnostic = diagnose
    for record in history:
        bridge_only = record["step"] <= math.ceil(steps * 0.2)
        record.update(
            substage="bridge" if bridge_only else "loop",
            bridge_lr=1e-4,
            lora_lr=0.0 if bridge_only else 3e-5,
            grad_clip=1.0,
            lambda_kl=1.0,
            teacher_bins=33,
        )
    return history, {"warmup": reports[0], "final": reports[-1]}


def with_pi(bindings):
    model = bindings.model

    def hidden(anchor, batch, depth, suppressed):
        return model.forward_from_anchors(
            anchor.to(model.lm_head.weight.dtype),
            attention_mask=batch["attention_mask"],
            position_ids=batch.get("position_ids"),
            num_passes=depth,
            pi_enabled=True,
            carry_suppressed=suppressed,
            loop_cd_omega=0.0,
            use_cache=False,
            return_logits=False,
        ).last_hidden_state

    return replace(bindings, loop_hidden=hidden)


def warm_pi(bindings, paths, count, previous_steps):
    model = bindings.model
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    model.pi.requires_grad_(True)
    model.train()
    opt = torch.optim.AdamW(model.pi.parameters(), lr=3e-5, weight_decay=0)
    history = []
    for step in range(count):
        start = time.monotonic()
        batch = sft._read_anchor(paths[step % len(paths)], bindings)
        opt.zero_grad(set_to_none=True)
        states = bindings.loop_hidden(batch["anchor"], batch, 2, False)
        loss, n = sft._objective(bindings, batch, states, "ce")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.pi.parameters(), 1.0, error_if_nonfinite=True)
        if not math.isfinite(loss.item()):
            raise FloatingPointError("Nonfinite Pi warmup loss")
        opt.step()
        dt = time.monotonic() - start
        print(
            f"[S1 pi_warmup {step+1:2d}/{count}] T=2 S={states.shape[1]:5d} tok={n:5d} "
            f"loss={float(loss.detach()):.4f} grad={float(norm):.3f} dt={dt:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        history.append(
            {
                "substage": "pi_warmup",
                "step": previous_steps + step + 1,
                "objective": "ce",
                "depth": 2,
                "scored_tokens": n,
                "loss": loss.item(),
                "gradient_norm": norm.item(),
                "pi_lr": 3e-5,
                "grad_clip": 1.0,
                "seconds": time.monotonic() - start,
            }
        )
    if not any(row["gradient_norm"] > 0 for row in history):
        raise RuntimeError("Pi warmup produced no policy gradient")
    return history


def write_snapshot(model, directory, history, carry, pi_enabled, *, default_depth=None):
    depth = default_depth if default_depth is not None else (3 if model.loop_config.is_v2 else 2)
    model.loop_config = replace(model.loop_config, pi_enabled=pi_enabled, num_passes=depth, anchor_dropout=0.0)
    if pi_enabled:
        model.save_adapters(directory, unified=True, include_pi=True)
        canonical = directory / "adapter.safetensors"
    else:
        model.save_adapters(directory, include_pi=not model.loop_config.is_v2)
        canonical = directory / "loop_adapter.safetensors"
    alias_weights(canonical, directory / "adapter_model.safetensors")
    with (directory / "stage1_metrics.jsonl").open("w") as stream:
        for record in history:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    atomic_json(directory / "carry_ablation.json", carry)


def run(args):
    recipe = getattr(args, "loop_recipe", "v1")
    if args.steps < 1 or args.window < 1 or (args.pi_steps is not None and args.pi_steps < 1):
        raise ValueError("Use positive step, window, and Pi step counts")
    if recipe == "v1" and args.steps < 2:
        raise ValueError("Use at least two loop steps and positive window and Pi step counts")

    train, dev = split_rows(verified_rows([args.demos, *args.off_wins]), args.dev_demos)
    if args.protocol or args.mode == "qwen4_fp8":
        protocol = args.protocol or ROOT / "configs/eval_protocol.json"
        pool = set(json.loads(protocol.read_text())["train_pool"])
        if outside := {r["task_id"] for r in train + dev} - pool:
            raise ValueError(f"Demonstrations outside the registered training pool: {sorted(outside)}")
    retention = retention_examples()
    retention_file = args.retention_file or args.demos.with_name("retention_prompts.jsonl")
    if args.retention_file or retention_file.is_file():
        with retention_file.open() as stream:
            retention.extend(json.loads(line) for line in stream if line.strip())
    if {r.get("task_id") for r in retention} & {r["task_id"] for r in dev}:
        raise ValueError("A held-out task also appears in the retention stream")
    if args.mode == "toy":
        torch.set_num_threads(1)

    with publish_directory(args.out_dir) as stage, tempfile.TemporaryDirectory() as scratch:
        (ce, kl, held), renderer = make_anchors(
            args, args.anchor_dir or scratch, [(train, False), (retention, True), (dev, False)]
        )
        cuda = args.mode == "qwen4_fp8"
        release_memory(cuda)
        torch.manual_seed(args.seed)
        random.Random(args.seed).shuffle(ce)

        init_cfg = None
        if getattr(args, "init_snapshot", None) is not None:
            init_cfg = ProfileManifest.from_json(args.init_snapshot / "profile.json").resolved_config()
        bindings = stage_bindings(args, trimmed=True, loop_config=init_cfg)
        if getattr(args, "init_snapshot", None) is not None:
            load_snapshot(bindings.model, args.init_snapshot)

        if recipe == "v4.2":
            stop_ids = _resolve_stop_token_ids(renderer, args.mode == "toy")
            phase = getattr(args, "stage1_phase", "both")
            history_1a: list[dict] = []
            carry_1a: dict = {}
            if phase in ("both", "1a"):
                history_1a, carry_1a = sft.train_stage1a_v42(
                    bindings,
                    ce,
                    kl,
                    held,
                    steps=args.steps,
                    grad_accum=args.grad_accum,
                    base_lr=args.base_lr,
                    g_state_mult=args.g_state_mult,
                    anchor_dropout=args.anchor_dropout,
                    lam_margin=args.lam_margin,
                    margin_carry=args.margin_carry,
                    lam_prog=args.lam_prog,
                    margin_prog=args.margin_prog,
                    lam_kl=args.lam_kl,
                    lam_stop=args.lam_stop,
                    stop_token_ids=stop_ids,
                    kl_topk=args.kl_topk,
                    head_chunk=args.head_chunk,
                    t3_prob=args.t3_prob,
                    eval_every=args.eval_every,
                    min_g_state=args.min_g_state,
                    min_carry_gain=args.min_carry_gain,
                    min_prog_gain=args.min_prog_gain,
                    enforce_hard_gate=args.hard_gate,
                    checkpoint_dir=args.checkpoint_dir,
                    save_every=args.save_every,
                )
                carry_1a["held_out_tasks"] = sorted({r["task_id"] for r in dev})
                write_snapshot(bindings.model, stage / "loop_only_s1", history_1a, carry_1a, False, default_depth=3)

            pi_history: list[dict] = []
            carry_1b: dict = {}
            if args.train_pi_warmup or phase == "1b":
                pi_steps = args.pi_steps or min(35, max(1, len(ce)))
                pi_history, carry_1b = sft.train_stage1b_pi_v42(
                    bindings,
                    ce,
                    held,
                    steps=pi_steps,
                    grad_accum=args.pi_grad_accum,
                    pi_lr=args.pi_lr,
                    bridge_lr=args.pi_bridge_lr,
                    depth=3,
                    lam_kl=args.pi_lam_kl,
                    lam_prog=args.pi_lam_prog,
                    margin_prog=args.margin_prog,
                    kl_topk=args.kl_topk,
                    head_chunk=args.head_chunk,
                    checkpoint_dir=args.checkpoint_dir,
                    save_every=args.save_every,
                )
                joint_carry = {
                    **carry_1a,
                    **carry_1b,
                    "held_out_tasks": sorted({r["task_id"] for r in dev}),
                }
                write_snapshot(
                    bindings.model,
                    stage / "joint_s1_warmup",
                    history_1a + pi_history,
                    joint_carry,
                    True,
                    default_depth=3,
                )
            return {
                "out_dir": str(args.out_dir),
                "loop_recipe": "v4.2",
                "steps": len(history_1a),
                "pi_steps": len(pi_history),
                "ce_windows": len(ce),
                "kl_windows": len(kl),
                "dev_windows": len(held),
                "carry": carry_1b.get("final", carry_1a.get("final", {})),
            }

        # Legacy v1 Stage 1 path (100% preserved).
        history, carry = fit_loop(bindings, ce, kl, held, args.steps)
        carry["held_out_tasks"] = sorted({r["task_id"] for r in dev})
        write_snapshot(bindings.model, stage / "loop_only_s1", history, carry, False, default_depth=2)
        pi_history = []
        if args.train_pi_warmup:
            joint = with_pi(bindings)
            pi_history = warm_pi(joint, ce, args.pi_steps or len(ce), args.steps)
            joint_report = carry_result(sft.carry_diagnostic(joint, held, depth=2))
            write_snapshot(
                joint.model,
                stage / "joint_s1_warmup",
                history + pi_history,
                {**carry, "loop_final": carry["final"], "final": joint_report},
                True,
                default_depth=2,
            )
    return {
        "out_dir": str(args.out_dir),
        "steps": args.steps,
        "pi_steps": len(pi_history),
        "ce_windows": len(ce),
        "kl_windows": len(kl),
        "dev_windows": len(held),
        "carry": carry,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("toy", "qwen4_fp8"), default="qwen4_fp8")
    p.add_argument("--loop-recipe", choices=("v1", "v4.2"), default="v1")
    p.add_argument("--stage1-phase", choices=("both", "1a", "1b"), default="both")
    p.add_argument("--init-snapshot", type=Path, default=None, help="Optional snapshot to resume/warm-start Stage 1B")
    p.add_argument(
        "--demos", "--sft-jsonl", required=True, type=Path, help="Collector's latent_distill_off.jsonl"
    )
    p.add_argument(
        "--off-wins", type=Path, action="append", default=[], help="Additional verified effort=off JSONL"
    )
    p.add_argument(
        "--dev-demos", type=Path, help="Held-out demonstrations. Defaults to a deterministic task split."
    )
    p.add_argument(
        "--protocol", type=Path, help="Registered training pool. FP8 defaults to configs/eval_protocol.json."
    )
    p.add_argument(
        "--retention-file", type=Path, help="Additional messages or prompt JSONL for stock-teacher KL"
    )
    p.add_argument("--model-dir", type=Path, help="Local copy of the pinned official FP8 checkpoint")
    p.add_argument("--tokenizer-dir", type=Path, help="Pinned Qwen4 native tokenizer assets")
    p.add_argument("--anchor-dir", type=Path, help="Keep reusable teacher anchors in this directory")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument(
        "--window",
        "--window-size",
        type=int,
        default=4096,
        help="Token positions per scoring window. Each forward includes the full preceding history.",
    )
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Optional cap on full conditioning length per window (prevents long-trajectory OOM on 80 GiB GPUs).",
    )
    p.add_argument(
        "--steps", type=int, default=100, help="Loop steps (v1: 100; v4.2 Stage 1A: 60)"
    )
    p.add_argument("--train-pi-warmup", action="store_true")
    p.add_argument("--pi-steps", type=int, help="Pi-only CE steps (v4.2 Stage 1B: 35).")
    p.add_argument("--seed", type=int, default=73)
    # Open-Channel v4.2-Pi Stage 1A / 1B hyperparameters
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--base-lr", type=float, default=1.5e-4)
    p.add_argument("--g-state-mult", type=float, default=16.0)
    p.add_argument("--anchor-dropout", type=float, default=0.12)
    p.add_argument("--lam-margin", type=float, default=0.6)
    p.add_argument("--margin-carry", type=float, default=0.005)
    p.add_argument("--lam-prog", type=float, default=0.6)
    p.add_argument("--margin-prog", type=float, default=0.003)
    p.add_argument("--lam-kl", type=float, default=0.12)
    p.add_argument("--lam-stop", type=float, default=0.15)
    p.add_argument("--kl-topk", type=int, default=64)
    p.add_argument("--head-chunk", type=int, default=256)
    p.add_argument("--t3-prob", type=float, default=0.75)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--min-g-state", type=float, default=0.030)
    p.add_argument("--min-carry-gain", type=float, default=0.006)
    p.add_argument("--min-prog-gain", type=float, default=0.001)
    p.add_argument("--hard-gate", action="store_true", help="Abort Stage 1A if Hard Gate 1A fails")
    p.add_argument("--s-hat-mode", choices=("mul_ref_rms", "rms_match"), default="mul_ref_rms")
    p.add_argument("--pi-pass-mode", choices=("final_pass_only", "all_passes"), default="final_pass_only")
    p.add_argument("--pi-lr", type=float, default=1.2e-4)
    p.add_argument("--pi-grad-accum", type=int, default=2)
    p.add_argument("--pi-bridge-lr", type=float, default=0.0)
    p.add_argument("--pi-lam-kl", type=float, default=0.10)
    p.add_argument("--pi-lam-prog", type=float, default=0.4)
    p.add_argument("--w-plan", type=float, default=1.5)
    p.add_argument("--w-edit", type=float, default=1.5)
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory for durable intermediate snapshots")
    p.add_argument("--save-every", type=int, default=10, help="Save durable intermediate snapshot every N steps")
    args = p.parse_args(argv)
    print(json.dumps(run(args), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
