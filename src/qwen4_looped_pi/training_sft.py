"""Stage 1. Cache stock Prelude states and fit the loop (v1 and Open-Channel v4.2-Pi Stage 1A/1B)."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from .head_optim import DetachedProgressiveHeadLoss, chunked_seq_nll_and_topk, make_causal_labels


@dataclass
class Stage1Bindings:
    """The stock callback returns (Prelude workspace, final normalized stock hidden states).

    loop_hidden(anchor, batch, depth, carry_suppressed) returns normalized student states,
    before the shared frozen head. Neither callback may trim the conditioning prefix.
    """

    model: torch.nn.Module
    stock: Callable
    loop_hidden: Callable
    head: Callable
    bridge: tuple
    lora: tuple
    identity: dict
    workspace_width: int = 8192
    loop_forward: Callable | None = None


def bind_stage1(wrapper, *, quantization, kernel_revision):
    def stock(batch):
        # Capture the stock input to layer core_start in the very forward that produces the teacher.
        captured = []
        handle = wrapper.text_model.layers[wrapper.loop_config.core_start].register_forward_pre_hook(
            lambda _layer, args: captured.append(args[0])
        )
        try:
            hidden = wrapper.text_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch.get("position_ids"),
                use_cache=False,
            ).last_hidden_state
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected one stock Core entry")
        return captured[0], hidden

    def loop_hidden(anchor, batch, depth, suppressed):
        return wrapper.forward_from_anchors(
            anchor,
            attention_mask=batch["attention_mask"],
            position_ids=batch.get("position_ids"),
            num_passes=depth,
            carry_suppressed=suppressed,
            pi_enabled=False,
            loop_cd_omega=0.0,
            use_cache=False,
            return_logits=False,
        ).last_hidden_state

    def loop_forward(
        anchor,
        batch,
        depth,
        *,
        pi_enabled=False,
        anchor_only=False,
        anchor_dropout=None,
        force_carry=False,
        return_coda_from_exits=(),
        coda_exit_pi_enabled=False,
    ):
        target_dtype = wrapper.lm_head.weight.dtype if wrapper.lm_head is not None else anchor.dtype
        return wrapper.forward_from_anchors(
            anchor.to(dtype=target_dtype),
            attention_mask=batch["attention_mask"],
            position_ids=batch.get("position_ids"),
            num_passes=depth,
            pi_enabled=pi_enabled,
            anchor_only=anchor_only,
            anchor_dropout=anchor_dropout,
            force_carry=force_carry,
            loop_cd_omega=0.0,
            use_cache=False,
            return_logits=False,
            return_coda_from_exits=return_coda_from_exits,
            coda_exit_pi_enabled=coda_exit_pi_enabled,
        )

    bridge = wrapper.bridge_parameters() if hasattr(wrapper, "bridge_parameters") else (
        *wrapper.loop.entry.parameters(), *wrapper.loop.mixers.parameters()
    )
    lora = wrapper.loop_lora_parameters() if hasattr(wrapper, "loop_lora_parameters") else (
        *wrapper.loop.core_lora.parameters(), *wrapper.loop.coda_lora.parameters()
    )
    return Stage1Bindings(
        wrapper,
        stock,
        loop_hidden,
        wrapper.lm_head,
        bridge,
        lora,
        dict(
            base_revision=wrapper.base_revision,
            quantization=quantization,
            kernel_revision=kernel_revision,
            renderer_hash=wrapper.renderer_hash,
        ),
        wrapper.loop_config.hidden_size * wrapper.loop_config.hc_count,
        loop_forward=loop_forward,
    )


def load_wrapper(model_id, revision, renderer_hash, device, adapters=None, *, anchor_trimmed=False, config=None):
    from .config import FP8_MODEL, ProfileManifest
    from .model import LoopedQwen4MoeWrapper

    resolved_config = config
    if adapters and resolved_config is None:
        src = Path(adapters)
        profile_path = src if src.suffix == ".json" else (src if src.is_dir() else src.parent) / "profile.json"
        if profile_path.is_file():
            resolved_config = ProfileManifest.from_json(profile_path).resolved_config()

    if model_id == FP8_MODEL or model_id.endswith("-FP8"):
        from .fp8_kernels import load_qwen4_fp8

        core_start = resolved_config.core_start if resolved_config is not None else 12
        base = load_qwen4_fp8(
            model_id, revision=revision, device=device, anchor_trimmed=anchor_trimmed, core_start=core_start
        )
    else:
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map={"": device}
        )
    wrapper = LoopedQwen4MoeWrapper(
        base,
        config=resolved_config,
        base_model_id=model_id,
        base_revision=revision,
        renderer_hash=renderer_hash,
    )
    if adapters:
        wrapper.load_adapters(adapters)
    return wrapper


def load_factory(name):
    module, function = name.split(":", 1)
    return getattr(importlib.import_module(module), function)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        try:
            torch.save(value, out)
            out.flush()
            os.fsync(out.fileno())
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def _identity(bindings):
    keys = ("base_revision", "quantization", "kernel_revision", "renderer_hash")
    if not all(bindings.identity.get(k) for k in keys):
        raise ValueError(f"Provide a pinned anchor identity containing {keys}")
    return json.dumps(bindings.identity, sort_keys=True, allow_nan=False)


def _cache_key(batch, identity):
    h = hashlib.sha256(identity.encode())
    for name, value in sorted(batch.items()):
        h.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _prepare(batch):
    keys = {
        "input_ids",
        "assistant_mask",
        "retention_mask",
        "attention_mask",
        "position_ids",
        "document_ids",
        "ce_weights",
    }
    values = {k: torch.as_tensor(v) for k, v in batch.items() if k in keys}
    ids = values["input_ids"]
    if ids.ndim != 2 or ids.shape[1] < 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Provide complete [batch, sequence] token IDs")
    attention = values.setdefault("attention_mask", torch.ones_like(ids, dtype=torch.bool)).bool()
    for name in ("attention_mask", "assistant_mask", "document_ids", "retention_mask"):
        if name in values and values[name].shape != ids.shape:
            raise ValueError(f"{name} shape differs from input_ids")
    if "ce_weights" in values:
        w = values["ce_weights"].float()
        if w.shape != ids.shape:
            raise ValueError("ce_weights shape differs from input_ids")
        values["ce_weights"] = w
    if "document_ids" in values:
        for doc, mask in zip(values["document_ids"], attention):
            if doc[mask].unique().numel() > 1:
                raise ValueError("Packed documents require validated recurrent state resets")
    if "assistant_mask" not in values:
        raise ValueError("Assistant token mask required, including tool arguments and excluding tool results")
    values.setdefault("retention_mask", attention)
    return values


def _score_mask(batch, kind):
    attention = batch["attention_mask"].bool()
    mask = batch["assistant_mask" if kind == "ce" else "retention_mask"].bool()
    return mask[:, 1:] & attention[:, 1:] & attention[:, :-1]


def _bins(logits, ids):
    logits = logits.float()
    logz = logits.logsumexp(-1, keepdim=True)
    top = logits.gather(-1, ids) - logz
    tail = logits.scatter(-1, ids, float("-inf")).logsumexp(-1, keepdim=True) - logz
    return torch.cat((top, tail), dim=-1)


@torch.no_grad()
def produce_prelude_anchors(bindings, batches, output, *, head_chunk=128):
    """Write content-addressed BF16 anchor shards and stock top-32 plus residual mass."""
    identity = _identity(bindings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(bindings.model.parameters()).device
    paths = []
    bindings.model.eval()
    for batch in batches:
        inputs = _prepare(batch)
        key = _cache_key(inputs, identity)
        path = output / (key + ".safetensors")
        paths.append(path)
        if path.exists():
            with safe_open(path, framework="pt") as cached:
                if cached.metadata() != {"identity": identity, "key": key}:
                    raise ValueError("Anchor cache identity mismatch")
            continue
        inputs = {k: v.to(device) for k, v in inputs.items()}
        workspace, stock = bindings.stock(inputs)
        if (
            workspace.shape != (*inputs["input_ids"].shape, bindings.workspace_width)
            or stock.shape[:2] != workspace.shape[:2]
        ):
            raise ValueError("Unexpected stock Prelude or final hidden shape")
        hidden = stock[:, :-1][_score_mask(inputs, "kl")]
        indices, probs = [], []
        for block in hidden.split(head_chunk):
            logits = bindings.head(block).float()
            if logits.shape[-1] <= 32:
                raise ValueError("33-bin retention requires a vocabulary larger than 32")
            ids = logits.topk(32, dim=-1).indices
            indices.append(ids.int().cpu())
            probs.append(_bins(logits, ids).exp().cpu())
        tensors = {k: v.detach().contiguous().cpu().clone() for k, v in inputs.items()}
        tensors.update(
            anchor=workspace.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            teacher_ids=torch.cat(indices) if indices else torch.empty((0, 32), dtype=torch.int32),
            teacher_probs=torch.cat(probs) if probs else torch.empty((0, 33), dtype=torch.float32),
        )
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
            try:
                save_file(tensors, tmp.name, metadata={"identity": identity, "key": key})
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    return paths


def _read_anchor(path, bindings):
    with safe_open(path, framework="pt") as f:
        if f.metadata()["identity"] != _identity(bindings):
            raise ValueError("Teacher and student backbone/renderer identities differ")
    device = next(iter(bindings.bridge)).device
    return {k: v.to(device) for k, v in load_file(path).items()}


def _objective(bindings, batch, hidden, kind, head_chunk=128):
    mask = _score_mask(batch, kind)
    n = int(mask.sum())
    if not n:
        raise ValueError(f"Empty {kind} supervision mask")
    states = hidden[:, :-1][mask]
    labels = batch["input_ids"][:, 1:][mask]

    def ce(x, y):
        return F.cross_entropy(bindings.head(x).float(), y.long(), reduction="sum")

    def kl(x, j, p):
        logq = _bins(bindings.head(x), j.long())
        return (torch.special.xlogy(p, p) - p * logq.masked_fill(p == 0, 0.0)).sum()

    terms = []
    for i in range(0, n, head_chunk):
        sl = slice(i, i + head_chunk)
        fn, args = (
            (ce, (states[sl], labels[sl]))
            if kind == "ce"
            else (kl, (states[sl], batch["teacher_ids"][sl], batch["teacher_probs"][sl]))
        )
        terms.append(checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args))
    return torch.stack(terms).sum() / n, n


@torch.no_grad()
def carry_diagnostic(bindings, paths, depth=2):
    if not paths:
        raise ValueError("A held-out diagnostic stream is required")
    scores, ntokens, max_delta = [0.0, 0.0], 0, 0.0
    bindings.model.eval()
    for path in paths:
        batch = _read_anchor(path, bindings)
        hs = [bindings.loop_hidden(batch["anchor"], batch, depth, flag) for flag in (False, True)]
        max_delta = max(max_delta, float((hs[0] - hs[1]).abs().max()))
        for i, hidden in enumerate(hs):
            loss, n = _objective(bindings, batch, hidden, "ce")
            scores[i] += float(loss) * n
        ntokens += n
    return dict(
        depth=depth,
        intact_ce=scores[0] / ntokens,
        carry_suppressed_ce=scores[1] / ntokens,
        max_hidden_delta=max_delta,
        scored_tokens=ntokens,
    )


def train_stage1_loop(
    bindings, ce_paths, retention_paths, dev_paths, *, steps, output=None, lambda_kl=1.0, export_dir=None
):
    if steps < 1 or not ce_paths or not retention_paths or not dev_paths:
        raise ValueError("Stage 1 requires positive steps and CE, retention, and development streams")
    if set(map(Path, dev_paths)) & set(map(Path, [*ce_paths, *retention_paths])):
        raise ValueError("Carry diagnostic stream overlaps training")
    bridge, lora = list(bindings.bridge), list(bindings.lora)
    if not bridge or not lora or set(map(id, bridge)) & set(map(id, lora)):
        raise ValueError("Provide separate loop bridge and loop LoRA parameter sets")
    bindings.model.requires_grad_(False)
    for p in bridge:
        p.requires_grad_(True)
    optim = torch.optim.AdamW([{"params": bridge, "lr": 1e-4}, {"params": lora, "lr": 3e-5}], weight_decay=0)
    warm = math.ceil(steps * 0.2)
    cursor = {"ce": 0, "kl": 0}
    history = []
    warm_gradient = False
    for step in range(steps):
        if step == warm:
            for p in lora:
                p.requires_grad_(True)
        bindings.model.train()
        kind = "kl" if step % 4 == 3 else "ce"
        # In eight post-warmup updates each objective visits both horizons evenly.
        post = step - warm
        depth = 2 if post < 0 else 2 + (post % 2 ^ (post // 4) % 2)
        paths = ce_paths if kind == "ce" else retention_paths
        batch = _read_anchor(paths[cursor[kind] % len(paths)], bindings)
        cursor[kind] += 1
        start = time.monotonic()
        optim.zero_grad(set_to_none=True)
        hidden = bindings.loop_hidden(batch["anchor"], batch, depth, False)
        loss, n = _objective(bindings, batch, hidden, kind)
        loss = loss * (lambda_kl if kind == "kl" else 1.0)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(bridge + lora, 1.0, error_if_nonfinite=True)
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError("Nonfinite supervised loss")
        if step < warm and float(norm) > 0.0:
            warm_gradient = True
        if float(norm) > 0.0:
            optim.step()
        record = dict(
            step=step + 1,
            objective=kind,
            depth=depth,
            scored_tokens=n,
            examples=hidden.shape[0],
            loss=float(loss.detach()),
            gradient_norm=float(norm),
            seconds=time.monotonic() - start,
        )
        if step + 1 in (warm, steps):
            record["carry"] = carry_diagnostic(bindings, dev_paths, depth)
            print(
                f"[S1 carry @ step {step+1}/{steps}] {record['carry']}",
                file=sys.stderr,
                flush=True,
            )
            if step + 1 == warm and (not warm_gradient or record["carry"]["max_hidden_delta"] == 0):
                raise RuntimeError("Bridge warmup produced no measurable dependence on previous-pass state")
        print(
            f"[S1 step {step+1:3d}/{steps}] kind={kind} T={depth} S={hidden.shape[1]:5d} tok={n:5d} "
            f"loss={record['loss']:.4f} grad={record['gradient_norm']:.3f} dt={record['seconds']:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        history.append(record)
        if output and step + 1 in (warm, steps):
            names = set(map(id, bridge + lora))
            atomic_torch(
                output,
                dict(
                    stage=1,
                    step=step + 1,
                    adapter={
                        k: v.detach().cpu() for k, v in bindings.model.named_parameters() if id(v) in names
                    },
                    optimizer=optim.state_dict(),
                    identity=bindings.identity,
                    history=history,
                ),
            )
    if export_dir is not None:
        directory = Path(export_dir)
        directory.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=directory.parent, prefix=".stage1-"))
        try:
            bindings.model.save_adapters(tmp)
            os.rename(tmp, directory)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
    return history


# ==============================================================================
# Open-Channel v4.2-Pi Stage 1A (Zero-LoRA Phase A) & Stage 1B (Pi QSA Warmup)
# ==============================================================================


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def _clip_per_group(clip_groups: dict[str, list[torch.nn.Parameter]], max_norm: float = 1.0) -> dict[str, float]:
    norms: dict[str, float] = {}
    for name, params in clip_groups.items():
        active = [p for p in params if p.grad is not None]
        if active:
            norms[name] = float(torch.nn.utils.clip_grad_norm_(active, max_norm, error_if_nonfinite=True))
        else:
            norms[name] = 0.0
    return norms


def _v42_forward(bindings: Stage1Bindings, batch: dict, depth: int, **kwargs):
    if bindings.loop_forward is not None:
        return bindings.loop_forward(batch["anchor"], batch, depth, **kwargs)
    hidden = bindings.loop_hidden(batch["anchor"], batch, depth, bool(kwargs.get("anchor_only", False)))
    return type("Out", (), {"last_hidden_state": hidden, "extra_coda_hiddens": None})()


@torch.no_grad()
def carry_diagnostic_v42(
    bindings: Stage1Bindings,
    paths: Sequence[Path | str],
    *,
    head_chunk: int = 256,
    pi_enabled: bool = False,
    min_g_state: float = 0.030,
    min_carry_gain: float = 0.006,
    min_prog_gain: float = 0.001,
) -> dict[str, float | bool | int]:
    """Held-out v4.2-Pi carry & progressive-depth gate measuring `d=1`, `T=2`, `T=3`, and gate openness."""
    if not paths:
        raise ValueError("A held-out diagnostic stream is required")
    bindings.model.eval()
    nll_sums = {"d1": 0.0, "t2": 0.0, "t3": 0.0}
    total_tokens = 0
    max_delta = 0.0

    for path in paths:
        batch = _read_anchor(path, bindings)
        mask = _score_mask(batch, "ce")
        n = int(mask.sum().item())
        if n == 0:
            continue
        labels = make_causal_labels(batch["input_ids"], mask)
        targets = labels[:, 1:]

        out_d1 = _v42_forward(bindings, batch, 2, pi_enabled=pi_enabled, anchor_only=True, anchor_dropout=0.0)
        out_t2 = _v42_forward(bindings, batch, 2, pi_enabled=pi_enabled, anchor_only=False, anchor_dropout=0.0)
        out_t3 = _v42_forward(bindings, batch, 3, pi_enabled=pi_enabled, anchor_only=False, anchor_dropout=0.0)

        max_delta = max(max_delta, float((out_t3.last_hidden_state - out_d1.last_hidden_state).abs().max().item()))
        for key, hidden in (
            ("d1", out_d1.last_hidden_state),
            ("t2", out_t2.last_hidden_state),
            ("t3", out_t3.last_hidden_state),
        ):
            res = chunked_seq_nll_and_topk(hidden[:, :-1], targets, bindings.head, chunk_size=head_chunk)
            nll_sums[key] += float(res["token_mean_nll"].item()) * n
        total_tokens += n

    if total_tokens == 0:
        raise ValueError("Held-out dev stream has zero scored assistant tokens")
    nll_d1 = nll_sums["d1"] / total_tokens
    nll_t2 = nll_sums["t2"] / total_tokens
    nll_t3 = nll_sums["t3"] / total_tokens
    carry_gain_t2 = nll_d1 - nll_t2
    carry_gain_t3 = nll_d1 - nll_t3
    prog_gain_t3 = nll_t2 - nll_t3
    gates = (
        bindings.model.gate_diagnostics()
        if hasattr(bindings.model, "gate_diagnostics")
        else {"mean_abs_tanh_g_state_base": 0.0, "max_abs_tanh_g_state_base": 0.0}
    )
    mean_g = float(gates.get("mean_abs_tanh_g_state_base", 0.0))
    gate_passed = (
        mean_g >= float(min_g_state)
        and carry_gain_t3 >= float(min_carry_gain)
        and prog_gain_t3 >= float(min_prog_gain)
        and max_delta > 0.0
    )
    return {
        "depth": 3,
        "nll_d1": nll_d1,
        "nll_t2": nll_t2,
        "nll_t3": nll_t3,
        "intact_ce": nll_t3,
        "carry_suppressed_ce": nll_d1,
        "carry_gain_t2": carry_gain_t2,
        "carry_gain_t3": carry_gain_t3,
        "prog_gain_t3": prog_gain_t3,
        "max_hidden_delta": max_delta,
        "scored_tokens": total_tokens,
        "gate_passed": gate_passed,
        "intact_better": carry_gain_t3 > 0.0,
        **gates,
    }


def _select_microbatch_depth(mb_idx: int, grad_accum: int, t3_prob: float) -> int:
    """Deterministic depth schedule matching `t3_prob` (e.g. 75% T=3 / 25% T=2 across grad_accum=4)."""
    if t3_prob <= 0.0:
        return 2
    if t3_prob >= 1.0:
        return 3
    # Ensure exact 25% T=2 / 75% T=3 on grad_accum=4: mb 0 -> T=2, mb 1,2,3 -> T=3.
    t2_count = max(1, int(round((1.0 - float(t3_prob)) * grad_accum))) if grad_accum > 1 else 0
    if grad_accum > 1:
        return 2 if (mb_idx % grad_accum) < t2_count else 3
    return 2 if (mb_idx % 4) == 0 else 3


def train_stage1a_v42(
    bindings: Stage1Bindings,
    ce_paths: Sequence[Path | str],
    retention_paths: Sequence[Path | str],
    dev_paths: Sequence[Path | str],
    *,
    steps: int = 60,
    grad_accum: int = 4,
    base_lr: float = 1.5e-4,
    g_state_mult: float = 16.0,
    weight_decay: float = 0.01,
    warmup_steps: int = 5,
    anchor_dropout: float = 0.12,
    lam_margin: float = 0.6,
    margin_carry: float = 0.005,
    lam_prog: float = 0.6,
    margin_prog: float = 0.003,
    lam_kl: float = 0.12,
    lam_stop: float = 0.15,
    stop_token_ids: Sequence[int] = (),
    kl_topk: int = 64,
    head_chunk: int = 256,
    t3_prob: float = 0.75,
    eval_every: int = 20,
    min_g_state: float = 0.030,
    min_carry_gain: float = 0.006,
    min_prog_gain: float = 0.001,
    enforce_hard_gate: bool = False,
    exact_prev_baseline: bool = False,
    output: str | Path | None = None,
    export_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    save_every: int = 10,
) -> tuple[list[dict], dict]:
    """Open-Channel v4.2-Pi Stage 1A: Zero-LoRA Phase A bridge opening (`T=2/3` mixed)."""
    if steps < 1 or grad_accum < 1 or not ce_paths or not dev_paths:
        raise ValueError("Stage 1A requires positive steps/grad_accum and non-empty CE and dev streams")
    if set(map(Path, dev_paths)) & set(map(Path, [*ce_paths, *retention_paths])):
        raise ValueError("Carry diagnostic stream overlaps training")

    wrapper = bindings.model
    wrapper.requires_grad_(False)
    param_groups, clip_groups = wrapper.build_v42_param_groups(
        base_lr=base_lr,
        g_state_mult=g_state_mult,
        pi_lr=0.0,
        weight_decay=weight_decay,
        freeze_bridge=False,
        freeze_pi=True,
        freeze_loop_lora=True,
    )
    if not param_groups:
        raise ValueError("No trainable v4.2 bridge parameters found for Stage 1A")
    optim = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    head_loss = DetachedProgressiveHeadLoss(
        chunk_size=head_chunk,
        kl_topk=kl_topk,
        lam_ce=1.0,
        lam_margin=lam_margin,
        margin_carry=margin_carry,
        lam_prog=lam_prog,
        margin_prog=margin_prog,
        lam_kl=lam_kl,
        lam_stop=lam_stop,
        stop_token_ids=stop_token_ids,
        reduction="token_mean",
    )

    ce_cursor = 0
    ret_cursor = 0
    mb_counter = 0
    history: list[dict] = []
    eval_reports: list[dict] = []
    best_carry = -math.inf
    best_bridge_state: dict[str, torch.Tensor] | None = None

    for step in range(steps):
        lr_mult = _cosine_lr_multiplier(step, steps, warmup_steps)
        for group in optim.param_groups:
            group["lr"] = group["base_lr"] * lr_mult

        wrapper.train()
        optim.zero_grad(set_to_none=True)
        t0 = time.monotonic()

        step_loss = 0.0
        step_ce = 0.0
        step_kl = 0.0
        step_stop = 0.0
        step_m_d1 = 0.0
        step_m_prev = 0.0
        step_tokens = 0
        depths_used: list[int] = []

        for mb in range(grad_accum):
            depth = _select_microbatch_depth(mb_counter, grad_accum, t3_prob)
            mb_counter += 1
            depths_used.append(depth)
            batch = _read_anchor(ce_paths[ce_cursor % len(ce_paths)], bindings)
            ce_cursor += 1
            mask = _score_mask(batch, "ce")
            labels = make_causal_labels(batch["input_ids"], mask)

            need_exits = [1]
            if depth >= 3 and lam_prog > 0.0 and not exact_prev_baseline:
                need_exits.append(2)

            out = _v42_forward(
                bindings,
                batch,
                depth,
                pi_enabled=False,
                anchor_only=False,
                anchor_dropout=anchor_dropout,
                return_coda_from_exits=tuple(need_exits),
                coda_exit_pi_enabled=False,
            )
            h_final = out.last_hidden_state
            h_d1 = out.extra_coda_hiddens.get(1) if out.extra_coda_hiddens else None
            h_prev = None
            if depth >= 3 and lam_prog > 0.0:
                if exact_prev_baseline:
                    with torch.no_grad():
                        h_prev = _v42_forward(
                            bindings, batch, 2, pi_enabled=False, anchor_only=False, anchor_dropout=0.0
                        ).last_hidden_state.detach()
                elif out.extra_coda_hiddens:
                    h_prev = out.extra_coda_hiddens.get(2)

            metrics = head_loss.backward(
                h_final,
                labels,
                bindings.head,
                h_d1=h_d1,
                h_prev=h_prev,
                lam_prog=lam_prog if depth >= 3 else 0.0,
                loss_scale=1.0 / float(grad_accum),
            )
            del out, h_final, h_d1, h_prev
            step_loss += metrics["loss"] / float(grad_accum)
            step_ce += metrics["ce"] / float(grad_accum)
            step_kl += metrics["kl"] / float(grad_accum)
            step_stop += metrics["stop_kl"] / float(grad_accum)
            step_m_d1 += metrics["margin_d1"] / float(grad_accum)
            step_m_prev += metrics["margin_prev"] / float(grad_accum)
            step_tokens += int(metrics["scored_tokens"])

        # Optional lightweight inline retention KL accumulated into the SAME step (never standalone lam_kl=1.0!).
        ret_kl_val = 0.0
        if retention_paths and lam_kl > 0.0:
            rbatch = _read_anchor(retention_paths[ret_cursor % len(retention_paths)], bindings)
            ret_cursor += 1
            rmask = _score_mask(rbatch, "kl")
            if bool(rmask.any()):
                rlabels = torch.full_like(rbatch["input_ids"], -100, dtype=torch.long)
                rout = _v42_forward(bindings, rbatch, 3, pi_enabled=False, anchor_only=False, anchor_dropout=0.0)
                rmetrics = head_loss.backward(
                    rout.last_hidden_state,
                    rlabels,
                    bindings.head,
                    teacher_ids=rbatch["teacher_ids"],
                    teacher_probs=rbatch["teacher_probs"],
                    kl_mask=rmask,
                    lam_ce=0.0,
                    lam_margin=0.0,
                    lam_prog=0.0,
                    lam_kl=lam_kl,
                    lam_stop=0.0,
                    loss_scale=0.25,
                )
                ret_kl_val = rmetrics["kl"]
                del rout

        if not math.isfinite(step_loss):
            raise FloatingPointError(f"Nonfinite Stage 1A loss at step {step + 1}: {step_loss}")

        group_norms = _clip_per_group(clip_groups, max_norm=1.0)
        total_norm = math.sqrt(sum(v * v for v in group_norms.values()))
        if total_norm > 0.0:
            optim.step()

        gates = wrapper.gate_diagnostics()
        record: dict = {
            "substage": "stage1a_v42",
            "step": step + 1,
            "depths": depths_used,
            "scored_tokens": step_tokens,
            "loss": step_loss,
            "ce": step_ce,
            "kl": step_kl,
            "retention_kl": ret_kl_val,
            "stop_kl": step_stop,
            "margin_d1": step_m_d1,
            "margin_prev": step_m_prev,
            "lr_mult": lr_mult,
            "g_state_lr": optim.param_groups[0]["lr"],
            "gradient_norm": total_norm,
            "group_grad_norms": group_norms,
            "seconds": time.monotonic() - t0,
            **gates,
        }

        should_eval = ((step + 1) % max(1, eval_every) == 0) or (step + 1 == steps)
        if should_eval:
            report = carry_diagnostic_v42(
                bindings,
                dev_paths,
                head_chunk=head_chunk,
                pi_enabled=False,
                min_g_state=min_g_state,
                min_carry_gain=min_carry_gain,
                min_prog_gain=min_prog_gain,
            )
            report["step"] = step + 1
            record["carry"] = report
            eval_reports.append(report)
            if report["carry_gain_t3"] > best_carry:
                best_carry = float(report["carry_gain_t3"])
                best_bridge_state = {
                    k: v.detach().cpu().clone()
                    for k, v in wrapper._adapter_tensors().items()
                    if k.startswith("loop.")
                }
            print(
                f"[S1A-v42 eval @ step {step+1}/{steps}] carry_t3={report['carry_gain_t3']:+.5f} "
                f"prog_t3={report['prog_gain_t3']:+.5f} |tanh(gs)|={report['mean_abs_tanh_g_state_base']:.4f} "
                f"gate={report['gate_passed']}",
                file=sys.stderr,
                flush=True,
            )

        print(
            f"[S1A-v42 step {step+1:3d}/{steps}] T={depths_used} tok={step_tokens:5d} "
            f"loss={step_loss:.4f} ce={step_ce:.4f} m1={step_m_d1:.4f} m2={step_m_prev:.4f} "
            f"|tanh(gs)|={gates['mean_abs_tanh_g_state_base']:.4f} grad={total_norm:.3f} dt={record['seconds']:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        history.append(record)

        if output and should_eval:
            atomic_torch(
                output,
                dict(
                    stage="1a_v42",
                    step=step + 1,
                    adapter={k: v.detach().cpu() for k, v in wrapper._adapter_tensors().items() if k.startswith("loop.")},
                    optimizer=optim.state_dict(),
                    identity=bindings.identity,
                    history=history,
                ),
            )
        if checkpoint_dir is not None and (should_eval or (save_every > 0 and (step + 1) % save_every == 0)):
            cdir = Path(checkpoint_dir) / f"step_{step + 1:04d}"
            cdir.parent.mkdir(parents=True, exist_ok=True)
            ctmp = Path(tempfile.mkdtemp(dir=cdir.parent, prefix=f".step_{step + 1:04d}-"))
            try:
                saved_cfg = wrapper.loop_config
                wrapper.loop_config = replace(saved_cfg, pi_enabled=False, num_passes=3, anchor_dropout=0.0)
                wrapper.save_adapters(ctmp, include_pi=False)
                wrapper.loop_config = saved_cfg
                with (ctmp / "stage1_metrics.jsonl").open("w") as sf:
                    for rec in history:
                        sf.write(json.dumps(rec, allow_nan=False) + "\n")
                if should_eval:
                    (ctmp / "carry_ablation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
                if cdir.exists():
                    shutil.rmtree(cdir)
                os.rename(ctmp, cdir)
                print(f"[S1A-v42 saved] {cdir}", file=sys.stderr, flush=True)
            finally:
                if ctmp.exists():
                    shutil.rmtree(ctmp)

    # Restore best held-out bridge checkpoint if an intermediate eval beat the final step.
    if best_bridge_state is not None:
        target = wrapper._adapter_tensors()
        with torch.no_grad():
            for k, v in best_bridge_state.items():
                target[k].copy_(v.to(device=target[k].device, dtype=target[k].dtype))
        wrapper._cache_owner = object()
        wrapper._zero_versions.clear()

    final_report = carry_diagnostic_v42(
        bindings,
        dev_paths,
        head_chunk=head_chunk,
        pi_enabled=False,
        min_g_state=min_g_state,
        min_carry_gain=min_carry_gain,
        min_prog_gain=min_prog_gain,
    )
    if enforce_hard_gate and not final_report["gate_passed"]:
        raise RuntimeError(f"Hard Gate 1A failed: {json.dumps(final_report)}")

    if export_dir is not None:
        directory = Path(export_dir)
        directory.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=directory.parent, prefix=".stage1a-"))
        try:
            wrapper.save_adapters(tmp, include_pi=False)
            os.rename(tmp, directory)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)

    summary = {"evaluations": eval_reports, "best_carry_gain_t3": best_carry, "final": final_report}
    return history, summary


def train_stage1b_pi_v42(
    bindings: Stage1Bindings,
    ce_paths: Sequence[Path | str],
    dev_paths: Sequence[Path | str],
    *,
    steps: int = 35,
    grad_accum: int = 2,
    pi_lr: float = 1.2e-4,
    bridge_lr: float = 0.0,
    weight_decay: float = 0.01,
    warmup_steps: int = 3,
    depth: int = 3,
    lam_kl: float = 0.10,
    lam_prog: float = 0.4,
    margin_prog: float = 0.003,
    kl_topk: int = 64,
    head_chunk: int = 256,
    export_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    save_every: int = 10,
) -> tuple[list[dict], dict]:
    """Open-Channel v4.2-Pi Stage 1B: Concise-plan Pi QSA LoRA warmup (`final_pass_only`)."""
    if steps < 1 or grad_accum < 1 or not ce_paths or not dev_paths:
        raise ValueError("Stage 1B requires positive steps/grad_accum and non-empty CE and dev streams")

    wrapper = bindings.model
    pre_report = carry_diagnostic_v42(bindings, dev_paths, head_chunk=head_chunk, pi_enabled=False)

    wrapper.requires_grad_(False)
    freeze_bridge = float(bridge_lr) <= 0.0
    param_groups, clip_groups = wrapper.build_v42_param_groups(
        base_lr=max(float(bridge_lr), 0.0),
        g_state_mult=10.0 if not freeze_bridge else 1.0,
        pi_lr=pi_lr,
        weight_decay=weight_decay,
        freeze_bridge=freeze_bridge,
        freeze_pi=False,
        freeze_loop_lora=True,
    )
    if not param_groups:
        raise ValueError("No trainable Pi parameters found for Stage 1B")
    optim = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    head_loss = DetachedProgressiveHeadLoss(
        chunk_size=head_chunk,
        kl_topk=kl_topk,
        lam_ce=1.0,
        lam_margin=0.0,
        lam_prog=0.0 if freeze_bridge else lam_prog,
        margin_prog=margin_prog,
        lam_kl=lam_kl,
        lam_stop=0.0,
        reduction="token_mean",
    )

    cursor = 0
    history: list[dict] = []
    for step in range(steps):
        lr_mult = _cosine_lr_multiplier(step, steps, warmup_steps)
        for group in optim.param_groups:
            group["lr"] = group["base_lr"] * lr_mult

        wrapper.train()
        optim.zero_grad(set_to_none=True)
        t0 = time.monotonic()
        step_loss = step_ce = step_kl = 0.0
        step_tokens = 0

        for _ in range(grad_accum):
            batch = _read_anchor(ce_paths[cursor % len(ce_paths)], bindings)
            cursor += 1
            mask = _score_mask(batch, "ce")
            labels = make_causal_labels(batch["input_ids"], mask)
            ce_w = batch["ce_weights"][:, 1:] if "ce_weights" in batch else None

            h_ref = None
            if lam_kl > 0.0:
                # Stage 1A T=3 (Pi disabled) provides the exact anchor distribution to prevent drift.
                with torch.no_grad():
                    h_ref = _v42_forward(
                        bindings, batch, depth, pi_enabled=False, anchor_only=False, anchor_dropout=0.0
                    ).last_hidden_state.detach()

            need_exits = (2,) if (not freeze_bridge and lam_prog > 0.0 and depth >= 3) else ()
            out = _v42_forward(
                bindings,
                batch,
                depth,
                pi_enabled=True,
                anchor_only=False,
                anchor_dropout=0.0,
                return_coda_from_exits=need_exits,
                coda_exit_pi_enabled=True,
            )
            h_prev = out.extra_coda_hiddens.get(2) if out.extra_coda_hiddens else None
            metrics = head_loss.backward(
                out.last_hidden_state,
                labels,
                bindings.head,
                h_teacher=h_ref,
                h_prev=h_prev,
                ce_weights=ce_w,
                loss_scale=1.0 / float(grad_accum),
            )
            del out, h_ref, h_prev
            step_loss += metrics["loss"] / float(grad_accum)
            step_ce += metrics["ce"] / float(grad_accum)
            step_kl += metrics["kl"] / float(grad_accum)
            step_tokens += int(metrics["scored_tokens"])

        if not math.isfinite(step_loss):
            raise FloatingPointError(f"Nonfinite Stage 1B loss at step {step + 1}: {step_loss}")

        group_norms = _clip_per_group(clip_groups, max_norm=1.0)
        total_norm = math.sqrt(sum(v * v for v in group_norms.values()))
        if total_norm > 0.0:
            optim.step()

        record = {
            "substage": "stage1b_pi_v42",
            "step": step + 1,
            "depth": depth,
            "scored_tokens": step_tokens,
            "loss": step_loss,
            "ce": step_ce,
            "kl": step_kl,
            "pi_lr": pi_lr * lr_mult,
            "bridge_lr": bridge_lr * lr_mult,
            "gradient_norm": total_norm,
            "group_grad_norms": group_norms,
            "seconds": time.monotonic() - t0,
        }
        print(
            f"[S1B-v42 step {step+1:3d}/{steps}] T={depth} tok={step_tokens:5d} "
            f"loss={step_loss:.4f} ce={step_ce:.4f} kl={step_kl:.4f} grad={total_norm:.3f} dt={record['seconds']:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        history.append(record)
        if checkpoint_dir is not None and save_every > 0 and ((step + 1) % save_every == 0 or (step + 1) == steps):
            cdir = Path(checkpoint_dir) / f"pi_step_{step + 1:04d}"
            cdir.parent.mkdir(parents=True, exist_ok=True)
            ctmp = Path(tempfile.mkdtemp(dir=cdir.parent, prefix=f".pi_step_{step + 1:04d}-"))
            try:
                saved_cfg = wrapper.loop_config
                wrapper.loop_config = replace(saved_cfg, pi_enabled=True, num_passes=depth, anchor_dropout=0.0)
                wrapper.save_adapters(ctmp, unified=True, include_pi=True)
                wrapper.loop_config = saved_cfg
                with (ctmp / "stage1_metrics.jsonl").open("w") as sf:
                    for rec in history:
                        sf.write(json.dumps(rec, allow_nan=False) + "\n")
                if cdir.exists():
                    shutil.rmtree(cdir)
                os.rename(ctmp, cdir)
                print(f"[S1B-v42 saved] {cdir}", file=sys.stderr, flush=True)
            finally:
                if ctmp.exists():
                    shutil.rmtree(ctmp)

    if not any(r["gradient_norm"] > 0.0 for r in history):
        raise RuntimeError("Stage 1B Pi warmup produced no policy gradient")

    post_report = carry_diagnostic_v42(bindings, dev_paths, head_chunk=head_chunk, pi_enabled=True)
    pre_gain = float(pre_report["carry_gain_t3"])
    post_gain = float(post_report["carry_gain_t3"])
    retention_ratio = (post_gain / pre_gain) if pre_gain > 1e-8 else (1.0 if post_gain >= pre_gain else 0.0)
    post_report["carry_retention_ratio"] = retention_ratio

    if export_dir is not None:
        directory = Path(export_dir)
        directory.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=directory.parent, prefix=".stage1b-"))
        try:
            wrapper.save_adapters(tmp, unified=True, include_pi=True)
            os.rename(tmp, directory)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)

    return history, {"pre_stage1b": pre_report, "final": post_report, "carry_retention_ratio": retention_ratio}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", help="module:function returning Stage1Bindings")
    from .config import BASE_MODEL, BASE_REVISION, FP8_MODEL, FP8_REVISION

    parser.add_argument("--model", default=FP8_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--renderer-hash")
    parser.add_argument("--kernel-revision")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quantization")
    sub = parser.add_subparsers(dest="action", required=True)
    produce = sub.add_parser("anchors")
    produce.add_argument(
        "--batches", required=True, help="JSONL of tokenized, assistant-masked full-prefix documents"
    )
    produce.add_argument("--output", required=True)
    train = sub.add_parser("train")
    for key in ("ce", "retention", "dev"):
        train.add_argument("--" + key, nargs="+", required=True)
    train.add_argument(
        "--export-dir", help="Serving-ready adapter directory for the Stage 2 initial snapshot"
    )
    train.add_argument("--steps", type=int, required=True)
    train.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.factory:
        bindings = load_factory(args.factory)()
    else:
        if not args.renderer_hash or not args.kernel_revision:
            parser.error("Supply --renderer-hash and --kernel-revision for the stock loader")
        revision = args.revision or {FP8_MODEL: FP8_REVISION, BASE_MODEL: BASE_REVISION}.get(args.model)
        if not revision:
            parser.error("A custom model requires a pinned --revision")
        quant = args.quantization or ("fp8" if args.model.endswith("-FP8") else "bf16")
        bindings = bind_stage1(
            load_wrapper(
                args.model, revision, args.renderer_hash, args.device, anchor_trimmed=args.action == "train"
            ),
            quantization=quant,
            kernel_revision=args.kernel_revision,
        )
    if args.action == "anchors":
        with open(args.batches) as source:
            for path in produce_prelude_anchors(bindings, map(json.loads, source), args.output):
                print(path)
    else:
        print(
            json.dumps(
                train_stage1_loop(
                    bindings,
                    args.ce,
                    args.retention,
                    args.dev,
                    steps=args.steps,
                    output=args.output,
                    export_dir=args.export_dir
                    or (str(args.output) + ".adapters" if hasattr(bindings.model, "save_adapters") else None),
                )
            )
        )
