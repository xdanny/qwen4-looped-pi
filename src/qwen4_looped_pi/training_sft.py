"""Stage 1. Cache stock Prelude states and fit the loop on assistant CE and 33-bin teacher KL."""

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
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint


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


def bind_stage1(wrapper, *, quantization, kernel_revision):
    def stock(batch):
        # Capture the stock input to layer 12 in the very forward that produces the teacher.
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

    return Stage1Bindings(
        wrapper,
        stock,
        loop_hidden,
        wrapper.lm_head,
        (*wrapper.loop.entry.parameters(), *wrapper.loop.mixers.parameters()),
        (*wrapper.loop.core_lora.parameters(), *wrapper.loop.coda_lora.parameters()),
        dict(
            base_revision=wrapper.base_revision,
            quantization=quantization,
            kernel_revision=kernel_revision,
            renderer_hash=wrapper.renderer_hash,
        ),
        wrapper.loop_config.hidden_size * wrapper.loop_config.hc_count,
    )


def load_wrapper(model_id, revision, renderer_hash, device, adapters=None, *, anchor_trimmed=False):
    from .config import FP8_MODEL
    from .model import LoopedQwen4MoeWrapper

    if model_id == FP8_MODEL or model_id.endswith("-FP8"):
        from .fp8_kernels import load_qwen4_fp8

        base = load_qwen4_fp8(model_id, revision=revision, device=device, anchor_trimmed=anchor_trimmed)
    else:
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map={"": device}
        )
    wrapper = LoopedQwen4MoeWrapper(
        base, base_model_id=model_id, base_revision=revision, renderer_hash=renderer_hash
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
    keys = {"input_ids", "assistant_mask", "retention_mask", "attention_mask", "position_ids", "document_ids"}
    values = {k: torch.as_tensor(v) for k, v in batch.items() if k in keys}
    ids = values["input_ids"]
    if ids.ndim != 2 or ids.shape[1] < 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Provide complete [batch, sequence] token IDs")
    attention = values.setdefault("attention_mask", torch.ones_like(ids, dtype=torch.bool)).bool()
    for name in ("attention_mask", "assistant_mask", "document_ids", "retention_mask"):
        if name in values and values[name].shape != ids.shape:
            raise ValueError(f"{name} shape differs from input_ids")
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
            teacher_ids=torch.cat(indices),
            teacher_probs=torch.cat(probs),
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
