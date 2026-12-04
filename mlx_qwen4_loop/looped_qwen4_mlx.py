"""Qwen4 text decoding on MLX with one recurrent/attention cache per logical visit."""

from __future__ import annotations

import copy
import fcntl
import json
import os
import re
import struct
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import ml_dtypes  # Registers bfloat16 with NumPy for safetensors' MLX reader.
import numpy as np
from mlx_lm.models.qwen4_exp import Model, ModelArgs
from mlx_lm.models.qwen4_exp.model import create_attention_mask, create_ssm_mask
from safetensors import safe_open

from . import BASES, TAPS, sidecar_metadata


def _rms(x):
    return mx.sqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + 1e-6)


def _match(y, x):
    return y * (_rms(x) / _rms(y))


class HCWorkspaceEntry(nn.Module):
    def __init__(self, weights, suppress=False):
        super().__init__()
        self.w = {k: v.astype(mx.float32) for k, v in weights.items()}
        self.suppress = suppress

    def __call__(self, anchor, previous):
        w = self.w
        a = anchor.reshape(*anchor.shape[:-1], *w["norm_a"].shape).astype(mx.float32)
        s = previous.reshape(a.shape).astype(mx.float32)
        u = (1 + w["norm_a"]) * a / _rms(a)
        v = mx.zeros_like(u) if self.suppress else (1 + w["norm_s"]) * s / _rms(s)
        z = mx.concatenate([v.reshape(anchor.shape), u.reshape(anchor.shape)], axis=-1) @ w["A"].T
        d = (z @ w["B"].T).reshape(a.shape)
        e = mx.sigmoid(z @ w["C"].T)[..., None]
        update = w["g_mix"] * _match(d, a)
        if not self.suppress:
            update = update + w["g_state"] * (_match(v, a) - a)
        return (a + e * update).reshape(anchor.shape).astype(anchor.dtype)


class HCCrossPassMixer(nn.Module):
    def __init__(self, weights, suppress=False):
        super().__init__()
        self.w = {k: v.astype(mx.float32) for k, v in weights.items()}
        self.suppress = suppress

    def __call__(self, current, previous):
        w = self.w
        x = current.reshape(*current.shape[:-1], *w["norm"].shape).astype(mx.float32)
        scale = 1 + w["norm"]
        zx = ((scale * x / _rms(x)).reshape(current.shape)) @ w["A"].T
        update = w["g_scale"] * x
        if not self.suppress:
            m = previous.reshape(x.shape).astype(mx.float32)
            zm = ((scale * m / _rms(m)).reshape(current.shape)) @ w["A"].T
            d = (zm @ w["B"].T).reshape(x.shape)
            zx = zx + zm
            update = update + w["g_carry"] * _match(d, x)
        return (x + mx.sigmoid(zx @ w["C"].T)[..., None] * update).reshape(current.shape).astype(current.dtype)


def loop_cd_hidden(final, reference, omega, rms_match):
    if omega == 0:
        return final
    x = final.reshape(*final.shape[:-1], 4, -1).astype(mx.float32)
    z = x + omega * (x - reference.reshape(x.shape).astype(mx.float32))
    if rms_match:
        z = _match(z, x)
    return z.reshape(final.shape).astype(final.dtype)


class AdditiveLinear(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.a, self.b = a.astype(mx.float32), b.astype(mx.float32)

    def __call__(self, x):
        y = self.base(x)
        delta = (x.astype(mx.float32) @ self.a.T) @ self.b.T
        return (y.astype(mx.float32) + delta).astype(y.dtype)


def visit_layer(layer, factors):
    """Clone only containers along the adapted paths. Quantized leaves stay shared."""
    if not factors:
        return layer
    result = copy.copy(layer)
    parents = {"": result}
    for path in sorted(factors):
        parent = result
        prefix = ""
        names = path.split(".")
        for name in names[:-1]:
            prefix = f"{prefix}.{name}" if prefix else name
            if prefix not in parents:
                parents[prefix] = copy.copy(getattr(parent, name))
                setattr(parent, name, parents[prefix])
            parent = parents[prefix]
        leaf = names[-1]
        a, b = factors[path]["A"], factors[path]["B"]
        setattr(parent, leaf, AdditiveLinear(getattr(parent, leaf), a, b))
    return result


class LoopedQwen4MLX(nn.Module):
    def __init__(self, base, meta, weights):
        super().__init__()
        self.base = base
        self.meta = meta
        self.T = meta["T"]
        self.order = ([(i, 1) for i in range(12)] +
                      [(i, p) for p in range(1, self.T + 1) for i in range(12, 28)] +
                      [(i, self.T) for i in range(28, 40)])
        factors = defaultdict(lambda: defaultdict(dict))
        for key, value in weights.items():
            if key.startswith("visits."):
                _, raw_visit, site = key.split(".", 2)
                name, field = site.rsplit(".", 1)
                factors[int(raw_visit)][name][field] = value
        self.layers = [visit_layer(base.layers[i], factors[v]) for v, (i, _) in enumerate(self.order)]
        self.entries, self.mixers = {}, {}
        for p in range(2, self.T + 1):
            for name in ("entry", *(f"mixers.{i}" for i in TAPS)):
                fields = dict(_under(weights, name))
                fields.update(_under(weights, f"pass.{p}.{name}"))
                if name == "entry":
                    self.entries[str(p)] = HCWorkspaceEntry(fields, meta["carry_suppressed"])
                else:
                    self.mixers[f"{p}_{name.split('.')[-1]}"] = HCCrossPassMixer(fields, meta["carry_suppressed"])

    def make_cache(self):
        banks = [self.base.make_cache() for _ in range(self.T)]
        return [banks[p - 1 if 12 <= i < 28 else 0][i] for i, p in self.order]

    def __call__(self, inputs, cache=None, input_embeddings=None):
        base = self.base.model
        h = base.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.order)
        if len(cache) != len(self.order):
            raise ValueError(f"T={self.T} needs {len(self.order)} independent layer caches")
        qsa = cache[base.first_attention]
        mask = create_attention_mask(h, cache=None if qsa is None else qsa[0])
        conv = create_ssm_mask(h, cache=cache[base.first_linear])
        h = mx.tile(h, (1, 1, base.hc))
        taps, previous = {}, {}
        anchor = first = previous_exit = None
        for v, (i, p) in enumerate(self.order):
            if self.T > 1:
                if i == 12:
                    if p == 1:
                        anchor = h
                    else:
                        previous_exit = h
                        if p == 2:
                            first = h
                        previous, taps = taps, {}
                        h = self.entries[str(p)](anchor, h)
                elif i in TAPS:
                    if p < self.T:
                        taps[i] = h
                    if p > 1:
                        h = self.mixers[f"{p}_{i}"](h, previous[i])
                elif i == 28:
                    ref = first if self.meta["loop_cd_ref"] == "first" else previous_exit
                    h = loop_cd_hidden(h, ref, self.meta["loop_cd_omega"], self.meta["loop_cd_rms_match"])
            h = self.layers[v](h, mask=mask, conv_mask=conv, cache=cache[v], ids=inputs)
        return self.base.lm_head(base.hyper_connection_mixer(h))


def _under(weights, prefix):
    return [(k[len(prefix) + 1:], v) for k, v in weights.items() if k.startswith(prefix + ".")]


# Both released packs contain affine-quantized Engram tables. Keep the table in
# its original safetensors files and bring only requested rows into MLX.
_TABLE = re.compile(r"\.ngram_embedding\.(?:shards\.)?(\d+)\.(weight|scales|biases)$")
_DTYPES = {"U32": "<u4", "BF16": "<u2", "F16": "<f2", "F32": "<f4"}


def _header(path):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError(f"Invalid safetensors header in {path}")
        tensors = json.loads(f.read(size))
        tensors.pop("__metadata__", None)
        return 8 + size, tensors


class HostTable:
    def __init__(self, parts, quant, width, scale=1.0):
        self.parts, self.quant, self.width, self.scale = parts, quant, width, scale
        self.ends = np.cumsum([p["weight"][0].shape[0] for p in parts])

    def gather(self, rows):
        shape = rows.shape
        idx = np.asarray(rows, dtype=np.int64).ravel()
        if not idx.size:
            return mx.zeros((*shape, self.width), mx.bfloat16)
        if idx.min() < 0 or idx.max() >= self.ends[-1]:
            raise IndexError("Engram row outside the checkpoint")
        shards = np.searchsorted(self.ends, idx, side="right")
        blocks, order = [], []
        for shard in np.unique(shards):
            positions = np.flatnonzero(shards == shard)
            local = idx[positions] - (self.ends[shard - 1] if shard else 0)
            arrays = {}
            for name, (mm, dtype) in self.parts[shard].items():
                a = mx.array(mm[local])
                arrays[name] = a.view(mx.bfloat16) if dtype == "BF16" else a
            w = arrays["weight"]
            if "scales" in arrays:
                q = self.quant[shard]
                w = mx.dequantize(w, arrays["scales"], arrays["biases"],
                                  group_size=q["group_size"], bits=q["bits"], mode=q.get("mode", "affine"))
            blocks.append(w)
            order.append(positions)
        combined = blocks[0] if len(blocks) == 1 else mx.concatenate(blocks)[mx.array(np.argsort(np.concatenate(order)))]
        if self.scale != 1.0:
            combined = combined * self.scale
        return combined.reshape(*shape, self.width)


class HostHead(nn.Module):
    def __init__(self, table, offset):
        super().__init__()
        self._table, self.offset = table, offset

    def __call__(self, rows):
        return self._table.gather(rows + self.offset)


def _base_path(model):
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    if model not in BASES:
        raise ValueError(f"Use a local pack or one of {tuple(BASES)}")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, revision=BASES[model], allow_patterns=[
        "config.json", "model.safetensors.index.json", "model-0*-of-*.safetensors"]))


def load_base(model, engram="mmap"):
    if engram not in ("mmap", "ram"):
        raise ValueError("Engram storage must be mmap or ram")
    root = _base_path(model)
    config = json.loads((root / "config.json").read_text())
    text = config["text_config"]
    if (config["model_type"], text["hidden_size"], text["hc_count"], text["num_hidden_layers"]) != (
            "qwen4_moe", 2048, 4, 40):
        raise ValueError("Expected an MLX Qwen4-35B-A3B checkpoint")
    base = Model(ModelArgs.from_dict(config))
    ple = base.layers[1].ple.ple_embedding
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    files = defaultdict(list)
    for key, filename in index.items():
        if not key.startswith(("vision_tower.", "model.visual.", "mtp.", "language_model.mtp.")):
            files[filename].append(key)
    weights, shards, specs, table_scale = {}, defaultdict(dict), {}, 1.0
    qcfg = config["quantization"]
    default = {k: qcfg[k] for k in ("bits", "group_size", "mode") if k in qcfg}
    for filename, names in files.items():
        path = root / filename
        start, hdr = _header(path)
        with safe_open(str(path), framework="mlx") as reader:
            for name in names:
                match = _TABLE.search(name)
                if match:
                    shard, part = int(match[1]), match[2]
                    info = hdr[name]
                    dtype = info["dtype"]
                    mm = np.memmap(path, mode="r", dtype=_DTYPES[dtype],
                                   offset=start + info["data_offsets"][0], shape=tuple(info["shape"]))
                    shards[shard][part] = (mm.copy() if engram == "ram" else mm, dtype)
                    specs[shard] = qcfg.get(name.rsplit(".", 1)[0], default)
                elif name.endswith(".ngram_embedding.weight_scale"):
                    table_scale = reader.get_tensor(name).item()
                else:
                    # Tell native sanitize that nested norms are zero-centered.
                    # Its usual layout detector looks at the Engram keys we mapped above.
                    key = ("model.language_model." + name[len("language_model.model."):]
                           if name.startswith("language_model.model.") else name)
                    weights[key] = reader.get_tensor(name)
    if sorted(shards) != list(range(len(shards))) or len(shards) not in (16, 128):
        raise ValueError("Incomplete Qwen4 Engram table")
    table = HostTable([shards[i] for i in range(len(shards))], specs, 128, table_scale)
    sizes = ple.head_vocab_sizes
    if sum(sizes) > table.ends[-1] or (len(shards) == 16 and list(table.ends) != list(np.cumsum(sizes))):
        raise ValueError("Engram row layout disagrees with the Qwen4 hash partitions")
    for parts in shards.values():
        if set(parts) != {"weight", "scales", "biases"} or len({a.shape[0] for a, _ in parts.values()}) != 1:
            raise ValueError("Incomplete affine Engram shard")
    ple.ngram_embedding = [HostHead(table, int(offset)) for offset in np.cumsum([0, *sizes[:-1]])]
    weights = base.sanitize(weights)

    def quantization(path, module):
        if not hasattr(module, "to_quantized") or f"{path}.scales" not in weights:
            return False
        return qcfg.get(path, qcfg.get("language_model." + path, default))

    nn.quantize(base, class_predicate=quantization)
    base.load_weights(list(weights.items()), strict=True)
    base.eval()
    mx.eval(base.parameters())
    return base


def load_model(model, sidecar, engram="mmap"):
    directory = os.open(sidecar, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_SH)
        meta = sidecar_metadata(sidecar)
        weights = mx.load(str(Path(sidecar) / "loop_adapter_mlx.safetensors"))
        if len(weights) != meta["tensor_count"]:
            raise ValueError("Wrong number of MLX sidecar tensors")
        mx.eval(weights)
    finally:
        os.close(directory)
    base = load_base(model, engram)
    if meta["T"] == 1 and not meta["pi_enabled"]:
        return base
    return LoopedQwen4MLX(base, meta, weights)
