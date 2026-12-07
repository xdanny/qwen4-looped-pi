"""Qwen4 text decoding on MLX with one recurrent/attention cache per logical visit."""

from __future__ import annotations

import copy
import fcntl
import json
import os
import re
import struct
from collections import defaultdict
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen4_exp import Model, ModelArgs
from mlx_lm.models.qwen4_exp.layers import _keep_last
from mlx_lm.models.qwen4_exp.model import create_attention_mask, create_ssm_mask

from . import BASES, TAPS, sidecar_metadata
from .projections import AdditiveLinear, fuse_inputs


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
        return self._compute(anchor, previous, self.w, self.suppress)

    @staticmethod
    @partial(mx.compile, shapeless=True)
    def _compute(anchor, previous, w, suppress):
        a = mx.unflatten(anchor, -1, (4, -1)).astype(mx.float32)
        s = mx.unflatten(previous, -1, (4, -1)).astype(mx.float32)
        u = (1 + w["norm_a"]) * a / _rms(a)
        v = mx.zeros_like(u) if suppress else (1 + w["norm_s"]) * s / _rms(s)
        z = mx.concatenate([v.flatten(-2), u.flatten(-2)], axis=-1) @ w["A"].T
        d = mx.unflatten(z @ w["B"].T, -1, (4, -1))
        e = mx.sigmoid(z @ w["C"].T)[..., None]
        update = w["g_mix"] * _match(d, a)
        if not suppress:
            update = update + w["g_state"] * (_match(v, a) - a)
        return (a + e * update).flatten(-2).astype(anchor.dtype)


class HCCrossPassMixer(nn.Module):
    def __init__(self, weights, suppress=False):
        super().__init__()
        self.w = {k: v.astype(mx.float32) for k, v in weights.items()}
        self.suppress = suppress

    def __call__(self, current, previous):
        return self._compute(current, previous, self.w, self.suppress)

    @staticmethod
    @partial(mx.compile, shapeless=True)
    def _compute(current, previous, w, suppress):
        x = mx.unflatten(current, -1, (4, -1)).astype(mx.float32)
        scale = 1 + w["norm"]
        zx = (scale * x / _rms(x)).flatten(-2) @ w["A"].T
        update = w["g_scale"] * x
        if not suppress:
            m = mx.unflatten(previous, -1, (4, -1)).astype(mx.float32)
            zm = (scale * m / _rms(m)).flatten(-2) @ w["A"].T
            d = mx.unflatten(zm @ w["B"].T, -1, (4, -1))
            zx = zx + zm
            update = update + w["g_carry"] * _match(d, x)
        return (x + mx.sigmoid(zx @ w["C"].T)[..., None] * update).flatten(-2).astype(current.dtype)


class TitusEntry(nn.Module):
    def __init__(self, weights, meta):
        super().__init__()
        self.w = weights
        self.match_state = meta["s_hat_mode"] == "rms_match"
        self.match_delta = meta["delta_rms_match"]

    def __call__(self, anchor, previous):
        return self._compute(anchor, previous, self.w, self.match_state, self.match_delta)

    @staticmethod
    @partial(mx.compile, shapeless=True)
    def _compute(anchor, previous, w, match_state, match_delta):
        a = mx.unflatten(anchor, -1, (4, -1)).astype(mx.float32)
        s = mx.unflatten(previous, -1, (4, -1)).astype(mx.float32)
        na, ns = (a / _rms(a)) * (1 + w["norm_a"]), (s / _rms(s)) * (1 + w["norm_s"])
        state = _match(ns, a) if match_state else ns * _rms(a)
        u = mx.concatenate((ns.flatten(-2), na.flatten(-2)), axis=-1)
        delta = mx.unflatten((u @ w["A"].T) @ w["B"].T, -1, (4, -1))
        if match_delta:
            delta = _match(delta, a)
        return (a + w["g_state"] * (state - a) + w["g_mix"] * delta).flatten(-2).astype(anchor.dtype)


class TitusMixer(nn.Module):
    def __init__(self, weights, meta):
        super().__init__()
        self.w = weights
        self.match_delta = meta["delta_rms_match"]

    def __call__(self, current, previous):
        return self._compute(current, previous, self.w, self.match_delta)

    @staticmethod
    @partial(mx.compile, shapeless=True)
    def _compute(current, previous, w, match_delta):
        x = mx.unflatten(current, -1, (4, -1)).astype(mx.float32)
        m = mx.unflatten(previous, -1, (4, -1)).astype(mx.float32)
        nm = ((m / _rms(m)) * (1 + w["norm"])).flatten(-2)
        delta = mx.unflatten((nm @ w["A"].T) @ w["B"].T, -1, (4, -1))
        if match_delta:
            delta = _match(delta, x)
        return (x + w["delta_kappa"] * x + w["gamma"] * delta).flatten(-2).astype(current.dtype)


@partial(mx.compile, shapeless=True)
def loop_cd_hidden(final, reference, omega, rms_match, rms_mode="per_stream", outlier_thresh=0.0, token_mask=None):
    if omega == 0:
        return final
    x = mx.unflatten(final, -1, (4, -1)).astype(mx.float32)
    z = x + omega * (x - mx.unflatten(reference, -1, (4, -1)).astype(mx.float32))
    if outlier_thresh:
        axes = -1 if rms_mode == "per_stream" else (-2, -1)
        sigma = mx.sqrt(mx.square(x).mean(axes, keepdims=True) + 1e-6)
        clean = mx.abs(x) <= outlier_thresh * sigma
        if rms_match:
            count = mx.maximum(clean.sum(axes, keepdims=True), 1)
            def clean_rms(values):
                return mx.sqrt(mx.square(values * clean).sum(axes, keepdims=True) / count + 1e-6)
            z = z * (clean_rms(x) / clean_rms(z))
        z = mx.where(clean, z, x)
    elif rms_match:
        if rms_mode == "per_stream":
            z = _match(z, x)
        else:
            z = mx.unflatten(_match(z.flatten(-2), x.flatten(-2)), -1, (4, -1))
    if token_mask is not None:
        z = mx.where(token_mask[..., None, None], z, x)
    return z.flatten(-2).astype(final.dtype)


def tool_span_mask(ids, cache, delimiters):
    """Whether to guide the next prediction after consuming each input token."""
    opening, closing = delimiters
    outside = True if cache is None or cache[-1] is None else cache[-1]
    if ids.shape[1] == 1:
        # Decode needs only the new token and the preceding state, both on device.
        mask = (ids != opening) & ((ids == closing) | outside)
    else:
        offset = mx.arange(1, ids.shape[1] + 1)
        opened = mx.cummax(mx.where(ids == opening, offset, 0), axis=1)
        closed = mx.cummax(mx.where(ids == closing, offset, 0), axis=1)
        mask = mx.where(opened == closed, outside, closed > opened)
    if cache is not None:
        # TurnCache restores this slot along with the first GDN layer's recurrent state.
        cache[-1] = mask[:, -1:]
    return mask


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
    def __init__(self, base, meta, weights, *, fuse_projections=False, tool_delimiters=(248058, 248059)):
        super().__init__()
        self.base = base
        self.meta = meta
        self.T = meta["T"]
        self.tool_delimiters = tool_delimiters
        self.cd_omega = meta["loop_cd_omega"] if self.T > 1 else 0.0
        self.guarded = self.cd_omega != 0.0 and meta.get("loop_cd_guard_tool_calls", False)
        self.cd_uses_first = self.cd_omega != 0.0 and meta["loop_cd_ref"] == "first"
        self.anchor_only = meta.get("anchor_only", False)
        self.tap_source = meta.get("mixer_source", "layer_tap") == "layer_tap"
        self.mixer_layers = tuple(meta.get("mixer_layers", TAPS))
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
        if fuse_projections:
            packed_bases = {}
            self.layers = [fuse_inputs(layer, packed_bases) for layer in self.layers]
        self.entries, self.mixers = {}, {}
        bridges = {k: v.astype(mx.float32) for k, v in weights.items() if not k.startswith("visits.")}
        for p in range(2, self.T + 1):
            if self.anchor_only:
                continue
            for name in ("entry", *(f"mixers.{i}" for i in self.mixer_layers)):
                fields = dict(_under(bridges, name))
                fields.update(_under(bridges, f"pass.{p}.{name}"))
                if name == "entry":
                    self.entries[str(p)] = (TitusEntry(fields, meta) if meta.get("bridge_recipe") == "titus"
                                            else HCWorkspaceEntry(fields, meta["carry_suppressed"]))
                else:
                    mixer = (TitusMixer(fields, meta) if meta.get("bridge_recipe") == "titus"
                             else HCCrossPassMixer(fields, meta["carry_suppressed"]))
                    self.mixers[f"{p}_{name.split('.')[-1]}"] = mixer

    def make_cache(self):
        banks = [self.base.make_cache() for _ in range(self.T)]
        if self.guarded:
            banks[0][0].cache.append(None)
        return [banks[p - 1 if 12 <= i < 28 else 0][i] for i, p in self.order]

    def __call__(self, inputs, cache=None, input_embeddings=None):
        base = self.base.model
        h = base.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.order)
        if len(cache) != len(self.order):
            raise ValueError(f"T={self.T} needs {len(self.order)} independent layer caches")
        token_mask = tool_span_mask(inputs, cache[0], self.tool_delimiters) if self.guarded else None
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
                        if p == 2 and self.cd_uses_first:
                            first = h
                        previous, taps = taps, {}
                        h = anchor if self.anchor_only else self.entries[str(p)](anchor, h)
                elif i in self.mixer_layers and not self.anchor_only:
                    if self.tap_source and p < self.T:
                        taps[i] = h
                    if p > 1:
                        h = self.mixers[f"{p}_{i}"](h, previous[i] if self.tap_source else previous_exit)
                elif i == 28 and self.cd_omega:
                    ref = first if self.cd_uses_first else previous_exit
                    h = loop_cd_hidden(h, ref, self.cd_omega, self.meta["loop_cd_rms_match"],
                                       self.meta.get("loop_cd_rms_mode", "per_stream"),
                                       self.meta.get("loop_cd_outlier_thresh", 0.0), token_mask)
            h = self.layers[v](h, mask=mask, conv_mask=conv, cache=cache[v], ids=inputs)
        return self.base.lm_head(base.hyper_connection_mixer(h))


def _under(weights, prefix):
    return [(k[len(prefix) + 1:], v) for k, v in weights.items() if k.startswith(prefix + ".")]


_TABLE = re.compile(r"\.ngram_embedding\.(?:shards\.|shard_)?(\d+)\.(weight|scales|biases)$")
_DTYPES = {"U32": "<u4", "BF16": "<u2", "F16": "<f2", "F32": "<f4"}
_SKIP = ("vision_tower.", "visual.", "model.vision_tower.", "model.visual.", "mtp.", "model.mtp.", "language_model.mtp.")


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
        self.parts, self.width, self.scale = parts, width, scale
        self.groups = defaultdict(list)
        for i, part in enumerate(parts):
            weight, dtype = part["weight"]
            if weight.ndim != 2 or not weight.shape[0]:
                raise ValueError("Invalid Engram weight dimensions")
            if dtype == "U32":
                q = quant[i]
                bits, group_size = q.get("bits"), q.get("group_size")
                if (not bits or not group_size or width % group_size or q.get("mode", "affine") != "affine"
                        or set(part) != {"weight", "scales", "biases"}
                        or weight.shape[1] * 32 != width * bits
                        or any(part[k][0].shape != (weight.shape[0], width // group_size)
                               for k in ("scales", "biases")) or part["scales"][1] != part["biases"][1]):
                    raise ValueError("Invalid affine Engram shard")
            elif set(part) != {"weight"} or weight.shape[1] != width:
                raise ValueError("Invalid dense Engram shard")
            else:
                bits, group_size = 0, 0
            self.groups[(dtype, bits, group_size, part.get("scales", (None, None))[1])].append(i)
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
        for (_, bits, group_size, _), group in self.groups.items():
            positions = np.arange(idx.size) if len(self.groups) == 1 else np.flatnonzero(np.isin(shards, group))
            if not positions.size:
                continue
            selected = shards[positions]
            layout = self.parts[group[0]]
            host = {k: np.empty((len(positions), mm.shape[1]), dtype=mm.dtype) for k, (mm, _) in layout.items()}
            for shard in np.unique(selected):
                take = selected == shard
                local = idx[positions[take]] - (self.ends[shard - 1] if shard else 0)
                for name, (mm, _) in self.parts[shard].items():
                    host[name][take] = mm[local]
            arrays = {k: mx.array(v).view(mx.bfloat16) if layout[k][1] == "BF16" else mx.array(v)
                      for k, v in host.items()}
            w = arrays["weight"]
            if bits:
                w = mx.dequantize(w, arrays["scales"], arrays["biases"], group_size=group_size, bits=bits)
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


class HostNGramEmbedding(nn.Module):
    """Hash all heads on-device and cross the host boundary once per PLE call."""

    def __init__(self, native, table):
        super().__init__()
        self.native, self.table = native, table

    @property
    def eos_token_id(self):
        return self.native.eos_token_id

    def __call__(self, ids, cache=None):
        native = self.native
        n, eos = native.ngram_size, native.eos_token_id
        prev = (cache[3] ^ eos if cache is not None and cache[3] is not None
                else mx.full((ids.shape[0], n - 1), eos, ids.dtype))
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
        tokens = native._ngram_tokens(history.astype(mx.int64))
        mixed = tokens[0] * native._mults[0]
        rows = []
        heads = native.heads_per_ngram
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * native._mults[s])
            rows.append(mixed[..., None] % native._sizes[(s - 1) * heads:s * heads])
        global_rows = mx.concatenate(rows, axis=-1) + native._offsets
        return self.table.gather(global_rows).flatten(-2)


def _base_path(model):
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    if model not in BASES:
        raise ValueError(f"Use a local pack or one of {tuple(BASES)}")
    from huggingface_hub import snapshot_download
    manifests = ["config.json", "model.safetensors.index.json"]
    root = Path(snapshot_download(model, revision=BASES[model], allow_patterns=manifests))
    index = json.loads((root / manifests[1]).read_text())["weight_map"]
    shards = {filename for key, filename in index.items() if not key.startswith(_SKIP)}
    return Path(snapshot_download(model, revision=BASES[model], allow_patterns=[*manifests, *sorted(shards)]))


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
        if not key.startswith(_SKIP):
            files[filename].append(key)
    weights, shards, specs, table_scale = {}, defaultdict(dict), {}, 1.0
    qcfg = config.get("quantization") or {}
    default = {k: qcfg[k] for k in ("bits", "group_size", "mode") if k in qcfg}

    def quantization_spec(path):
        # MLX-VLM keeps the language_model prefix in its per-module overrides.
        override = qcfg.get(path, qcfg.get("language_model." + path, {}))
        return default | override if isinstance(override, dict) else override

    for filename, names in files.items():
        path = root / filename
        start, hdr = _header(path)
        # Native MLX file loads are lazy. Only retained decoder tensors get evaluated.
        tensors = mx.load(str(path)) if any(not _TABLE.search(k) for k in names) else {}
        for name in names:
            match = _TABLE.search(name)
            if match:
                shard, part = int(match[1]), match[2]
                info = hdr[name]
                dtype = info["dtype"]
                mm = np.memmap(path, mode="r", dtype=_DTYPES[dtype],
                               offset=start + info["data_offsets"][0], shape=tuple(info["shape"]))
                shards[shard][part] = (mm.copy() if engram == "ram" else mm, dtype)
                specs[shard] = quantization_spec(name.rsplit(".", 1)[0])
            elif name.endswith(".ngram_embedding.weight_scale"):
                table_scale = tensors[name].item()
            else:
                # The native zero-centered norm detector normally sees the mapped Engram keys.
                key = ("model.language_model." + name[len("language_model.model."):]
                       if name.startswith("language_model.model.") else name)
                weights[key] = tensors[name]
    if sorted(shards) != list(range(len(shards))) or len(shards) not in (16, 128):
        raise ValueError("Incomplete Qwen4 Engram table")
    table = HostTable([shards[i] for i in range(len(shards))], specs, 128, table_scale)
    sizes = ple.head_vocab_sizes
    if sum(sizes) > table.ends[-1] or (len(shards) == 16 and list(table.ends) != list(np.cumsum(sizes))):
        raise ValueError("Engram row layout disagrees with the Qwen4 hash partitions")
    if len(shards) == 128 and len({part["weight"][0].shape[0] for part in shards.values()}) != 1:
        raise ValueError("Expected 128 equal-sized Engram shards")
    ple.ngram_embedding = []
    weights = base.sanitize(weights)
    base.layers[1].ple.ple_embedding = HostNGramEmbedding(ple, table)

    def quantization(path, module):
        if not hasattr(module, "to_quantized") or f"{path}.scales" not in weights:
            return False
        return quantization_spec(path)

    if qcfg:
        nn.quantize(base, class_predicate=quantization)
    base.load_weights(list(weights.items()), strict=True)
    base.eval()
    mx.eval(base.parameters())
    return base


def load_model(model, sidecar, engram="mmap", *, fuse_projections=True, tool_delimiters=(248058, 248059)):
    directory = os.open(sidecar, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_SH)
        meta = sidecar_metadata(sidecar)
        weights = mx.load(str(Path(sidecar) / "loop_adapter_mlx.safetensors"))
        if len(weights) != meta["tensor_count"]:
            raise ValueError("Wrong number of MLX sidecar tensors")
        # Materialize only the small sidecar in its computation dtype before serving.
        weights = {k: v.astype(mx.float32) for k, v in weights.items()}
        mx.eval(weights)
    finally:
        os.close(directory)
    base = load_base(model, engram)
    if "hidden_size" in meta and (base.args.text.hidden_size, base.args.text.hc_count) != (meta["hidden_size"], meta["hc_count"]):
        raise ValueError("MLX sidecar workspace differs from the selected backbone")
    if meta["T"] == 1 and not meta["pi_enabled"] and not meta.get("control_t1", False):
        return base
    model = LoopedQwen4MLX(base, meta, weights, fuse_projections=fuse_projections, tool_delimiters=tool_delimiters)
    del weights
    mx.clear_cache()
    return model
