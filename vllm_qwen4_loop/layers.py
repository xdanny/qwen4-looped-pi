"""Canonical checkpoint validation, static pass folding and TP=1 inference math."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from . import SCHEMA

TAPS = (15, 19, 23, 27)
PI_LAYERS = (*TAPS, 31)
QSA = {"q_proj": (8192, 2048), "k_proj": (512, 2048),
       "v_proj": (512, 2048), "o_proj": (2048, 4096)}
GDN = {"in_proj_qkv": (8192, 2048), "in_proj_z": (4096, 2048),
       "in_proj_b": (32, 2048), "in_proj_a": (32, 2048), "out_proj": (2048, 4096)}
SHARED = {"mlp.gate": (256, 2048), "mlp.shared_expert.gate_proj": (512, 2048),
          "mlp.shared_expert.up_proj": (512, 2048), "mlp.shared_expert.down_proj": (2048, 512)}
PACKED = {
    "linear_attn.in_proj_qkvz": (("in_proj_qkv", 8192), ("in_proj_z", 4096)),
    "linear_attn.in_proj_ba": (("in_proj_b", 32), ("in_proj_a", 32)),
    "self_attn.qkv_proj": (("q_proj", 8192), ("k_proj", 512), ("v_proj", 512)),
    "mlp.shared_expert.gate_up_proj": (("gate_proj", 512), ("up_proj", 512)),
}
GEOMETRY = dict(hidden_size=2048, hc_count=4, num_hidden_layers=40, core_start=12, core_end=28,
                early_coda_end=32, tap_layers=list(TAPS), pi_qsa_layers=list(PI_LAYERS),
                entry_rank=128, mixer_rank=64, loop_lora_rank=16, loop_lora_alpha=32.0,
                pi_lora_rank=32, pi_lora_alpha=64.0)


@dataclass(frozen=True)
class Policy:
    num_passes: int
    pi_enabled: bool
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    carry_suppressed: bool = False

    def __post_init__(self):
        if type(self.num_passes) is not int or self.num_passes not in (1, 2, 3):
            raise ValueError("num_passes must be 1, 2 or 3")
        if any(type(x) is not bool for x in (self.pi_enabled, self.loop_cd_rms_match, self.carry_suppressed)):
            raise ValueError("Policy flags must be JSON booleans")
        if self.loop_cd_ref not in ("first", "previous") or not math.isfinite(self.loop_cd_omega):
            raise ValueError("Invalid LoopCD reference or omega")

    @property
    def stock(self):
        return self.num_passes == 1 and not self.pi_enabled


def read_profile(path):
    manifest = json.loads(Path(path).read_text())
    if manifest["schema_version"] != SCHEMA:
        raise ValueError(f"Unsupported checkpoint schema {manifest['schema_version']!r}")
    if manifest.get("base_model", "Qwen/Qwen4-35B-A3B") != "Qwen/Qwen4-35B-A3B":
        raise ValueError("Profile must target Qwen/Qwen4-35B-A3B")
    arch = manifest.get("loop_config", {})
    for key, value in GEOMETRY.items():
        if arch.get(key, value) != value:
            raise ValueError(f"Unexpected {key} in loop_config")
    policy = Policy(manifest["num_passes"], manifest["pi_enabled"], manifest.get("loop_cd_omega", 0.0),
                    manifest.get("loop_cd_ref", "first"), manifest.get("loop_cd_rms_match", True),
                    arch.get("carry_suppressed", False))
    return manifest, policy


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_checkpoint(profile, manifest, policy, *, checkpoint=None, pi_checkpoint=None):
    """Read sibling training artifacts or explicit standalone/joint checkpoints."""
    root = Path(profile).parent
    raw, hashes = {}, {}
    sources = []
    joint_hash = manifest.get("adapter_sha256")
    unified = bool(joint_hash) and joint_hash == manifest.get("pi_sha256")
    if unified and checkpoint is None and pi_checkpoint is None and not policy.stock:
        sources.append(("adapter", root / "adapter.safetensors"))
    elif checkpoint is not None or policy.num_passes > 1:
        sources.append(("adapter", Path(checkpoint) if checkpoint else root / "loop_adapter.safetensors"))
    if policy.pi_enabled and pi_checkpoint is not None:
        sources.append(("pi", Path(pi_checkpoint)))
    for kind, path in sources:
        _read_source(kind, path, manifest, raw, hashes)
    if policy.pi_enabled and not any(k.startswith("pi.") for k in raw):
        _read_source("pi", root / "pi_adapter.safetensors", manifest, raw, hashes)
    validate_checkpoint(raw, policy)
    return raw, hashes


def _read_source(kind, path, manifest, raw, hashes):
    actual = digest(path)
    expected = manifest.get(f"{kind}_sha256")
    if expected and actual != expected:
        raise ValueError(f"{kind} SHA-256 mismatch for {path}")
    values = load_file(str(path), device="cpu")
    if raw.keys() & values.keys():
        raise ValueError(f"Duplicate checkpoint keys in {path}")
    raw.update(values)
    hashes[kind] = actual


def sites(layer):
    prefix, projections = ("self_attn", QSA) if layer % 4 == 3 else ("linear_attn", GDN)
    return {**{f"{prefix}.{k}": shape for k, shape in projections.items()}, **SHARED}


def expected_shapes():
    shapes = {}
    groups = [("loop.entry", 128, True)] + [(f"loop.mixers.{i}", 64, False) for i in TAPS]
    for name, rank, entry in groups:
        shapes[f"{name}.A"] = (rank, 16384 if entry else 8192)
        shapes[f"{name}.B"] = (8192, rank)
        shapes[f"{name}.C"] = (4, rank)
        for norm in (("norm_a", "norm_s") if entry else ("norm",)):
            shapes[f"{name}.{norm}"] = (4, 2048)
        for gate in (("state", "mix") if entry else ("scale", "carry")):
            for term in ("0", "p3", "rem1"):
                shapes[f"{name}.g_{gate}_{term}"] = (4, 2048)
    for i in range(12, 32):
        group = "core_lora" if i < 28 else "coda_lora"
        for site, (out_dim, in_dim) in sites(i).items():
            key = f"loop.{group}.{i}.{site}"
            shapes[key + ".A"], shapes[key + ".B"] = (16, in_dim), (out_dim, 16)
            if i < 28:
                shapes[key + ".delta_p3"] = shapes[key + ".delta_rem1"] = (16,)
    for i in PI_LAYERS:
        for site, (out_dim, in_dim) in QSA.items():
            key = f"pi.lora.{i}.{site}"
            shapes[key + ".A"], shapes[key + ".B"] = (32, in_dim), (out_dim, 32)
    return shapes


def validate_checkpoint(raw, policy):
    shapes = expected_shapes()
    for key, tensor in raw.items():
        if key not in shapes or tuple(tensor.shape) != shapes[key] or not tensor.is_floating_point():
            raise ValueError(f"Invalid adapter tensor {key}, shape {tuple(tensor.shape)}, dtype {tensor.dtype}")
    for key in shapes:
        required = policy.pi_enabled if key.startswith("pi.") else policy.num_passes > 1
        if required and key not in raw:
            raise ValueError(f"Missing adapter tensor {key}")


def visits(T):
    if T not in (1, 2, 3):
        raise ValueError("T must be 1, 2 or 3")
    order = [(i, 1) for i in range(12)]
    order.extend((i, p) for p in range(1, T + 1) for i in range(12, 28))
    order.extend((i, T) for i in range(28, 40))
    return tuple((v, i, p) for v, (i, p) in enumerate(order))


def fold_site(raw, layer, site, p, policy):
    """Concatenate low-rank bases so one pair computes the sum of both deltas."""
    factors = []
    if policy.pi_enabled and layer in PI_LAYERS and site.startswith("self_attn."):
        factors.append((f"pi.lora.{layer}.{site.split('.')[-1]}", False))
    if 12 <= layer < 28 and p > 1:
        factors.append((f"loop.core_lora.{layer}.{site}", True))
    if 28 <= layer < 32 and policy.num_passes > 1:
        factors.append((f"loop.coda_lora.{layer}.{site}", False))
    if not factors:
        return None
    aa, bb = [], []
    for key, has_horizon in factors:
        a, b = raw[key + ".A"].float(), raw[key + ".B"].float()
        scale = 2.0  # Both alphas are twice their rank in schema v1.
        if has_horizon and p == 3:
            b = b * (1 + raw[key + ".delta_p3"].float())
        if has_horizon and policy.num_passes - p == 1:
            b = b * (1 + raw[key + ".delta_rem1"].float())
        aa.append(a)
        bb.append(b * scale)
    return torch.cat(aa, dim=0), torch.cat(bb, dim=1)


def fold_bridge(raw, name, p, T):
    entry = name == "entry"
    prefix = f"loop.{name}."
    result = {k: raw[prefix + k].float() for k in
              (("A", "B", "C", "norm_a", "norm_s") if entry else ("A", "B", "C", "norm"))}
    for gate in (("g_state", "g_mix") if entry else ("g_scale", "g_carry")):
        g = raw[prefix + gate + "_0"].float()
        if p == 3:
            g = g + raw[prefix + gate + "_p3"].float()
        if T - p == 1:
            g = g + raw[prefix + gate + "_rem1"].float()
        result[gate] = g.tanh()
    return result


def folded_tensors(raw, policy):
    result = {}
    T = policy.num_passes
    for p in range(2, T + 1):
        for name in ("entry", *(f"mixers.{i}" for i in TAPS)):
            for field, value in fold_bridge(raw, name, p, T).items():
                key = f"pass.{p}.{name}" if field.startswith("g_") else name
                result[f"{key}.{field}"] = value
    for v, i, p in visits(T):
        for site in sites(i):
            pair = fold_site(raw, i, site, p, policy)
            if pair is not None:
                key = f"visits.{v}.{site}"
                result[key + ".A"], result[key + ".B"] = pair
    return result


def packed_slices(path, width):
    """Output intervals in the kernel's order. Indexer rows stay outside these intervals."""
    parts = PACKED[path]
    expected = sum(n for _, n in parts)
    valid = (expected, expected + 640) if path == "self_attn.qkv_proj" else (expected,)
    if width not in valid:
        raise ValueError(f"{path} has {width} rows, expected {valid}")
    result, start = {}, 0
    for site, size in parts:
        result[site] = (start, start + size)
        start += size
    return result


class _Delta(nn.Module):
    def __init__(self, lo, hi, pair):
        super().__init__()
        self.lo, self.hi = lo, hi
        a, b = pair
        if b.shape != (hi - lo, a.shape[0]):
            raise ValueError("Adapter rank/output slice mismatch")
        self.register_buffer("a", a, persistent=False)
        self.register_buffer("b", b, persistent=False)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(F.linear(x.float(), self.a), self.b)


class SlicedLoRALinear(nn.Module):
    requires_unquantized_input = True

    def __init__(self, base, slices):
        super().__init__()
        self.base = base
        self.deltas = nn.ModuleList(_Delta(lo, hi, pair) for lo, hi, pair in slices)

    def forward(self, x):
        base_result = self.base(x)
        y = base_result[0] if isinstance(base_result, tuple) else base_result
        out = y.clone()
        for delta in self.deltas:
            rows = slice(delta.lo, delta.hi)
            out[..., rows] = (y[..., rows].float() + delta(x)).to(y.dtype)
        return (out, *base_result[1:]) if isinstance(base_result, tuple) else out


def _rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def _match(y, x):
    return y * (_rms(x) / _rms(y))


class _Bridge(nn.Module):
    def __init__(self, tensors, carry_suppressed=False):
        super().__init__()
        for key, value in tensors.items():
            self.register_buffer(key, value.float(), persistent=False)
        self.carry_suppressed = carry_suppressed

    @staticmethod
    def streams(x, norm):
        return x.reshape(*x.shape[:-1], *norm.shape).float()


class HCWorkspaceEntry(_Bridge):
    def forward(self, anchor, previous):
        with torch.autocast(device_type=anchor.device.type, enabled=False):
            a = self.streams(anchor, self.norm_a)
            s = self.streams(previous, self.norm_s)
            u = (1 + self.norm_a) * a / _rms(a)
            v = torch.zeros_like(u) if self.carry_suppressed else (1 + self.norm_s) * s / _rms(s)
            z = F.linear(torch.cat([v.flatten(-2), u.flatten(-2)], -1), self.A)
            d = F.linear(z, self.B).reshape_as(a)
            e = F.linear(z, self.C).sigmoid().unsqueeze(-1)
            update = self.g_mix * _match(d, a)
            if not self.carry_suppressed:
                update = update + self.g_state * (_match(v, a) - a)
            return (a + e * update).reshape_as(anchor).to(anchor.dtype)


class HCCrossPassMixer(_Bridge):
    def forward(self, current, previous):
        with torch.autocast(device_type=current.device.type, enabled=False):
            x = self.streams(current, self.norm)
            m = self.streams(previous, self.norm)
            zx = F.linear(((1 + self.norm) * x / _rms(x)).flatten(-2), self.A)
            update = self.g_scale * x
            if not self.carry_suppressed:
                zm = F.linear(((1 + self.norm) * m / _rms(m)).flatten(-2), self.A)
                d = F.linear(zm, self.B).reshape_as(x)
                zx = zx + zm
                update = update + self.g_carry * _match(d, x)
            e = F.linear(zx, self.C).sigmoid().unsqueeze(-1)
            return (x + e * update).reshape_as(current).to(current.dtype)


def loop_cd_hidden(final, reference, omega, rms_match=True, hc_count=4):
    if omega == 0:
        return final
    x = final.float().unflatten(-1, (hc_count, -1))
    z = x + omega * (x - reference.float().reshape_as(x))
    if rms_match:
        z = _match(z, x)
    return z.reshape_as(final).to(final.dtype)
