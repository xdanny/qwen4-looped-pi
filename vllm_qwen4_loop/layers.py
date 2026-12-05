"""Canonical checkpoint validation, static pass folding and TP=1 inference math."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load
from torch import nn

from . import SCHEMA, SCHEMA_V2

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

    schema_version: str = SCHEMA
    bridge_recipe: str | None = None
    mixer_source: str | None = None
    s_hat_mode: str | None = None
    delta_rms_match: bool = True
    pi_pass_mode: str | None = None
    control_t1: bool = False
    anchor_only: bool = False
    force_carry: bool = False
    loop_cd_rms_mode: str = "per_stream"
    loop_cd_outlier_thresh: float = 0.0
    loop_cd_guard_tool_calls: bool = False
    entry_rank: int = 128
    mixer_rank: int | None = None
    mixer_layers: tuple[int, ...] = TAPS
    max_extra_passes: int = 3
    max_passes: int = 8
    max_trained_passes: int = 3
    per_pass_conditioning: bool = True
    loop_lora_rank: int | None = None
    loop_lora_alpha: float = 32.0
    coda_lora_layers: int | None = None
    coda_lora_rank: int | None = None
    gate_lora_rank: int | None = None
    coda_gate_lora_rank: int | None = None
    pi_qsa_layers: tuple[int, ...] = PI_LAYERS
    pi_lora_rank: int = 32
    pi_lora_alpha: float = 64.0

    def __post_init__(self):
        if self.schema_version not in (SCHEMA, SCHEMA_V2):
            raise ValueError(f"Unsupported checkpoint schema {self.schema_version!r}")
        v2 = self.schema_version == SCHEMA_V2
        defaults = dict(bridge_recipe="titus" if v2 else "pi_v1_selectors",
                        mixer_source="core_exit" if v2 else "layer_tap",
                        s_hat_mode="mul_ref_rms" if v2 else "rms_match",
                        pi_pass_mode="final_pass_only" if v2 else "all_passes",
                        mixer_rank=128 if v2 else 64, loop_lora_rank=0 if v2 else 16, coda_lora_layers=0 if v2 else 4)
        for key, default in defaults.items():
            if getattr(self, key) is None:
                object.__setattr__(self, key, default)
        for key in ("gate_lora_rank", "coda_lora_rank", "coda_gate_lora_rank"):
            if getattr(self, key) is None:
                object.__setattr__(self, key, 0 if v2 else self.loop_lora_rank)
        object.__setattr__(self, "mixer_layers", tuple(self.mixer_layers))
        if (self.bridge_recipe != defaults["bridge_recipe"] or not set(self.mixer_layers) <= set(TAPS)
                or len(set(self.mixer_layers)) != len(self.mixer_layers)
                or any(type(i) is not int for i in self.mixer_layers)):
            raise ValueError("Invalid bridge_recipe or mixer_layers for this schema")
        object.__setattr__(self, "pi_qsa_layers", tuple(self.pi_qsa_layers))
        if not set(self.pi_qsa_layers) <= set(PI_LAYERS) or len(set(self.pi_qsa_layers)) != len(self.pi_qsa_layers):
            raise ValueError("Invalid pi_qsa_layers")
        for key, choices in (("pi_pass_mode", ("all_passes", "final_pass_only")),
                             ("s_hat_mode", ("mul_ref_rms", "rms_match")),
                             ("mixer_source", ("layer_tap", "core_exit")),
                             ("loop_cd_ref", ("first", "previous")),
                             ("loop_cd_rms_mode", ("per_stream", "global"))):
            if getattr(self, key) not in choices:
                raise ValueError(f"Invalid {key}: {getattr(self, key)!r}")
        for key in ("pi_enabled", "loop_cd_rms_match", "carry_suppressed", "delta_rms_match",
                    "control_t1", "anchor_only", "force_carry", "loop_cd_guard_tool_calls", "per_pass_conditioning"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a JSON boolean")
        for key in ("loop_cd_omega", "loop_cd_outlier_thresh", "loop_lora_alpha", "pi_lora_alpha"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
        if self.loop_cd_outlier_thresh < 0:
            raise ValueError("loop_cd_outlier_thresh must be nonnegative")
        for key in ("num_passes", "entry_rank", "mixer_rank", "max_extra_passes", "max_passes", "max_trained_passes",
                    "loop_lora_rank", "coda_lora_rank", "gate_lora_rank", "coda_gate_lora_rank",
                    "coda_lora_layers", "pi_lora_rank"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"Invalid {key}")
        if (min(self.entry_rank, self.mixer_rank) < 1 or (self.pi_enabled and self.pi_lora_rank == 0)
                or (self.per_pass_conditioning and self.max_extra_passes < 1) or self.coda_lora_layers > 12
                or self.max_passes < 2 or not 1 <= self.max_trained_passes <= self.max_passes):
            raise ValueError("Invalid bridge/LoRA dimensions or trained horizon")
        if not 1 <= self.num_passes <= (self.max_passes if v2 else 3):
            raise ValueError("num_passes outside supported horizon")
        if self.loop_lora_alpha < 0 or self.pi_lora_alpha < 0:
            raise ValueError("LoRA alpha must be nonnegative")
        if self.carry_suppressed and v2:
            object.__setattr__(self, "anchor_only", True)
        if self.control_t1:
            object.__setattr__(self, "num_passes", 1)
            object.__setattr__(self, "loop_cd_omega", 0.0)

    @property
    def needs_loop(self):
        return self.num_passes > 1 or self.control_t1

    @property
    def stock(self):
        return not self.needs_loop and not self.pi_enabled

    def site_rank(self, layer, site):
        if 12 <= layer < 28:
            return self.gate_lora_rank if site == "mlp.gate" else self.loop_lora_rank
        if 28 <= layer < 28 + self.coda_lora_layers:
            return self.coda_gate_lora_rank if site == "mlp.gate" else self.coda_lora_rank
        return 0


def read_profile(path, *, control_t1=None):
    manifest = json.loads(Path(path).read_text())
    schema = manifest["schema_version"]
    if schema not in (SCHEMA, SCHEMA_V2):
        raise ValueError(f"Unsupported checkpoint schema {schema!r}")
    if manifest.get("base_model", "Qwen/Qwen4-35B-A3B") != "Qwen/Qwen4-35B-A3B":
        raise ValueError("Profile must target Qwen/Qwen4-35B-A3B")
    arch = manifest.get("loop_config", {})
    if schema == SCHEMA:
        legacy_policy = {"num_passes", "pi_enabled", "loop_cd_omega", "loop_cd_ref", "loop_cd_rms_match"}
        legacy_manifest = legacy_policy | {"schema_version", "base_model", "base_revision", "loop_config", "adapter_sha256",
                                           "pi_sha256", "renderer_hash", "quantized_checkpoint", "quantized_checkpoint_revision"}
        unknown = (manifest.keys() - legacy_manifest) | (arch.keys() - GEOMETRY.keys() - legacy_policy - {"carry_suppressed"})
        if unknown:
            raise ValueError(f"Unknown v1 profile fields {sorted(unknown)}")
        for key, value in GEOMETRY.items():
            if arch.get(key, value) != value:
                raise ValueError(f"Unexpected {key} in loop_config")
        policy = Policy(manifest["num_passes"], manifest["pi_enabled"], manifest.get("loop_cd_omega", 0.0),
                        manifest.get("loop_cd_ref", "first"), manifest.get("loop_cd_rms_match", True),
                        arch.get("carry_suppressed", False))
    else:
        for key in manifest.keys() & arch.keys():
            top, nested = manifest[key], arch[key]
            if ((isinstance(top, bool) or isinstance(nested, bool)) and type(top) is not type(nested)) or top != nested:
                raise ValueError(f"Conflicting top-level and loop_config values for {key}")
        values = {**arch, **manifest}
        for key in ("hidden_size", "hc_count", "num_hidden_layers", "core_start", "core_end"):
            if values.get(key, GEOMETRY[key]) != GEOMETRY[key]:
                raise ValueError(f"Unsupported {key} for Qwen4-35B-A3B")
        if "tap_layers" in values and values["tap_layers"] != values.setdefault("mixer_layers", values["tap_layers"]):
            raise ValueError("Conflicting mixer_layers and tap_layers")
        if values.get("early_coda_end") is not None:
            count = values["early_coda_end"] - 28
            if values.setdefault("coda_lora_layers", count) != count:
                raise ValueError("Conflicting coda_lora_layers and early_coda_end")
        if values.get("loop_cd_ref") == "prev":
            values["loop_cd_ref"] = "previous"
        policy = Policy(**{f.name: values[f.name] for f in fields(Policy) if f.name in values})
    if control_t1 is None:
        control_t1 = os.environ.get("VLLM_LOOPED_CONTROL_T1") == "1"
    if control_t1:
        policy = replace(policy, control_t1=True)
    return manifest, policy


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def adapter_path(profile, manifest):
    root = Path(profile).parent
    joint_hash = manifest.get("adapter_sha256")
    unified = bool(joint_hash) and (joint_hash == manifest.get("pi_sha256") or
                                    (not manifest.get("pi_sha256") and (root / "adapter.safetensors").exists()
                                     and not (root / "loop_adapter.safetensors").exists()))
    return root / ("adapter.safetensors" if unified else "loop_adapter.safetensors")


def load_checkpoint(profile, manifest, policy, *, checkpoint=None, pi_checkpoint=None):
    """Read sibling training artifacts or explicit standalone/joint checkpoints."""
    manifest = {"schema_version": policy.schema_version, **manifest}
    if manifest["schema_version"] != policy.schema_version:
        raise ValueError("Requested policy and checkpoint manifest schemas differ")
    root = Path(profile).parent
    raw, hashes = {}, {}
    sources = []
    path = Path(checkpoint) if checkpoint is not None else adapter_path(profile, manifest)
    if checkpoint is not None or policy.needs_loop or (policy.pi_enabled and pi_checkpoint is None
                                                       and path.name == "adapter.safetensors"):
        sources.append(("adapter", path))
    if policy.pi_enabled and pi_checkpoint is not None:
        sources.append(("pi", Path(pi_checkpoint)))
    for kind, path in sources:
        _read_source(kind, path, manifest, raw, hashes)
    if policy.pi_enabled and not any(k.startswith("pi.") for k in raw):
        _read_source("pi", root / "pi_adapter.safetensors", manifest, raw, hashes)
    validate_checkpoint(raw, policy)
    return raw, hashes


def _read_source(kind, path, manifest, raw, hashes):
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    expected = manifest.get(f"{kind}_sha256")
    if expected and actual != expected:
        raise ValueError(f"{kind} SHA-256 mismatch for {path}")
    values = load(payload)
    size = int.from_bytes(payload[:8], "little")
    stored_schema = json.loads(payload[8:8 + size]).get("__metadata__", {}).get("schema_version")
    if stored_schema is not None and stored_schema != manifest.get("schema_version"):
        raise ValueError(f"Schema mismatch in {path}")
    if kind == "pi" and any(not k.startswith("pi.") for k in values):
        raise ValueError(f"Unexpected non-Pi key in {path}")
    if raw.keys() & values.keys():
        raise ValueError(f"Duplicate checkpoint keys in {path}")
    raw.update(values)
    hashes[kind] = actual


def sites(layer):
    prefix, projections = ("self_attn", QSA) if layer % 4 == 3 else ("linear_attn", GDN)
    return {**{f"{prefix}.{k}": shape for k, shape in projections.items()}, **SHARED}


def expected_shapes(policy=None):
    if policy is not None and policy.schema_version == SCHEMA_V2:
        return _v2_shapes(policy)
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


def _v2_shapes(policy):
    shapes = {}
    hd = (GEOMETRY['hc_count'], GEOMETRY['hidden_size'])
    width = math.prod(hd)
    rows = policy.max_extra_passes
    for lid in (None, *policy.mixer_layers):
        entry = lid is None
        name = "loop.workspace_entry." if entry else f"loop.cross_pass_mixers.{lid}."
        rank = policy.entry_rank if entry else policy.mixer_rank
        ab = "entry" if entry else "mix"
        shapes[name + ab + "_a"] = (rank, 2 * width if entry else width)
        shapes[name + ab + "_b"] = (width, rank)
        norms = ("norm_s.weight", "norm_a.weight") if entry else ("norm.weight",)
        bases = ("g_state_base", "g_mix_base") if entry else ("gamma", "delta_kappa")
        for key in (*norms, *bases):
            shapes[name + key] = hd
        if policy.per_pass_conditioning:
            for gate in (("g_state", "g_mix") if entry else ("gamma", "dkappa")):
                for axis in ("pass", "rem"):
                    shapes[f"{name}{gate}_{axis}"] = (rows, *hd)
    for i in range(12, 40):
        for site, (out_dim, in_dim) in sites(i).items():
            rank = policy.site_rank(i, site)
            if not rank:
                continue
            rank = min(rank, in_dim, out_dim)
            key = canonical_site(i, site)
            shapes[key + ".lora_a"], shapes[key + ".lora_b"] = (rank, in_dim), (out_dim, rank)
            if i < 28 and policy.per_pass_conditioning:
                shapes[key + ".pass_delta"] = shapes[key + ".rem_delta"] = (rows, rank)
    for i in policy.pi_qsa_layers if policy.pi_lora_rank else ():
        for site, (out_dim, in_dim) in QSA.items():
            key = f"pi.lora.{i}.{site}"
            shapes[key + ".A"] = (policy.pi_lora_rank, in_dim)
            shapes[key + ".B"] = (out_dim, policy.pi_lora_rank)
    return shapes


def canonical_site(layer, site):
    return f"loop.layers.{layer}.{site}" + (".lora_proj" if site == "mlp.gate" else "")


def validate_checkpoint(raw, policy):
    shapes = expected_shapes(policy)
    for key, tensor in raw.items():
        if key not in shapes or tuple(tensor.shape) != shapes[key] or not tensor.is_floating_point():
            raise ValueError(f"Invalid adapter tensor {key}, shape {tuple(tensor.shape)}, dtype {tensor.dtype}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite adapter tensor {key}")
    families = {k.partition(".")[0] for k in raw}
    for key in shapes:
        required = (policy.pi_enabled if key.startswith("pi.") else policy.needs_loop)
        required |= key.partition(".")[0] in families
        if required and key not in raw:
            raise ValueError(f"Missing adapter tensor {key}")


def visits(T):
    if type(T) is not int or T < 1:
        raise ValueError("T must be a positive integer")
    order = [(i, 1) for i in range(12)]
    order.extend((i, p) for p in range(1, T + 1) for i in range(12, 28))
    order.extend((i, T) for i in range(28, 40))
    return tuple((v, i, p) for v, (i, p) in enumerate(order))


def pass_slots(p, T, table_rows, max_trained_passes):
    if table_rows <= 0:
        return 0, 0
    cap = min(table_rows - 1, max(max_trained_passes - 2, 0))
    return min(max(p - 2, 0), cap), min(T - p, cap)


def site_factors(raw, layer, site, p, policy):
    """Yield the independently scaled Pi and loop constituents."""
    if (policy.pi_enabled and layer in policy.pi_qsa_layers and site.startswith("self_attn.")
            and (policy.pi_pass_mode == "all_passes" or p == policy.num_passes)):
        key = f"pi.lora.{layer}.{site.split('.')[-1]}"
        yield "pi", raw[key + ".A"].float(), raw[key + ".B"].float() * (policy.pi_lora_alpha / policy.pi_lora_rank)
    core = 12 <= layer < 28
    rank = policy.site_rank(layer, site)
    if not rank or not policy.needs_loop or (core and p == 1 and not policy.control_t1):
        return
    if policy.schema_version == SCHEMA_V2:
        key = canonical_site(layer, site)
        a, b = raw[key + ".lora_a"].float(), raw[key + ".lora_b"].float()
        if core and policy.per_pass_conditioning:
            table = raw[key + ".pass_delta"]
            j, k = pass_slots(p, policy.num_passes, len(table), policy.max_trained_passes)
            b = b * (1 + table[j].float() + raw[key + ".rem_delta"][k].float())
    else:
        key = f"loop.{('core_lora' if core else 'coda_lora')}.{layer}.{site}"
        a, b = raw[key + ".A"].float(), raw[key + ".B"].float()
        if core and p == 3:
            b = b * (1 + raw[key + ".delta_p3"].float())
        if core and policy.num_passes - p == 1:
            b = b * (1 + raw[key + ".delta_rem1"].float())
    scale = policy.loop_lora_alpha / (a.shape[0] if policy.bridge_recipe == "titus" else rank)
    yield "loop", a, b * (scale if scale or policy.bridge_recipe != "titus" else 1.0)


def fold_site(raw, layer, site, p, policy, *, strip_zero_loras=False, dtype=torch.float32, ranks=None, retained=None):
    aa, bb = [], []
    for kind, a, b in site_factors(raw, layer, site, p, policy):
        if retained is not None and kind not in retained:
            if torch.count_nonzero(b.to(dtype)):
                raise ValueError(f"Omitted {kind} factor {layer}.{site} became active. Rebuild the engine.")
            continue
        if strip_zero_loras and not torch.count_nonzero(b.to(dtype)):
            continue
        aa.append(a)
        bb.append(b)
        if ranks is not None:
            ranks[kind] = a.shape[0]
    if aa:
        return torch.cat(aa, dim=0), torch.cat(bb, dim=1)
    return None


def fold_bridge(raw, name, p, T, policy=None):
    if policy is not None and policy.bridge_recipe == "titus":
        return _fold_titus_bridge(raw, name, p, T, policy)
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


def _fold_titus_bridge(raw, name, p, T, policy):
    entry = name == "entry"
    prefix = "loop.workspace_entry." if entry else f"loop.cross_pass_mixers.{name.split('.')[-1]}."
    weights = {k[len(prefix):]: v.float() for k, v in raw.items() if k.startswith(prefix)}
    ab = "entry" if entry else "mix"
    result = {"A": weights[ab + "_a"], "B": weights[ab + "_b"]}
    for norm in (("norm_a", "norm_s") if entry else ("norm",)):
        result[norm] = weights[norm + ".weight"]
    for field in (("g_state", "g_mix") if entry else ("delta_kappa", "gamma")):
        gate = weights[field + "_base" if entry else field]
        if policy.per_pass_conditioning:
            table = "dkappa" if field == "delta_kappa" else field
            pass_values = weights[table + "_pass"]
            j, k = pass_slots(p, T, len(pass_values), policy.max_trained_passes)
            gate = gate + pass_values[j] + weights[table + "_rem"][k]
        result[field] = gate.tanh() if policy.delta_rms_match or field == "g_state" else gate
        if field == "g_state" and policy.force_carry:
            result[field] = torch.ones_like(gate)
    return result


def folded_tensors(raw, policy, *, strip_zero_loras=False, dtype=torch.float32, present_sites=None):
    result = {}
    T = policy.num_passes
    for p in range(2, T + 1):
        for name in ("entry", *(f"mixers.{i}" for i in policy.mixer_layers)):
            for field, value in fold_bridge(raw, name, p, T, policy).items():
                shared = field in ("A", "B", "C", "norm_a", "norm_s", "norm")
                key = name if shared else f"pass.{p}.{name}"
                result[f"{key}.{field}"] = value
    for v, i, p in visits(T):
        for site in sorted(sites(i)):
            ranks = {}
            pair = fold_site(raw, i, site, p, policy, strip_zero_loras=strip_zero_loras, dtype=dtype, ranks=ranks)
            if pair is not None:
                key = f"visits.{v}.{site}"
                result[key + ".A"], result[key + ".B"] = pair
                if present_sites is not None:
                    present_sites.append(dict(visit=v, site=site, ranks=ranks))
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


class SlicedLoRALinear(nn.Module):
    requires_unquantized_input = True

    def __init__(self, base, slices, *, packed=False):
        super().__init__()
        self.base = base
        self.packed = packed
        rank = 0
        self.layout = []
        for lo, hi, (a, b) in slices:
            if b.shape != (hi - lo, a.shape[0]):
                raise ValueError("Adapter rank/output slice mismatch")
            self.layout.append((lo, hi, rank, rank + a.shape[0]))
            rank += a.shape[0]
        self.width = getattr(base, "output_size", getattr(base, "out_features", max(hi for _, hi, _ in slices)))
        if packed:
            a_t, b_t = self.pack([pair for _, _, pair in slices])
            self.register_buffer("a_t", a_t, persistent=False)
            self.register_buffer("b_t", b_t, persistent=False)
        else:
            for index, (_, _, (a, b)) in enumerate(slices):
                self.register_buffer(f"a_{index}", a, persistent=False)
                self.register_buffer(f"b_{index}", b, persistent=False)

    def staged_factors(self, pairs):
        if self.packed:
            a_t, b_t = self.pack(pairs)
            return [(self.a_t, a_t), (self.b_t, b_t)]
        return [(getattr(self, f"{axis}_{index}"), tensor) for index, pair in enumerate(pairs)
                for axis, tensor in zip(("a", "b"), pair, strict=True)]

    def pack(self, pairs):
        a_t = torch.cat([a.T for a, _ in pairs], dim=1).contiguous()
        b_t = a_t.new_zeros(a_t.shape[1], self.width)
        for (lo, hi, start, end), (a, b) in zip(self.layout, pairs, strict=True):
            if a.shape != (end - start, a_t.shape[0]) or b.shape != (hi - lo, end - start):
                raise ValueError("Adapter rank/output slice changed during reload")
            b_t[start:end, lo:hi] = b.T
        return a_t, b_t

    def forward(self, x):
        result = self.base(x)
        y = result[0] if isinstance(result, tuple) else result
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = y.clone()
            if self.packed and y.shape[-1] == self.width and x.dtype == y.dtype and x.is_contiguous() and y.is_contiguous():
                # Keep the qualified FP32 accumulation even for a BF16 backbone.
                mid = torch.mm(x.reshape(-1, x.shape[-1]).float(), self.a_t)
                fused = torch.addmm(y.reshape(-1, self.width).float(), mid, self.b_t).reshape_as(y)
                for lo, hi, _, _ in self.layout:
                    out[..., lo:hi] = fused[..., lo:hi]
            else:
                for index, (lo, hi, start, end) in enumerate(self.layout):
                    if self.packed:
                        a, b = self.a_t[:, start:end].T, self.b_t[start:end, lo:hi].T
                    else:
                        a, b = getattr(self, f"a_{index}"), getattr(self, f"b_{index}")
                    delta = F.linear(F.linear(x.float(), a), b)
                    out[..., lo:hi] = (y[..., lo:hi].float() + delta).to(y.dtype)
        return (out, *result[1:]) if isinstance(result, tuple) else out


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


class TitusEntry(_Bridge):
    def __init__(self, tensors, policy):
        super().__init__(tensors)
        self.match_state = policy.s_hat_mode == "rms_match"
        self.match_delta = policy.delta_rms_match

    def forward(self, anchor, previous):
        with torch.autocast(device_type=anchor.device.type, enabled=False):
            a = self.streams(anchor, self.norm_a)
            s = self.streams(previous, self.norm_s)
            ns = s * torch.rsqrt(s.square().mean(-1, keepdim=True) + 1e-6) * (1 + self.norm_s)
            na = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6) * (1 + self.norm_a)
            state = _match(ns, a) if self.match_state else ns * _rms(a)
            features = torch.cat((ns.flatten(-2), na.flatten(-2)), dim=-1)
            delta = F.linear(F.linear(features, self.A), self.B).reshape_as(a)
            if self.match_delta:
                delta = _match(delta, a)
            return (a + self.g_state * (state - a) + self.g_mix * delta).reshape_as(anchor).to(anchor.dtype)


class TitusMixer(_Bridge):
    def __init__(self, tensors, policy):
        super().__init__(tensors)
        self.match_delta = policy.delta_rms_match

    def forward(self, current, previous):
        with torch.autocast(device_type=current.device.type, enabled=False):
            x = self.streams(current, self.norm)
            m = self.streams(previous, self.norm)
            nm = m * torch.rsqrt(m.square().mean(-1, keepdim=True) + 1e-6) * (1 + self.norm)
            delta = F.linear(F.linear(nm.flatten(-2), self.A), self.B).reshape_as(x)
            if self.match_delta:
                delta = _match(delta, x)
            return (x + self.delta_kappa * x + self.gamma * delta).reshape_as(current).to(current.dtype)


def loop_cd_hidden(final, reference, omega, rms_match=True, hc_count=4, *,
                   rms_mode="per_stream", outlier_thresh=0.0, token_mask=None):
    if not isinstance(omega, torch.Tensor) and omega == 0:
        return final
    x = final.float().unflatten(-1, (hc_count, -1))
    z = x + omega * (x - reference.float().reshape_as(x))
    axes = (-1,) if rms_mode == "per_stream" else (-2, -1)
    if outlier_thresh:
        sigma = (x.square().mean(axes, keepdim=True) + 1e-6).sqrt()
        clean = x.abs() <= outlier_thresh * sigma
        if rms_match:
            count = clean.sum(axes, keepdim=True).clamp_min(1)
            def clean_rms(values):
                return ((values * clean).square().sum(axes, keepdim=True) / count + 1e-6).sqrt()
            z = z * (clean_rms(x) / clean_rms(z))
        z = torch.where(clean, z, x)
    elif rms_match:
        if rms_mode == "per_stream":
            z = _match(z, x)
        else:
            z = _match(z.flatten(-2), x.flatten(-2)).reshape_as(x)
    if token_mask is not None:
        z = torch.where(token_mask[..., None, None], z, x)
    if isinstance(omega, torch.Tensor):
        z = torch.where(omega == 0, x, z)
    return z.reshape_as(final).to(final.dtype)
