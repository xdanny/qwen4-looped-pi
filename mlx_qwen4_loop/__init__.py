"""Portable metadata for MLX serving. Importing the package needs only Python."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

FORMAT = "qwen4_loop_pi_mlx_v1"
SCHEMA = "qwen4_loop_pi_v1"
TAPS = (15, 19, 23, 27)
POLICY_FIELDS = ("T", "pi_enabled", "loop_cd_omega", "loop_cd_ref", "loop_cd_rms_match",
                 "carry_suppressed", "source_sha256", "profile_sha256")
FORMAT_V2 = "qwen4_loop_pi_mlx_v2"
SCHEMA_V2 = "qwen4_loop_pi_v2"
POLICY_FIELDS_V2 = POLICY_FIELDS + (
    "source_schema_version", "bridge_recipe", "s_hat_mode", "delta_rms_match", "mixer_layers",
    "mixer_source", "pi_pass_mode", "control_t1", "anchor_only", "loop_cd_rms_mode",
    "loop_cd_outlier_thresh", "loop_cd_guard_tool_calls", "max_passes", "max_trained_passes",
    "per_pass_conditioning", "entry_rank", "mixer_rank", "loop_lora_rank", "loop_lora_alpha",
    "gate_lora_rank", "coda_lora_layers", "coda_lora_rank", "coda_gate_lora_rank", "pi_lora_rank",
    "pi_lora_alpha", "hc_count", "hidden_size", "gate_encoding", "matrix_dtype", "gate_dtype",
    "strip_zero_loras", "present_sites", "tensor_count", "pi_qsa_layers", "force_carry", "max_extra_passes",
)
BASES = {
    "mlx-community/Qwen4-35B-A3B-4bit-text": "a273992c21ffb7ce7fdfd67c360a6497d5bb364f",
    "mlx-community/Qwen4-35B-A3B-6bit-text": "fecea25b27ab18ee40217e20f1e5277ec10cf472",
    "mlx-community/Qwen4-35B-A3B-8bit": "b53e4e4ca4baad8b669c019e3d84f5235bbc3f91",
    "Qwen/Qwen4-35B-A3B": "849378c8db0d4537b7c6731738147378729d8920",
    "mlx-community/Qwen4-35B-A3B-4bit": "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
    "mlx-community/Qwen4-35B-A3B-6bit": "019909c5435af1b764de1d342cfd710d1e90fbcb",
    "unsloth/Qwen4-35B-A3B-MLX-4bit": "a24adf00bacd9ff46c46471bc98c6985fca48b9d",
    "mlx-community/Qwen4-35B-A3B-oQ4e-mtp": "1818a053e7a73515b84be7661dd628c4db7e375f",
    "mlx-community/Qwen4-35B-A3B-oQ6e-mtp": "4d0d781bd280aa98bddad170406e1837d10f01ce",
    "mlx-community/Qwen4-35B-A3B-oQ8e-mtp": "29cb24835d3c523ee1a1ebc70e29a33d450f61c0",
}
MAC_PRESETS = {
    "unsloth-dynamic": "unsloth/Qwen4-35B-A3B-MLX-4bit",
    "32gb": "mlx-community/Qwen4-35B-A3B-4bit-text",
    "48gb": "mlx-community/Qwen4-35B-A3B-6bit-text",
    "64gb": "mlx-community/Qwen4-35B-A3B-8bit",
    "128gb": "Qwen/Qwen4-35B-A3B",
}

# (out, in) for the supported 35B decoder's logical projections, before native packing.
_PROJECTION_WIDTHS = {
    "self_attn.q_proj": (8192, 2048), "self_attn.k_proj": (512, 2048),
    "self_attn.v_proj": (512, 2048), "self_attn.o_proj": (2048, 4096),
    "linear_attn.in_proj_qkv": (8192, 2048), "linear_attn.in_proj_z": (4096, 2048),
    "linear_attn.in_proj_a": (32, 2048), "linear_attn.in_proj_b": (32, 2048),
    "linear_attn.out_proj": (2048, 4096), "mlp.gate": (256, 2048),
    "mlp.shared_expert.gate_proj": (512, 2048), "mlp.shared_expert.up_proj": (512, 2048),
    "mlp.shared_expert.down_proj": (2048, 512),
}


def _eligible_sites(meta):
    eligible = {}
    T = meta["T"]
    order = [*range(12), *(list(range(12, 28)) * T), *range(28, 40)]
    for visit, layer in enumerate(order):
        core = 12 <= layer < 28
        p = 1 + (visit - 12) // 16 if core else T
        if layer % 4 == 3:
            proj = ["self_attn." + key + "_proj" for key in ("q", "k", "v", "o")]
        else:
            proj = ["linear_attn." + key for key in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")]
        for site in [*proj, "mlp.gate", *("mlp.shared_expert." + k + "_proj" for k in ("gate", "up", "down"))]:
            ranks = {}
            if (meta["pi_enabled"] and layer in meta["pi_qsa_layers"] and site.startswith("self_attn.")
                    and (meta["pi_pass_mode"] == "all_passes" or p == T)):
                ranks["pi"] = meta["pi_lora_rank"]
            if core and (p > 1 or meta["control_t1"]):
                rank = meta["gate_lora_rank" if site == "mlp.gate" else "loop_lora_rank"]
            elif 28 <= layer < 28 + meta["coda_lora_layers"] and (T > 1 or meta["control_t1"]):
                rank = meta["coda_gate_lora_rank" if site == "mlp.gate" else "coda_lora_rank"]
            else:
                rank = 0
            if rank:
                ranks["loop"] = min(rank, *_PROJECTION_WIDTHS[site]) if meta["hidden_size"] == 2048 else rank
            if ranks:
                eligible[visit, site] = ranks
    return eligible


def _validate_v2(meta, tensors):
    titus = meta["source_schema_version"] == SCHEMA_V2
    recipe = "titus" if titus else "pi_v1_selectors"
    if (meta["source_schema_version"] not in (SCHEMA, SCHEMA_V2) or meta["bridge_recipe"] != recipe
            or meta["gate_encoding"] != "effective"):
        raise ValueError("Invalid source schema, mixer layers or gate encoding")
    for field, supported in (("mixer_layers", TAPS), ("pi_qsa_layers", (*TAPS, 31))):
        layers = meta[field]
        if (not isinstance(layers, list) or any(type(i) is not int or i not in supported for i in layers)
                or len(layers) != len(set(layers))):
            raise ValueError(f"Invalid {field} in sidecar")
    for field in ("control_t1", "anchor_only", "force_carry", "loop_cd_guard_tool_calls", "delta_rms_match",
                  "per_pass_conditioning", "strip_zero_loras"):
        if type(meta[field]) is not bool:
            raise ValueError(f"Invalid sidecar flag {field}")
    for key, choices in (("pi_pass_mode", ("all_passes", "final_pass_only")),
                         ("s_hat_mode", ("mul_ref_rms", "rms_match")), ("mixer_source", ("layer_tap", "core_exit")),
                         ("loop_cd_rms_mode", ("per_stream", "global"))):
        if meta[key] not in choices:
            raise ValueError(f"Invalid {key} in sidecar")
    for field in ("hc_count", "hidden_size", "entry_rank", "mixer_rank", "max_passes", "max_trained_passes",
                  "pi_lora_rank", "max_extra_passes", "gate_lora_rank", "loop_lora_rank", "coda_gate_lora_rank", "coda_lora_rank",
                  "coda_lora_layers"):
        if type(meta[field]) is not int or meta[field] < 0:
            raise ValueError(f"Invalid dimension {field}")
    if (meta["hc_count"] != 4 or min(meta[k] for k in ("entry_rank", "mixer_rank", "hidden_size")) < 1
            or (meta["pi_enabled"] and meta["pi_lora_rank"] == 0) or not 1 <= meta["max_trained_passes"] <= meta["max_passes"] or meta["coda_lora_layers"] > 12
            or (meta["control_t1"] and (meta["T"] != 1 or meta["loop_cd_omega"] != 0))):
        raise ValueError("Invalid control or sidecar geometry")
    for field in ("loop_cd_outlier_thresh", "loop_lora_alpha", "pi_lora_alpha"):
        if type(meta[field]) not in (int, float) or not math.isfinite(meta[field]):
            raise ValueError(f"Invalid {field}")
    dtype_tags = {"float16": "F16", "bfloat16": "BF16", "float32": "F32"}
    if (meta["matrix_dtype"] not in dtype_tags or meta["dtype"] != meta["matrix_dtype"]
            or meta["gate_dtype"] != ("float32" if titus else meta["matrix_dtype"])
            or meta["loop_cd_outlier_thresh"] < 0):
        raise ValueError("Invalid MLX sidecar precision or outlier threshold")
    matrix_dtype, gate_dtype = dtype_tags[meta["matrix_dtype"]], dtype_tags[meta["gate_dtype"]]
    expected = set()

    def tensor(key, dtype, shape):
        spec = tensors.get(key, {})
        if spec.get("dtype") != dtype or len(spec.get("shape", [])) != len(shape) or any(
                n <= 0 or (m is not None and m != n) for m, n in zip(shape, spec["shape"])):
            raise ValueError(f"Invalid MLX sidecar tensor {key}")
        expected.add(key)

    hd = [meta["hc_count"], meta["hidden_size"]]
    width = math.prod(hd)
    if meta["T"] > 1:
        for name in ("entry", *(f"mixers.{lid}" for lid in meta["mixer_layers"])):
            entry = name == "entry"
            rank = meta["entry_rank" if entry else "mixer_rank"]
            tensor(name + ".A", matrix_dtype, [rank, 2 * width if entry else width])
            tensor(name + ".B", matrix_dtype, [width, rank])
            if not titus:
                tensor(name + ".C", matrix_dtype, [hd[0], rank])
            for norm in (("norm_s", "norm_a") if entry else ("norm",)):
                tensor(name + "." + norm, gate_dtype, hd)
            gates = ("g_state", "g_mix") if entry else (("delta_kappa", "gamma") if titus else ("g_scale", "g_carry"))
            for p in range(2, meta["T"] + 1):
                for gate in gates:
                    tensor(f"pass.{p}.{name}.{gate}", gate_dtype, hd)

    eligible = _eligible_sites(meta)
    seen = []
    for record in meta["present_sites"]:
        key = (record["visit"], record["site"])
        ranks = record["ranks"]
        allowed = eligible.get(key)
        if (type(key[0]) is not int or not allowed or not ranks
                or any(type(r) is not int or r != allowed.get(kind) for kind, r in ranks.items())
                or (not meta["strip_zero_loras"] and ranks != allowed)):
            raise ValueError(f"Invalid MLX factor coverage for {key}")
        seen.append(key)
        prefix = f"visits.{key[0]}.{key[1]}"
        rank = sum(ranks.values())
        out_dim, in_dim = _PROJECTION_WIDTHS[key[1]] if meta["hidden_size"] == 2048 else (None, None)
        tensor(prefix + ".A", matrix_dtype, [rank, in_dim])
        tensor(prefix + ".B", matrix_dtype, [out_dim, rank])
    if (seen != sorted(set(seen)) or (not meta["strip_zero_loras"] and set(seen) != eligible.keys())
            or expected != tensors.keys() or len(expected) != meta["tensor_count"]):
        raise ValueError("MLX tensor coverage disagrees with the manifest")


def sidecar_metadata(directory):
    root = Path(directory)
    meta = json.loads((root / "loop_adapter_mlx.json").read_text())
    v2 = meta["format"] == FORMAT_V2
    if (meta["format"], meta["schema_version"]) not in ((FORMAT, SCHEMA), (FORMAT_V2, SCHEMA_V2)):
        raise ValueError("Unsupported MLX adapter schema")
    keys = POLICY_FIELDS_V2 if v2 else POLICY_FIELDS
    if not v2 and set(POLICY_FIELDS_V2[len(POLICY_FIELDS):]) & meta.keys() - {"tensor_count"}:
        raise ValueError("Unexpected v2 fields in a v1 MLX sidecar")
    if type(meta["T"]) is not int or not 1 <= meta["T"] <= (meta["max_passes"] if v2 else 3):
        raise ValueError("Invalid pass count in sidecar")
    for flag in ("pi_enabled", "loop_cd_rms_match", "carry_suppressed"):
        if type(meta[flag]) is not bool:
            raise ValueError(f"Invalid sidecar flag {flag}")
    if not math.isfinite(meta["loop_cd_omega"]) or meta["loop_cd_ref"] not in ("first", "previous"):
        raise ValueError("Invalid LoopCD settings in sidecar")
    with (root / "loop_adapter_mlx.safetensors").open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
        if meta["sha256"] != actual:
            raise ValueError("MLX sidecar SHA-256 mismatch")
        f.seek(0)
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError("Invalid safetensors header size")
        tensors = json.loads(f.read(size))
        header = tensors.pop("__metadata__")
    if header["format"] != meta["format"] or json.dumps(json.loads(header["policy"]), sort_keys=True) != json.dumps(
            {k: meta[k] for k in keys}, sort_keys=True):
        raise ValueError("MLX tensor file and JSON describe different policies")
    if v2:
        _validate_v2(meta, tensors)
    return meta
