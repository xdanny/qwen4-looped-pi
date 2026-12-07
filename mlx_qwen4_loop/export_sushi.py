"""Export fixed-depth sushi Cooler sidecars from a canonical v2 profile on CPU."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_qwen4_loop.layers import (
    GEOMETRY, TAPS, adapter_path, digest, fold_bridge, fold_site, load_checkpoint, read_profile, sites, validate_checkpoint, visits,
)

FORMAT = "mlx_serve_looped_qwen4_exp_v1"
MANIFEST = "loop_adapter_mlx.json"
WEIGHTS = "loop_adapter_mlx.safetensors"
LORA = re.compile(r"(pass\.([1-9]\d*)|coda)\.layers\.(\d+)\.(.+)\.(a_t|b_eff_t)")


def _foreign_weights(raw, policy, dtype, strip):
    tensors = {}
    for p in range(2, policy.num_passes + 1):
        for name in ("entry", *(f"mixers.{i}" for i in policy.mixer_layers)):
            fields = fold_bridge(raw, name, p, policy.num_passes, policy)
            entry = name == "entry"
            dst = "workspace_entry" if entry else "mixer." + name.split(".")[1]
            ab = "entry" if entry else "mix"
            if p == 2:
                for axis in ("A", "B"):
                    tensors[f"{dst}.{ab}_{axis.lower()}_t"] = fields[axis].T.to(dtype).contiguous()
                for norm in (("norm_a", "norm_s") if entry else ("norm",)):
                    tensors[f"{dst}.{norm}.weight"] = fields[norm].contiguous()
            gates = (("gs_tanh", "g_state"), ("gm", "g_mix")) if entry else (
                ("one_plus_dkappa", "delta_kappa"), ("gamma", "gamma"))
            for key, field in gates:
                coeff = fields[field]
                if policy.anchor_only:
                    coeff = torch.zeros_like(coeff)
                if field == "delta_kappa":
                    coeff = 1 + coeff
                tensors[f"pass.{p - 1}.{dst}.{key}"] = coeff.contiguous()

    coda_end = 28
    for _, lid, p in visits(policy.num_passes):
        for site in sites(lid):
            pair = fold_site(raw, lid, site, p, policy, dtype=dtype, strip_zero_loras=strip)
            if pair is None:
                continue
            if lid < 28 and p == 1:
                if torch.count_nonzero(pair[1].to(dtype)):
                    raise ValueError("sushi has no first-pass core LoRA hook for all_passes Pi. "
                                     "Select --loop-only explicitly or use the native MLX sidecar.")
                continue
            if lid >= 28:
                coda_end = max(coda_end, lid + 1)
            prefix = "coda" if lid >= 28 else f"pass.{p - 1}"
            suffix = site + ".lora_proj" if site == "mlp.gate" else site
            stem = f"{prefix}.layers.{lid}.{suffix}"
            tensors[stem + ".a_t"] = pair[0].T.to(dtype).contiguous()
            tensors[stem + ".b_eff_t"] = pair[1].T.to(dtype).contiguous()
    return tensors, coda_end - 28


def validate_sushi_bundle(directory):
    root = Path(directory)
    meta = json.loads((root / MANIFEST).read_text())
    path = root / WEIGHTS
    if meta["format"] != FORMAT or meta["sushi_compat"] is not True:
        raise ValueError("Invalid sushi Cooler sidecar format")
    if meta["sha256"] != digest(path):
        raise ValueError("sushi sidecar SHA-256 mismatch")
    dtype = {"bfloat16": "BF16", "float16": "F16"}[meta["dtype"]]
    h, d = meta["hc_count"], meta["hidden_size"]
    T, mixers = meta["num_passes"], meta["mixer_layers"]
    if (T not in (2, 3) or (meta["core_start"], meta["core_end"], h, d) !=
            (12, 28, GEOMETRY["hc_count"], GEOMETRY["hidden_size"]) or
            sorted(set(mixers)) != sorted(mixers) or not set(mixers) <= set(TAPS)):
        raise ValueError("Invalid sushi model geometry")
    if (meta["mixer_source"] not in ("core_exit", "layer_tap") or meta["s_hat_mode"] not in ("mul_ref_rms", "rms_match")
            or meta["loop_cd_ref"] not in ("first", "prev") or meta["loop_cd_rms_mode"] not in ("per_stream", "global")
            or meta["loop_cd_omega"] != 0 or type(meta["delta_rms_match"]) is not bool):
        raise ValueError("Unsupported sushi recurrence or LoopCD settings")
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        remaining = keys.copy()

        def check(key, shape, tag):
            if key not in remaining:
                raise ValueError(f"Missing sushi tensor {key}")
            remaining.remove(key)
            tensor = f.get_slice(key)
            dims = tensor.get_shape()
            if (tensor.get_dtype() != tag or len(dims) != len(shape)
                    or any(v <= 0 or (n is not None and v != n) for v, n in zip(dims, shape))
                    or not torch.isfinite(f.get_tensor(key)).all()):
                raise ValueError(f"Invalid sushi tensor {key}")
            return dims

        for lid in (None, *mixers):
            entry = lid is None
            name, ab = ("workspace_entry", "entry") if entry else (f"mixer.{lid}", "mix")
            _, rank = check(f"{name}.{ab}_a_t", [(2 if entry else 1) * h * d, None], dtype)
            check(f"{name}.{ab}_b_t", [rank, h * d], dtype)
            for norm in (("norm_a", "norm_s") if entry else ("norm",)):
                check(f"{name}.{norm}.weight", [h, d], "F32")
            for q in range(1, T):
                for gate in (("gs_tanh", "gm") if entry else ("gamma", "one_plus_dkappa")):
                    check(f"pass.{q}.{name}.{gate}", [h, d], "F32")

        coda_end = 28
        for key in sorted(remaining.copy()):
            if key not in remaining:
                continue
            match = LORA.fullmatch(key)
            if not match:
                raise ValueError(f"Unexpected sushi tensor {key}")
            prefix, q, lid, site, _ = match.groups()
            lid = int(lid)
            if prefix == "coda":
                if not 28 <= lid < 40:
                    raise ValueError(f"Invalid Coda site {key}")
                coda_end = max(coda_end, lid + 1)
            elif not (1 <= int(q) < T and 12 <= lid < 28):
                raise ValueError(f"Invalid repeated-core site {key}")
            if site == "mlp.gate":
                raise ValueError("sushi requires mlp.gate.lora_proj for router LoRA")
            logical = "mlp.gate" if site == "mlp.gate.lora_proj" else site
            if logical not in sites(lid):
                raise ValueError(f"Unknown sushi target {key}")
            out_dim, in_dim = sites(lid)[logical]
            stem = key.rsplit(".", 1)[0]
            _, rank = check(stem + ".a_t", [in_dim, None], dtype)
            check(stem + ".b_eff_t", [rank, out_dim], dtype)
        if coda_end - 28 != meta["coda_lora_layers"] or len(keys) != meta["tensor_count"]:
            raise ValueError("sushi tensor count or Coda span disagrees with manifest")
    return meta


def export_sushi_bundle(raw, policy, output, *, source_ckpt, source_schema=None,
                        dtype=torch.bfloat16, strip_zero_loras=True, loop_only=False):
    """Write one Cooler bundle. Sparse pairs use zero-based extra passes and physical Coda IDs."""
    if policy.bridge_recipe != "titus":
        raise ValueError("sushi cannot represent the v1 learned sigmoid selectors")
    if policy.num_passes not in (2, 3) or policy.control_t1:
        raise ValueError("Cooler sidecars require a repeated core at T=2 or T=3")
    if policy.loop_cd_omega != 0:
        raise ValueError("sushi gates nonzero LoopCD on thinking state. Use omega=0 for an exact export.")
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Cooler matrices require float16 or bfloat16")
    validate_checkpoint(raw, policy)
    if loop_only:
        policy = replace(policy, pi_enabled=False)
    tensors, coda_count = _foreign_weights(raw, policy, dtype, strip_zero_loras)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        save_file(tensors, stage / WEIGHTS)
        meta = dict(format=FORMAT, source_ckpt=str(source_ckpt), source_schema=source_schema or policy.schema_version,
                    sha256=digest(stage / WEIGHTS), num_passes=policy.num_passes, core_start=12, core_end=28,
                    hc_count=GEOMETRY["hc_count"], hidden_size=GEOMETRY["hidden_size"], mixer_layers=list(policy.mixer_layers),
                    mixer_source=policy.mixer_source, s_hat_mode=policy.s_hat_mode, delta_rms_match=policy.delta_rms_match,
                    sushi_compat=True, strip_zero_loras=strip_zero_loras, max_trained_passes=policy.max_trained_passes,
                    coda_lora_layers=coda_count, gate_lora_rank=policy.gate_lora_rank,
                    coda_gate_lora_rank=policy.coda_gate_lora_rank, loop_cd_omega=policy.loop_cd_omega,
                    loop_cd_ref="prev" if policy.loop_cd_ref == "previous" else "first",
                    loop_cd_rms_mode=policy.loop_cd_rms_mode, loop_cd_rms_match=policy.loop_cd_rms_match,
                    has_dflash_bridges=False, dtype=str(dtype).removeprefix("torch."), tensor_count=len(tensors))
        (stage / MANIFEST).write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        validate_sushi_bundle(stage)
        fd = os.open(output, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            (stage / WEIGHTS).replace(output / WEIGHTS)
            (stage / MANIFEST).replace(output / MANIFEST)
        finally:
            os.close(fd)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--checkpoint", "--ckpt", type=Path)
    parser.add_argument("--pi-checkpoint", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True, help="Release root containing sushi/default_t2 and default_t3")
    parser.add_argument("--num-passes", "--T", type=int, choices=(2, 3), nargs="+", default=[2, 3])
    parser.add_argument("--strip-zero-loras", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loop-only", action="store_true", help="Explicitly exclude Pi from the exported policy")
    parser.add_argument("--cd-omega", type=float)
    args = parser.parse_args(argv)
    manifest, source = read_profile(args.profile, control_t1=False)
    provenance = manifest.get("source_provenance") or {}
    source_file = provenance.get("source_file") or str(args.checkpoint or adapter_path(args.profile, manifest).name)
    source_format = provenance.get("source_format", source.schema_version).replace("-", "_")
    for depth in args.num_passes:
        policy = replace(source, num_passes=depth, pi_enabled=source.pi_enabled and not args.loop_only,
                         loop_cd_omega=source.loop_cd_omega if args.cd_omega is None else args.cd_omega)
        raw, hashes = load_checkpoint(args.profile, manifest, policy, checkpoint=args.checkpoint, pi_checkpoint=args.pi_checkpoint)
        meta = export_sushi_bundle(raw, policy, args.out_dir / "sushi" / f"default_t{depth}",
                                   source_ckpt=source_file, source_schema=source_format,
                                   strip_zero_loras=args.strip_zero_loras)
        print(json.dumps({"depth": depth, "pi_included": policy.pi_enabled,
                          "source_sha256": hashes, "sha256": meta["sha256"]}))


if __name__ == "__main__":
    main()
