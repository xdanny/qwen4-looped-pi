"""Export a fixed policy on a CPU machine. Apple MLX is only needed for inference."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from vllm_qwen4_loop.layers import (
    GEOMETRY, QSA, Policy, digest, folded_tensors, load_checkpoint, read_profile, validate_checkpoint,
)
from . import FORMAT, FORMAT_V2, POLICY_FIELDS, POLICY_FIELDS_V2, SCHEMA, SCHEMA_V2, sidecar_metadata


def export_bundle(raw, policy, output, source_hashes, *, dtype=torch.bfloat16, pi_only=False,
                  profile_hash=None, strip_zero_loras=False):
    if pi_only and (policy.num_passes != 1 or not policy.pi_enabled or policy.control_t1):
        raise ValueError("An MLX LoRA export requires T=1 and Pi enabled")
    v2 = policy.schema_version == SCHEMA_V2 or strip_zero_loras or policy.control_t1
    if v2:
        validate_checkpoint(raw, policy)
    present = []
    tensors = {}
    for key, value in folded_tensors(raw, policy, strip_zero_loras=strip_zero_loras,
                                     dtype=dtype, present_sites=present).items():
        gate = key.startswith("pass.") or key.rsplit(".", 1)[-1].startswith("norm")
        precision = torch.float32 if policy.bridge_recipe == "titus" and gate else dtype
        tensors[key] = value.to(dtype=precision, device="cpu").contiguous().clone()
        if v2 and not torch.isfinite(tensors[key]).all():
            raise ValueError(f"Nonfinite exported tensor {key}")
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        weights = stage / "loop_adapter_mlx.safetensors"
        meta = dict(format=FORMAT, schema_version=SCHEMA, T=policy.num_passes,
                    pi_enabled=policy.pi_enabled, loop_cd_omega=policy.loop_cd_omega,
                    loop_cd_ref=policy.loop_cd_ref, loop_cd_rms_match=policy.loop_cd_rms_match,
                    carry_suppressed=policy.carry_suppressed,
                    source_sha256=source_hashes, profile_sha256=profile_hash,
                    dtype=str(dtype).split(".")[-1], tensor_count=len(tensors))
        if v2:
            resolved = asdict(policy)
            meta.update({k: resolved[k] for k in POLICY_FIELDS_V2 if k in resolved})
            meta.update(format=FORMAT_V2, schema_version=SCHEMA_V2, source_schema_version=policy.schema_version,
                        hc_count=GEOMETRY["hc_count"], hidden_size=GEOMETRY["hidden_size"],
                        gate_encoding="effective", matrix_dtype=meta["dtype"],
                        gate_dtype="float32" if policy.bridge_recipe == "titus" else meta["dtype"],
                        strip_zero_loras=strip_zero_loras, present_sites=present, mixer_layers=list(policy.mixer_layers))
        keys = POLICY_FIELDS_V2 if v2 else POLICY_FIELDS
        header = json.dumps({k: meta[k] for k in keys}, separators=(",", ":"), sort_keys=True)
        save_file(tensors, str(weights), metadata={"format": meta["format"], "policy": header})
        meta["sha256"] = digest(weights)
        if pi_only:
            lora, keys = {}, []
            for i in policy.pi_qsa_layers:
                for site in QSA:
                    dst = f"model.layers.{i}.self_attn.{site}"
                    keys.append(dst)
                    for name in ("A", "B"):
                        val = raw[f"pi.lora.{i}.{site}.{name}"]
                        lora[f"{dst}.lora_{name.lower()}"] = val.T.to(dtype).contiguous()
            save_file(lora, str(stage / "adapters.safetensors"))
            config = dict(fine_tune_type="lora", num_layers=0, lora_parameters=dict(
                rank=policy.pi_lora_rank, scale=policy.pi_lora_alpha / policy.pi_lora_rank, dropout=0.0, keys=keys))
            (stage / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
            meta["mlx_lora_sha256"] = digest(stage / "adapters.safetensors")
            meta["mlx_lora_config_sha256"] = digest(stage / "adapter_config.json")
        manifest = stage / "loop_adapter_mlx.json"
        manifest.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")
        if v2:
            sidecar_metadata(stage)
        directory_fd = os.open(output, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            existing = output / manifest.name
            if not pi_only and existing.exists():
                prior = json.loads(existing.read_text())
                if prior.get("format") in (FORMAT, FORMAT_V2) and prior.get("mlx_lora_sha256"):
                    for name in ("adapters.safetensors", "adapter_config.json"):
                        (output / name).unlink(missing_ok=True)
            for path in sorted(stage.iterdir(), key=lambda p: p == manifest):
                path.replace(output / path.name)
        finally:
            os.close(directory_fd)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=os.environ.get("QWEN4_LOOP_PROFILE"))
    parser.add_argument("--checkpoint", "--ckpt", type=Path, help="Loop or joint canonical safetensors")
    parser.add_argument("--pi-checkpoint", type=Path, help="Separate canonical Pi safetensors")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-passes", "--T", type=int)
    parser.add_argument("--pi-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--loop-cd-omega", "--cd-omega", type=float)
    parser.add_argument("--loop-cd-ref", choices=("first", "previous"), help="Core exit used by LoopCD-Hidden")
    parser.add_argument("--loop-cd-rms-match", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--control-t1", action="store_true", help="Run the trained core and Coda updates at depth one")
    parser.add_argument("--strip-zero-loras", action="store_true", help="Omit constituents whose stored B is all zero")
    parser.add_argument("--pi-only", action="store_true", help="Export T=1 and native MLX-LM LoRA files")
    args = parser.parse_args(argv)
    path = Path(args.profile) if args.profile else Path("profile.json")
    if args.profile:
        manifest, policy = read_profile(path, control_t1=False)
    else:
        manifest, policy = {}, Policy(2, True)
    if args.pi_only and (args.num_passes not in (None, 1) or args.pi_enabled is False or args.control_t1):
        parser.error("--pi-only requires T=1 and Pi enabled")
    policy = replace(policy, control_t1=args.control_t1 or (policy.control_t1 and not args.pi_only),
                     num_passes=1 if args.pi_only else args.num_passes or policy.num_passes,
                     pi_enabled=True if args.pi_only else
                     (policy.pi_enabled if args.pi_enabled is None else args.pi_enabled),
                     loop_cd_omega=policy.loop_cd_omega if args.loop_cd_omega is None else args.loop_cd_omega,
                     loop_cd_ref=args.loop_cd_ref or policy.loop_cd_ref,
                     loop_cd_rms_match=(policy.loop_cd_rms_match if args.loop_cd_rms_match is None
                                        else args.loop_cd_rms_match))
    raw, hashes = load_checkpoint(path, manifest, policy, checkpoint=args.checkpoint,
                                  pi_checkpoint=args.pi_checkpoint)
    meta = export_bundle(raw, policy, args.out_dir, hashes, pi_only=args.pi_only,
                         profile_hash=digest(path) if args.profile else None, strip_zero_loras=args.strip_zero_loras)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
