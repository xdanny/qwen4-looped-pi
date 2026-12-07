#!/usr/bin/env python3
"""Export an LP snapshot for vLLM, PEFT and MLX, and checksum the publication files on CPU.

python scripts/export_release_artifacts.py --snapshot runs/lp-0002 --out-dir release/v1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from mlx_qwen4_loop import sidecar_metadata
from mlx_qwen4_loop.export_mlx import export_bundle
from mlx_qwen4_loop.export_sushi import export_sushi_bundle, validate_sushi_bundle
from qwen4_looped_pi.colab_ledger import atomic_json
from qwen4_looped_pi.config import (
    BASE_MODEL,
    BASE_REVISION,
    LoopedQwen4Config,
    ProfileManifest,
)
from qwen4_looped_pi.loop_modules import count_adapter_parameters
from qwen4_looped_pi.model import LoopedQwen4MoeWrapper
from scripts.colab_stage1_train import (
    TOY_MODEL,
    TOY_REVISION,
    alias_weights,
    load_snapshot,
    publish_directory,
    toy_configs,
)
from vllm_qwen4_loop.layers import Policy, digest, read_profile, validate_checkpoint


def load_joint(snapshot):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    profile = ProfileManifest.from_json(snapshot / "profile.json")
    stats = snapshot / "stats.json"
    if not profile.pi_enabled or (stats.exists() and json.loads(stats.read_text())["arm"] != "LP"):
        raise ValueError("Select a joint LP snapshot with Pi enabled")
    vllm_policy = None
    if (profile.base_model, profile.base_revision) == (TOY_MODEL, TOY_REVISION):
        text, loop = toy_configs()
        if profile.schema_version == "qwen4_loop_pi_v2":
            loop = profile.resolved_config()
    elif (profile.base_model, profile.base_revision) == (BASE_MODEL, BASE_REVISION):
        _, vllm_policy = read_profile(snapshot / "profile.json")
        loop = profile.resolved_config()
        text = Qwen4MoeTextConfig(
            num_experts=256,
            layer_types=[
                "indexed_attention" if i % 4 == 3 else "linear_attention"
                for i in range(loop.num_hidden_layers)
            ],
        )
    else:
        raise ValueError("Unknown adapter base model or revision")
    # Build just the shapes of the backbone. Only the two adapter banks get physical storage.
    with torch.device("meta"):
        wrapper = LoopedQwen4MoeWrapper(
            Qwen4MoeForCausalLM(text),
            loop,
            base_model_id=profile.base_model,
            base_revision=profile.base_revision,
        )
    wrapper.loop.to_empty(device="cpu")
    wrapper.pi.to_empty(device="cpu")
    load_snapshot(wrapper, snapshot)
    raw = wrapper._adapter_tensors()
    if profile.base_model == BASE_MODEL:
        validate_checkpoint(raw, vllm_policy or Policy(2, True))
    if any(not t.isfinite().all() for t in raw.values()):
        raise ValueError("The snapshot contains nonfinite adapter weights")
    counts = count_adapter_parameters(loop, text)
    for family in ("pi", "loop"):
        if sum(v.numel() for k, v in raw.items() if k.startswith(family + ".")) != counts[family]:
            raise ValueError(f"{family} parameter count differs from the declared model")
    return wrapper, raw, profile, counts, vllm_policy


def serving_profile(source, weight_hash, depth, omega):
    fields = {
        "num_passes": depth,
        "pi_enabled": True,
        "loop_cd_omega": omega,
        "loop_cd_ref": "first",
        "loop_cd_rms_match": True,
    }
    return replace(
        source,
        **fields,
        loop_config={**source.loop_config, **fields, "carry_suppressed": False},
        adapter_sha256=weight_hash,
        pi_sha256=weight_hash,
    )


def inventory_file(path):
    count = parameters = 0
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as f:
            names = f.keys()
            count = len(names)
            parameters = sum(math.prod(f.get_slice(name).get_shape()) for name in names)
    return {"sha256": digest(path), "bytes": path.stat().st_size, "tensors": count, "parameters": parameters}


def export(snapshot, destination):
    with publish_directory(destination) as stage:
        wrapper, raw, source, counts, vllm_policy = load_joint(snapshot)
        is_v2 = source.schema_version == "qwen4_loop_pi_v2"
        weights = stage / "ckpt_final.safetensors"
        save_file(raw, weights)
        weight_hash = digest(weights)
        # The vLLM plugin resolves the unified checkpoint by this sibling name.
        alias_weights(weights, stage / "adapter.safetensors")
        wrapper.export_pi_peft(stage / "pi_only_peft")
        profile_specs = (("t2", 2, 0.0), ("t3", 3, 0.0), ("t2_cd015", 2, 0.15))
        if is_v2:
            profile_specs = (*profile_specs, ("t3_cd015", 3, 0.15), ("t4", 4, 0.0))
        for name, depth, omega in profile_specs:
            path = stage / f"profile_{name}.json"
            serving_profile(source, weight_hash, depth, omega).to_json(path)
        mlx_specs = (("default_t2", 2), ("default_t3", 3), ("pi_only_t1", 1))
        if is_v2:
            mlx_specs = (("default_t2", 2), ("default_t3", 3), ("default_t4", 4), ("pi_only_t1", 1))
        for name, depth in mlx_specs:
            folder = stage / "mlx" / name
            base_pol = vllm_policy if vllm_policy is not None else Policy(depth, True)
            export_pol = replace(base_pol, num_passes=depth, pi_enabled=True, loop_cd_omega=0.0)
            export_bundle(
                raw,
                export_pol,
                folder,
                {"adapter": weight_hash},
                pi_only=depth == 1,
                profile_hash=digest(stage / f"profile_t{depth}.json") if depth > 1 else None,
                strip_zero_loras=is_v2 and depth > 1,
            )
            meta = sidecar_metadata(folder)
            if depth == 1 and (
                meta["mlx_lora_sha256"] != digest(folder / "adapters.safetensors")
                or meta["mlx_lora_config_sha256"] != digest(folder / "adapter_config.json")
            ):
                raise ValueError("Pi-only MLX export digest mismatch")
        if is_v2 and vllm_policy is not None and vllm_policy.bridge_recipe == "titus":
            if vllm_policy.pi_pass_mode == "final_pass_only":
                for name, depth in (("default_t2", 2), ("default_t3", 3)):
                    sfolder = stage / "sushi" / name
                    spol = replace(vllm_policy, num_passes=depth, pi_enabled=True, loop_cd_omega=0.0)
                    export_sushi_bundle(
                        raw,
                        spol,
                        sfolder,
                        source_ckpt="ckpt_final.safetensors",
                        strip_zero_loras=True,
                    )
                    validate_sushi_bundle(sfolder)
        files = {
            p.relative_to(stage).as_posix(): inventory_file(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        for name, expected in (
            ("ckpt_final.safetensors", counts["joint"]),
            ("pi_only_peft/adapter_model.safetensors", counts["pi"]),
            ("mlx/pi_only_t1/adapters.safetensors", counts["pi"]),
        ):
            if files[name]["parameters"] != expected:
                raise ValueError(f"Incorrect number of exported parameters in {name}")
        manifest = {
            "schema_version": source.schema_version,
            "base_model": source.base_model,
            "base_revision": source.base_revision,
            "renderer_hash": source.renderer_hash,
            "source_profile_sha256": digest(snapshot / "profile.json"),
            "parameters": counts,
            "files": files,
        }
        atomic_json(stage / "manifest.json", manifest)
        hashes = {k: v["sha256"] for k, v in files.items()}
        hashes["manifest.json"] = digest(stage / "manifest.json")
        (stage / "SHA256SUMS").write_text("".join(f"{h}  {name}\n" for name, h in sorted(hashes.items())))
    return {
        "out_dir": str(destination),
        "parameters": counts,
        "checksummed_files": len(hashes),
        "adapter_sha256": weight_hash,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", required=True, type=Path, help="Final joint policy directory")
    p.add_argument("--out-dir", required=True, type=Path, help="New publication directory")
    args = p.parse_args(argv)
    print(json.dumps(export(args.snapshot, args.out_dir)), flush=True)


if __name__ == "__main__":
    main()
