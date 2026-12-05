import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from mlx_qwen4_loop.export_sushi import FORMAT, MANIFEST, WEIGHTS, export_sushi_bundle, main, validate_sushi_bundle
from test_vllm_launch_reload import save_profile
from test_vllm_plugin_logic import tiny_v2
from vllm_qwen4_loop import SCHEMA_V2
from vllm_qwen4_loop.layers import PI_LAYERS, QSA, Policy, digest


@pytest.mark.parametrize("T", [2, 3])
def test_pure_titus_and_final_pass_pi_are_representable(tmp_path, monkeypatch, T):
    policy, raw = tiny_v2(monkeypatch, num_passes=T)
    for pi in (False, True):
        meta = export_sushi_bundle(raw, replace(policy, pi_enabled=pi), tmp_path, source_ckpt="joint")
        assert meta == validate_sushi_bundle(tmp_path)
        assert meta["format"] == FORMAT and meta["coda_lora_layers"] == (4 if pi else 0)
        weights = load_file(tmp_path / WEIGHTS)
        assert len(weights) == (26 if T == 2 else 36) + (40 if pi else 0)
        for lid in PI_LAYERS:
            for site in QSA:
                a = raw[f"pi.lora.{lid}.{site}.A"]
                b = raw[f"pi.lora.{lid}.{site}.B"]
                scope = "coda" if lid == 31 else f"pass.{T-1}"
                key = f"{scope}.layers.{lid}.self_attn.{site}"
                if pi:
                    assert torch.equal(weights[key + ".a_t"], a.T.bfloat16())
                    assert torch.equal(weights[key + ".b_eff_t"], (b.T * 2).bfloat16())
                else:
                    assert key + ".a_t" not in weights
        assert not any(key.startswith("pass.0.") for key in weights)
        if T == 3:
            assert not any(key.startswith("pass.1.layers.") for key in weights)


@pytest.mark.parametrize("T,bridge_count", [(2, 26), (3, 36)])
def test_initial_zero_pi_prunes_only_inactive_pairs(tmp_path, monkeypatch, T, bridge_count):
    policy, raw = tiny_v2(monkeypatch, num_passes=T)
    for key, tensor in raw.items():
        if key.startswith("pi.") and key.endswith(".B"):
            tensor.zero_()

    compact, full = tmp_path / "compact", tmp_path / "full"
    for path, strip in ((compact, True), (full, False)):
        export_sushi_bundle(raw, policy, path, source_ckpt="init", strip_zero_loras=strip)
        meta = validate_sushi_bundle(path)
        assert meta["tensor_count"] == bridge_count + (0 if strip else 40)
        assert meta["coda_lora_layers"] == (0 if strip else 4)

    stripped, unstripped = load_file(compact / WEIGHTS), load_file(full / WEIGHTS)
    for key, tensor in stripped.items():
        assert torch.equal(tensor, unstripped[key])
    for lid in PI_LAYERS:
        scope = "coda" if lid == 31 else f"pass.{T - 1}"
        for proj in QSA:
            stem = f"{scope}.layers.{lid}.self_attn.{proj}"
            assert stem + ".a_t" not in stripped and stem + ".b_eff_t" not in stripped
            assert torch.equal(unstripped[stem + ".a_t"], raw[f"pi.lora.{lid}.{proj}.A"].T.bfloat16())
            assert torch.count_nonzero(unstripped[stem + ".b_eff_t"]) == 0


def test_router_horizon_and_joint_lora_scaling(tmp_path, monkeypatch):
    p, raw = tiny_v2(monkeypatch, loop_lora_rank=2, gate_lora_rank=1, coda_lora_layers=8,
                     coda_lora_rank=2, coda_gate_lora_rank=1, loop_lora_alpha=3.0, loop_cd_ref="previous")
    meta = export_sushi_bundle(raw, p, tmp_path, source_ckpt="joint")
    assert meta["loop_cd_ref"] == "prev" and meta["coda_lora_layers"] == 8
    values = load_file(tmp_path / WEIGHTS)
    router = "loop.layers.12.mlp.gate.lora_proj"
    gate = 1 + raw[router + ".pass_delta"][0] + raw[router + ".rem_delta"][1]
    expected = (raw[router + ".lora_b"] * gate * 3).T.bfloat16()
    assert torch.equal(values["pass.1.layers.12.mlp.gate.lora_proj.b_eff_t"], expected)
    src = "loop.layers.15.self_attn.q_proj"
    gating = 1 + raw[src + ".pass_delta"][1] + raw[src + ".rem_delta"][0]
    b = torch.cat((raw["pi.lora.15.q_proj.B"]*2, raw[src + ".lora_b"]*gating*1.5), 1)
    assert torch.equal(values["pass.2.layers.15.self_attn.q_proj.b_eff_t"], b.T.bfloat16())
    assert torch.equal(values["coda.layers.35.mlp.gate.lora_proj.b_eff_t"],
                       (raw["loop.layers.35.mlp.gate.lora_proj.lora_b"] * 3).T.bfloat16())


def test_unrepresentable_pi_cd_and_selectors_do_not_silently_change_policy(tmp_path, monkeypatch):
    p, raw = tiny_v2(monkeypatch, pi_pass_mode="all_passes")
    for policy, reason in [(p, "first-pass"), (replace(p, loop_cd_omega=.2), "thinking"),
                           (Policy(2, True), "selectors"), (replace(p, control_t1=True), "T=2")]:
        with pytest.raises(ValueError, match=reason):
            export_sushi_bundle(raw, policy, tmp_path, source_ckpt="test")
    assert not list(tmp_path.iterdir())
    export_sushi_bundle(raw, p, tmp_path, loop_only=True, source_ckpt="joint")
    assert len(load_file(tmp_path / WEIGHTS)) == 36


def test_sushi_cli_writes_both_release_paths_and_validates_file(tmp_path, monkeypatch):
    p, raw = tiny_v2(monkeypatch)
    profile = save_profile(tmp_path / "source", p, raw)
    main(["--profile", str(profile), "--out-dir", str(tmp_path)])
    for T in (2, 3):
        out = tmp_path / "sushi" / f"default_t{T}"
        meta = validate_sushi_bundle(out)
        assert meta["num_passes"] == T and meta["source_ckpt"] == "adapter.safetensors"
    with (out / WEIGHTS).open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        validate_sushi_bundle(out)
    weights = load_file(tmp_path / "sushi" / "default_t2" / WEIGHTS)
    del weights["coda.layers.31.self_attn.q_proj.a_t"]
    out = tmp_path / "sushi" / "default_t2"
    save_file(weights, out / WEIGHTS)
    meta = json.loads((out / MANIFEST).read_text())
    (out / MANIFEST).write_text(json.dumps(meta | {"sha256": digest(out / WEIGHTS), "tensor_count": len(weights)}))
    with pytest.raises(ValueError, match="Missing sushi tensor"):
        validate_sushi_bundle(out)


@pytest.mark.parametrize("T,golden_hash", [
    (2, "9d3f5f4bebcf73b7429e193bd918d6ac2b240b38d4f402e7a1d9c17273e82dd6"),
    (3, "c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc"),
])
def test_published_step40_cooler_fixture(tmp_path, T, golden_hash):
    root = os.environ.get("QWEN4_TITUS_REFERENCE")
    if not root:
        pytest.skip("Set QWEN4_TITUS_REFERENCE to the pinned step-40 checkpoint and sidecar tree")
    root = Path(root)
    assert digest(root / "ckpt_best.safetensors") == "ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f"
    raw = {"loop." + k: v for k, v in load_file(root / "ckpt_best.safetensors").items()}
    p = Policy(T, False, schema_version=SCHEMA_V2, max_extra_passes=7, s_hat_mode="rms_match", loop_lora_rank=16,
               coda_lora_rank=16, gate_lora_rank=16, coda_lora_layers=8)
    export_sushi_bundle(raw, p, tmp_path, source_ckpt="ckpt_best.safetensors", source_schema="looped_qwen4_exp_v1")
    path = root / "sushi" / f"default_t{T}" / WEIGHTS
    assert digest(path) == golden_hash
    actual, reference = load_file(tmp_path / WEIGHTS), load_file(path)
    full = load_file(root / "mlx" / f"default_t{T}" / WEIGHTS)
    assert actual.keys() == reference.keys()
    maximum = 0.
    for k, v in actual.items():
        assert reference[k].dtype == v.dtype and reference[k].shape == v.shape
        maximum = max(maximum, (v.float()-reference[k].float()).abs().max().item())
        fully_qualified = k + "_tanh" if k.endswith((".gm", ".gamma", ".one_plus_dkappa")) else k
        torch.testing.assert_close(v, full[fully_qualified], rtol=0, atol=1e-7)
    assert maximum < 1e-7
    assert path.stat().st_size == (tmp_path / WEIGHTS).stat().st_size
    print(f"published sushi T={T} tensors={len(actual)} bytes={path.stat().st_size} max_abs={maximum:.9g}")
