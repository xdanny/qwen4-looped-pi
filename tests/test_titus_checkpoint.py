"""CPU unit tests for Jason Titus canonical & Alesha v3 checkpoint import (`titus_checkpoint.py`),
`scripts/import_titus_qwen4.py`, and `scripts/build_v42_concise_plan_corpus.py`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

from qwen4_looped_pi.config import LoopedQwen4Config, ProfileManifest, SCHEMA_VERSION_V2
from qwen4_looped_pi.loop_modules import HCCrossPassMixerV42, HCWorkspaceEntryV42
from qwen4_looped_pi.model import LoopedQwen4MoeWrapper
from qwen4_looped_pi.titus_checkpoint import (
    convert_alesha_to_canonical,
    convert_canonical_to_alesha,
    expected_v2_loop_shapes,
    import_titus_checkpoint,
    resolve_titus_config,
)
from tests.test_loop_math_and_bptt import tiny_config, token_ids

ROOT = Path(__file__).resolve().parents[1]
REAL_CACHE_DIR = Path("/tmp/astra-v42-verify-hz7w_405")


def _make_mini_titus_fixture(
    tmp_path: Path,
    *,
    alesha: bool = False,
    delta_rms_match_in_json: bool | None = True,
    loop_cd_ref: str = "first",
    nonzero_lora_b: bool = True,
    include_dflash: bool = False,
):
    tcfg = tiny_config()
    cfg = LoopedQwen4Config(
        schema_version=SCHEMA_VERSION_V2,
        bridge_recipe="titus",
        hidden_size=64,
        hc_count=4,
        num_hidden_layers=12,
        core_start=3,
        core_end=8,
        early_coda_end=10,
        mixer_layers=(3, 5, 6, 7),
        mixer_source="core_exit",
        s_hat_mode="rms_match",
        delta_rms_match=True if delta_rms_match_in_json is None else delta_rms_match_in_json,
        per_pass_conditioning=True,
        entry_rank=8,
        mixer_rank=8,
        max_passes=8,
        max_trained_passes=3,
        max_extra_passes=7,
        loop_lora_rank=4,
        loop_lora_alpha=8.0,
        coda_lora_rank=4,
        coda_lora_layers=2,
        gate_lora_rank=4,
        coda_gate_lora_rank=0,
        pi_qsa_layers=(),
        pi_lora_rank=0,
        pi_lora_alpha=0.0,
        pi_enabled=False,
        num_passes=3,
    )
    shapes = expected_v2_loop_shapes(cfg, prefixed=False, text_config=tcfg)
    torch.manual_seed(2026)
    canonical = {}
    for k, shape in shapes.items():
        if k.endswith(".lora_b") and not nonzero_lora_b:
            canonical[k] = torch.zeros(shape, dtype=torch.float32)
        else:
            canonical[k] = (torch.randn(shape, dtype=torch.float32) * 0.05).contiguous()

    dflash = {"dflash_bridges.layer_3.weight": torch.randn(64, 64, dtype=torch.float32)} if include_dflash else None
    if alesha:
        raw = convert_canonical_to_alesha(canonical, core_start=3, core_end=8, dflash_bridges=dflash)
        ckpt_path = tmp_path / "ckpt_alesha_v3.safetensors"
        save_file(raw, str(ckpt_path), metadata={"format": "alesha-v3"})
    else:
        raw = {**canonical, **(dflash or {})}
        ckpt_path = tmp_path / "ckpt_canonical.safetensors"
        save_file(raw, str(ckpt_path), metadata={"format": "looped-qwen4-exp-v1"})

    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    lc = {
        "core_start": 3,
        "core_end": 8,
        "num_hidden_layers": 12,
        "hc_count": 4,
        "hidden_size": 64,
        "entry_rank": 8,
        "mixer_rank": 8,
        "mixer_layers": [3, 5, 6, 7],
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "max_passes": 8,
        "max_trained_passes": 3,
        "lora_rank": 4,
        "lora_alpha": 8.0,
        "coda_lora_rank": 4,
        "coda_lora_layers": 2,
        "gate_lora_rank": 4,
        "coda_gate_lora_rank": 0,
        "per_pass_conditioning": True,
        "loop_cd_omega": 0.0,
        "loop_cd_ref": loop_cd_ref,
        "loop_cd_rms_mode": "per_stream",
        "loop_cd_rms_match": True,
    }
    if delta_rms_match_in_json is not None:
        lc["delta_rms_match"] = delta_rms_match_in_json
    meta = {
        "format": "alesha-v3" if alesha else "looped-qwen4-exp-v1",
        "version": 3 if alesha else 1,
        "step": 40,
        "sha256": sha,
        "loop_config": lc,
    }
    meta_path = ckpt_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt_path, meta_path, canonical, tcfg


@pytest.mark.parametrize("alesha", (False, True))
def test_miniature_titus_import_roundtrip_and_wrapper_load(tmp_path, alesha):
    ckpt, _meta, canonical, tcfg = _make_mini_titus_fixture(
        tmp_path, alesha=alesha, delta_rms_match_in_json=True, loop_cd_ref="prev", include_dflash=True
    )
    out_dir = tmp_path / ("v2_alesha" if alesha else "v2_canon")
    summary = import_titus_checkpoint(
        ckpt,
        out_dir,
        base_model="local/tiny-qwen4",
        base_revision="rev1",
        num_hidden_layers=12,
        text_config=tcfg,
    )
    assert summary["schema_version"] == SCHEMA_VERSION_V2
    assert summary["num_tensors"] == len(canonical)
    profile = ProfileManifest.from_json(out_dir / "profile.json")
    assert profile.schema_version == SCHEMA_VERSION_V2
    assert profile.loop_cd_ref == "previous"  # external 'prev' normalized to native 'previous'!
    assert profile.delta_rms_match is True
    assert profile.pi_enabled is False and profile.pi_sha256 == ""
    assert not (out_dir / "pi_adapter.safetensors").exists()
    assert profile.source_provenance["has_dflash_bridges"] is True

    imported = load_file(out_dir / "loop_adapter.safetensors")
    assert set(imported) == {f"loop.{k}" for k in canonical}
    for k, expected in canonical.items():
        tol = 1e-6 if k.endswith(".weight") else 0.0
        torch.testing.assert_close(imported[f"loop.{k}"], expected, rtol=0.0, atol=tol)

    # Load into miniature wrapper via from_profile (resolving geometry BEFORE construction!)
    torch.manual_seed(7)
    base = Qwen4MoeForCausalLM(tcfg).eval()
    wrapper = LoopedQwen4MoeWrapper.from_profile(base, out_dir)
    ids = token_ids(7)
    with torch.inference_mode():
        out_t3 = wrapper(ids, num_passes=3, pi_enabled=False, use_cache=False)
        out_d1 = wrapper(ids, num_passes=1, control_t1=True, pi_enabled=False, use_cache=False)
        out_stock = wrapper(ids, num_passes=1, control_t1=False, pi_enabled=False, use_cache=False)
    assert torch.isfinite(out_t3.logits).all()
    assert not torch.equal(out_t3.logits, out_stock.logits)
    assert not torch.equal(out_d1.logits, out_stock.logits)  # nonzero core/coda LoRA Bs active on d=1 control!


def test_absent_delta_rms_match_defaults_to_false_on_titus_import(tmp_path):
    ckpt, meta_path, _, tcfg = _make_mini_titus_fixture(
        tmp_path, alesha=False, delta_rms_match_in_json=None
    )
    out_dir = tmp_path / "imported_unmatched"
    import_titus_checkpoint(ckpt, out_dir, num_hidden_layers=12, text_config=tcfg)
    profile = ProfileManifest.from_json(out_dir / "profile.json")
    assert profile.delta_rms_match is False


def test_titus_importer_rejects_corrupt_sha_wrong_ranks_and_bad_geometry(tmp_path):
    ckpt, meta_path, _, tcfg = _make_mini_titus_fixture(tmp_path, alesha=False)

    # 1. Tampered SHA-256
    bad_meta = json.loads(meta_path.read_text())
    bad_meta["sha256"] = "0" * 64
    bad_meta_path = tmp_path / "bad_sha.json"
    bad_meta_path.write_text(json.dumps(bad_meta))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        import_titus_checkpoint(ckpt, tmp_path / "o1", meta_path=bad_meta_path, num_hidden_layers=12, text_config=tcfg)

    # 2. Conflicting entry_rank in JSON vs tensor
    bad_rank = json.loads(meta_path.read_text())
    bad_rank["loop_config"]["entry_rank"] = 16
    bad_rank_path = tmp_path / "bad_rank.json"
    bad_rank_path.write_text(json.dumps(bad_rank))
    with pytest.raises(ValueError, match="entry_rank"):
        import_titus_checkpoint(ckpt, tmp_path / "o2", meta_path=bad_rank_path, num_hidden_layers=12, text_config=tcfg)

    # 3. Unsupported s_hat_mode naming the offending field
    bad_mode = json.loads(meta_path.read_text())
    bad_mode["loop_config"]["s_hat_mode"] = "bogus_mode"
    bad_mode_path = tmp_path / "bad_mode.json"
    bad_mode_path.write_text(json.dumps(bad_mode))
    with pytest.raises(ValueError, match="s_hat_mode"):
        import_titus_checkpoint(ckpt, tmp_path / "o3", meta_path=bad_mode_path, num_hidden_layers=12, text_config=tcfg)

    # 4. Missing tensor
    raw = load_file(ckpt)
    raw.pop("workspace_entry.entry_b")
    missing_path = tmp_path / "missing.safetensors"
    save_file(raw, str(missing_path))
    with pytest.raises(ValueError, match="Missing expected v2 adapter tensors"):
        import_titus_checkpoint(
            missing_path, tmp_path / "o4", meta_path=meta_path, verify_sha256=False, num_hidden_layers=12, text_config=tcfg
        )

    # 5. Nonfinite tensor
    raw2 = load_file(ckpt)
    raw2["workspace_entry.g_state_base"][0, 0] = float("nan")
    nan_path = tmp_path / "nan.safetensors"
    save_file(raw2, str(nan_path))
    with pytest.raises(ValueError, match="Nonfinite"):
        import_titus_checkpoint(
            nan_path, tmp_path / "o5", meta_path=meta_path, verify_sha256=False, num_hidden_layers=12, text_config=tcfg
        )


def test_real_35b_titus_checkpoints_conversion_and_vllm_bridge_parity(tmp_path):
    """When the real 730-tensor published 35B checkpoints are cached locally, verify lossless
    import, canonical<->Alesha parity, and exact numerical match vs Titus's PreFolded vLLM bridges!
    """
    canon_file = REAL_CACHE_DIR / "ckpt_best.safetensors"
    alesha_file = REAL_CACHE_DIR / "ckpt_best_alesha_v3.safetensors"
    if not (canon_file.is_file() and alesha_file.is_file()):
        pytest.skip("Real 35B Titus checkpoint cache not present locally")

    # Test CLI entrypoint on the real 35B file without allocating any 35B backbone!
    out_canon = tmp_path / "real_canon_v2"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/import_titus_qwen4.py"),
            "--input",
            str(canon_file),
            "--out-dir",
            str(out_canon),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    summary = json.loads(proc.stdout)
    assert summary["num_tensors"] == 730
    assert summary["num_parameters"] == 26_133_120
    assert summary["zero_lora_b_sites"] == 202 and summary["nonzero_lora_b_sites"] == 0

    out_alesha = tmp_path / "real_alesha_v2"
    s_alesha = import_titus_checkpoint(alesha_file, out_alesha)
    assert s_alesha["num_tensors"] == 730 and s_alesha["num_parameters"] == 26_133_120

    # Verify canonical -> Alesha reproduces all 730 published Alesha tensors bit-for-bit!
    c_tensors = load_file(out_canon / "loop_adapter.safetensors")
    a_tensors = load_file(out_alesha / "loop_adapter.safetensors")
    orig_alesha = load_file(alesha_file)
    reexported = convert_canonical_to_alesha(c_tensors, core_start=12, core_end=28)
    assert set(reexported) == set(orig_alesha)
    for k in orig_alesha:
        assert torch.equal(reexported[k], orig_alesha[k]), f"Bit mismatch on {k}"
    # Reverse conversion differs only on the 6 norm weights by <= 1e-7 from +1/-1 float rounding.
    max_diff = max((c_tensors[k] - a_tensors[k]).abs().max().item() for k in c_tensors)
    assert max_diff < 1e-7

    # Compare our PyTorch HCWorkspaceEntryV42 & HCCrossPassMixerV42 directly against
    # Titus's sibling PreFoldedFourStreamEntry & PreFoldedGroupedCrossPassMixer across all 3 slot pairs!
    sys.path.insert(0, str(ROOT / "refs/loopedqwen-next"))
    from vllm_looped_qwen4_exp.layers import PreFoldedFourStreamEntry, PreFoldedGroupedCrossPassMixer

    raw_canon = {k[len("loop.") :]: v for k, v in c_tensors.items()}
    entry_pt = HCWorkspaceEntryV42(
        hidden_size=2048,
        hc_count=4,
        rank=128,
        max_extra_passes=7,
        max_trained_passes=3,
        s_hat_mode="rms_match",
        delta_rms_match=True,
    ).eval()
    entry_pt.load_state_dict({k[len("workspace_entry.") :]: v for k, v in raw_canon.items() if k.startswith("workspace_entry.")})

    torch.manual_seed(4103)
    gains = torch.tensor([0.125, 1.0, 4.0, 8.0]).view(1, 1, 4, 1)
    a = (torch.randn(1, 4, 4, 2048) * gains).flatten(-2)
    s = (torch.randn(1, 4, 4, 2048) * gains).flatten(-2)

    for (p, T), (pi, ri) in (((2, 2), (0, 0)), ((2, 3), (0, 1)), ((3, 3), (1, 0))):
        ref_entry = PreFoldedFourStreamEntry(4, 2048, 128, s_hat_mode="rms_match").eval()
        ref_entry.load_from_ckpt(raw_canon, p_idx=pi, rem_idx=ri, max_trained_slot=1, delta_rms_match=True)
        with torch.no_grad():
            y_ours = entry_pt(a, s, p, T)
            y_ref = ref_entry(a, s)
        err = (y_ours - y_ref).abs().max().item()
        assert err < 1e-5, f"Real 35B Entry mismatch at (p={p}, T={T}): {err:.3e}"

        for lid in (15, 19, 23, 27):
            mix_pt = HCCrossPassMixerV42(
                hidden_size=2048, hc_count=4, rank=128, max_extra_passes=7, max_trained_passes=3, delta_rms_match=True
            ).eval()
            pfx = f"cross_pass_mixers.{lid}."
            mix_pt.load_state_dict({k[len(pfx) :]: v for k, v in raw_canon.items() if k.startswith(pfx)})
            ref_mix = PreFoldedGroupedCrossPassMixer(4, 2048, 128).eval()
            ref_mix.load_from_ckpt(raw_canon, layer_idx=lid, p_idx=pi, rem_idx=ri, max_trained_slot=1, delta_rms_match=True)
            with torch.no_grad():
                m_ours = mix_pt(a, s, p, T)
                m_ref = ref_mix(a, s)
            merr = (m_ours - m_ref).abs().max().item()
            assert merr < 1e-5, f"Real 35B Mixer {lid} mismatch at (p={p}, T={T}): {merr:.3e}"


def test_concise_plan_corpus_builder_zero_leaks_and_silent_loop_filter(tmp_path):
    from scripts.build_v42_concise_plan_corpus import DEFAULT_ROOTS, build_corpus

    # 1. Verify silent-loop filtering on synthetic trajectories (dup_bash > 0.15 filtered out!).
    synth_root = tmp_path / "synth"
    proto = json.loads((ROOT / "configs/eval_protocol.json").read_text())
    tids = proto["train_pool"][:6]
    for i, tid in enumerate(tids):
        ep = synth_root / f"ep_{i}"
        ep.mkdir(parents=True)
        is_spinner = i == 0
        turns = []
        msgs = [{"role": "system", "content": "Reasoning effort is set to high."}, {"role": "user", "content": f"Implement feature {i} in parser.py."}]
        for t in range(4):
            cmd = '{"command": "pytest -q"}' if is_spinner else f'{{"command": "pytest -q test_{t}.py"}}'
            tc = [{"id": f"c{t}", "type": "function", "function": {"name": "bash", "arguments": cmd}}]
            turns.append({"event": "request", "index": t, "request": {"messages": list(msgs), "tools": []}})
            turns.append(
                {
                    "event": "turn",
                    "index": t,
                    "text": "",
                    "reasoning": "Wait, let's check parser.py carefully. The edge case is in parse_line; I will run pytest now." if i % 2 == 0 else "",
                    "tool_calls": tc if t < 3 else [],
                }
            )
            if t < 3:
                msgs.append({"role": "assistant", "content": "", "tool_calls": tc})
                msgs.append({"role": "tool", "tool_call_id": f"c{t}", "content": "1 failed in parser.py"})
        (ep / "trajectory.jsonl").write_text("\n".join(map(json.dumps, turns)) + "\n")
        (ep / "result.json").write_text(
            json.dumps({"task_id": tid, "reward": 1, "classification": "solve", "effort": "high", "trajectory": "trajectory.jsonl"})
        )

    out_synth = tmp_path / "out_synth"
    s_synth = build_corpus([synth_root], out_dir=out_synth, dev_tasks_count=1)
    assert s_synth["filtered_episodes"].get("filtered_dup_bash", 0) == 1
    assert s_synth["episodes_total"] == 5
    assert s_synth["after_nonfinal_plan_ratio"] >= 0.80
    assert all(v == 0 for v in s_synth["leak_overlaps"].values())

    # 2. If real on-disk results exist, run dry-run and assert all hard invariants.
    if all(r.is_dir() for r in DEFAULT_ROOTS):
        s_real = build_corpus(list(DEFAULT_ROOTS), dry_run=True)
        assert s_real["episodes_total"] >= 100
        assert s_real["dev_unique_tasks"] == 5
        assert len(s_real["dev_languages"]) == 5
        assert all(v == 0 for v in s_real["leak_overlaps"].values())
        assert s_real["after_nonfinal_plan_ratio"] >= 0.80
