"""CPU unit & integration tests for opt-in v4.2b RLVR upgrades:
1. Prefix-duplicate bash detection + edit-then-verify (+0.03) + solved-only op-efficiency (+0.05)
   with out_pen=0.0, strict [-0.14, +0.10] bounds, and Dr. GRPO all-solved clamping (--v42b-shaping).
2. High-contrast 0/k shaping group admission (--max-zero-solve-contrast-groups, default 0) with
   spread >= 0.08, group_weight = 0.25, receipt bundling, and exact 4:1 GSPO loss weighting.
3. Multi-mini-batch GSPO stepping (--mini-batches, default 1) with on-policy parity gate,
   interleaved splitting, Mini-Batch 2 GSPO clipping engagement, and full rollback safety.
4. End-to-end CLI wiring across run_rlvr_block.py, colab_stage2_rlvr_update.py (including seamless
   resume from a v4.2 --behavioral-shaping checkpoint), and run_rlvr_iterations.py.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from qwen4_looped_pi import training_rlvr as rlvr
from qwen4_looped_pi.data_pipeline import CANDIDATE_HASH, DEEPSWE_REVISION, _qualification
from scripts import colab_stage1_train as s1
from scripts import run_rlvr_block as rlvr_block
from scripts import run_rlvr_iterations as rlvr_iters
from tests.test_loop_math_and_bptt import perturb, tiny

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _bash_call(command: str) -> dict:
    return {"function": {"name": "bash", "arguments": json.dumps({"command": command})}}


def _edit_call(path: str = "src/app.py", name: str = "edit") -> dict:
    return {"function": {"name": name, "arguments": json.dumps({"path": path})}}


def _make_turn(prefix, sampled, sampling, *, text="Plan next step.", tool_calls=()):
    return {
        "prompt_token_ids": list(prefix),
        "sampled_token_ids": list(sampled),
        "chosen_logprobs": [0.0] * len(sampled),
        "greedy_ids": [0] * len(sampled),
        "usage": {"prompt_tokens": len(prefix), "completion_tokens": len(sampled)},
        "sampling": dict(sampling),
        "replay_ready": True,
        "text": text,
        "tool_calls": list(tool_calls),
    }


def _build_replayable_group(
    bindings,
    *,
    task_id: str,
    policy: str,
    rewards: list[int],
    depth: int = 2,
    sampler: dict | None = None,
    seed_offset: int = 0,
    behaviors: list[dict] | None = None,
    group_weight: float | None = None,
):
    sampler = sampler or {
        "temperature": 0.8,
        "top_k": -1,
        "top_p": 1.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }
    group = []
    for ei, reward in enumerate(rewards):
        base_tok = 5 + ((seed_offset * 7 + ei * 3) % 15)
        t0 = _make_turn([1, base_tok, base_tok + 2], [10 + ((k + ei + seed_offset) % 25) for k in range(64)], sampler)
        p1 = t0["prompt_token_ids"] + t0["sampled_token_ids"] + [2, 31 + ei]
        t1 = _make_turn(p1, [20 + ((k + ei + seed_offset) % 25) for k in range(64)], sampler)
        with torch.no_grad():
            outs = rlvr.replay_chain(bindings, [t0, t1], depth=depth)
        for turn, (lp, top) in zip((t0, t1), outs, strict=True):
            turn["chosen_logprobs"] = lp.tolist()
            turn["greedy_ids"] = top.tolist()
        ep = {
            "samples": [t0, t1],
            "task_id": task_id,
            "policy": policy,
            "base_commit": "abc123",
            "image": "img:toy",
            "effort": "off",
            "model": f"pi-{policy}-t{depth}",
            "sampling": sampler,
            "metadata": {"depth": depth},
            "classification": "solve" if reward else "test_fail",
            "reward": reward,
            "seed": seed_offset * 100 + ei,
            "budget": {"max_episode_tokens": 512, "max_primitive_ops": 56},
            "output_tokens": 128,
            "primitive_ops": 12 + ei * 10,
            "patch_bytes": 120 if reward else 0,
            "edits": 2 if reward else 0,
            "nf_txt_ratio": 0.8 if reward else 0.5,
            "dup_bash_ratio": 0.0,
            "prefix_dup_bash_ratio": 0.0,
            "verified_after_edit": bool(reward),
        }
        if behaviors is not None and ei < len(behaviors):
            ep.update(behaviors[ei])
        if group_weight is not None:
            ep["group_weight"] = group_weight
        group.append(ep)
    return group


# ---------------------------------------------------------------------------
# 1. Prefix-Duplicate Bash Detector + Edit-Then-Verify + v4.2b Shaping
# ---------------------------------------------------------------------------


def test_prefix_dup_bash_detector_catches_aiscript_and_respects_edit_verify_iteration():
    # Exact aiscript-style loop: exact strings all differ (varying trailing sed lines / paths),
    # so dup_bash_ratio == 0.0, yet normalized prefix collapses them cleanly.
    aiscript_cmds = [
        'cd /aiscript && grep -rn "if.*let\\|let.*= if" test/*.ts | head; echo ===; sed -n \'695,712p\' test/syntax.ts',
        'cd /aiscript && grep -rn "if.*let\\|let.*= if" test/*.ts src/interpreter/lib/std.ts | head; echo ===; sed -n \'1295,1310p\' test/syntax.ts',
        'cd /aiscript && grep -rn "if.*let\\|let.*= if" test/*.ts | head; echo ===; sed -n \'760,780p\' test/syntax.ts',
        'cd /aiscript && grep -rn "if.*let\\|let.*= if" test/*.ts | head; echo ===; grep -rn "each let item" test/syntax.ts | head -3',
        "cd /aiscript && sed -n '630,710p' test/index.ts",
        "cd /aiscript && sed -n '1,40p' src/parser/visit.ts",
    ]
    prefixes = [rlvr.normalize_bash_prefix(c) for c in aiscript_cmds]
    assert all(0 < len(p) <= 40 for p in prefixes)
    assert len(set(prefixes[:4])) == 1
    assert prefixes[4] == prefixes[5]

    ep_aiscript = {
        "reward": 0,
        "patch_bytes": 0,
        "samples": [
            {"text": "Checking syntax tests.", "tool_calls": [_bash_call(c)]} for c in aiscript_cmds
        ]
        + [{"text": "Done.", "tool_calls": []}],
    }
    m = rlvr.episode_behavior_metrics(ep_aiscript)
    assert m["edits"] == 0
    assert m["dup_bash_ratio"] == 0.0
    assert m["prefix_dup_bash_ratio"] == pytest.approx(4 / 6, abs=1e-9)
    assert m["verified_after_edit"] is False

    # Healthy distinct commands sharing `cd /repo &&` must NOT falsely collide.
    healthy_cmds = [
        "cd /oauth2-client && git log --oneline -10",
        "cd /oauth2-client && cat package.json",
        "cd /oauth2-client && npm test 2>&1",
        "cd /oauth2-client && npx tsc --noEmit 2>&1",
        "cd /oauth2-client && make lint 2>&1",
    ]
    assert len({rlvr.normalize_bash_prefix(c) for c in healthy_cmds}) == len(healthy_cmds)

    # Edit-aware verify tracking: edit -> pytest -> edit -> pytest is NOT a duplicate loop,
    # whereas pytest -> pytest -> pytest with no intervening edit IS caught!
    ep_edit_test_loop = {
        "reward": 1,
        "patch_bytes": 200,
        "samples": [
            {"text": "Edit 1", "tool_calls": [_edit_call("a.py")]},
            {"text": "Test 1", "tool_calls": [_bash_call("cd /repo && pytest -q tests/test_a.py")]},
            {"text": "Edit 2", "tool_calls": [_edit_call("a.py")]},
            {"text": "Test 2", "tool_calls": [_bash_call("cd /repo && pytest -q tests/test_b.py")]},
            {"text": "Done", "tool_calls": []},
        ],
    }
    m_iter = rlvr.episode_behavior_metrics(ep_edit_test_loop)
    assert m_iter["prefix_dup_bash_ratio"] == 0.0
    assert m_iter["verified_after_edit"] is True

    ep_unedited_retest = {
        "reward": 0,
        "patch_bytes": 0,
        "samples": [
            {"text": "Run 1", "tool_calls": [_bash_call("cd /repo && pytest -q tests/test_1.py")]},
            {"text": "Run 2", "tool_calls": [_bash_call("cd /repo && pytest -q tests/test_2.py")]},
            {"text": "Run 3", "tool_calls": [_bash_call("cd /repo && pytest -q tests/test_3.py")]},
            {"text": "Done", "tool_calls": []},
        ],
    }
    m_retest = rlvr.episode_behavior_metrics(ep_unedited_retest)
    assert m_retest["dup_bash_ratio"] == 0.0
    assert m_retest["prefix_dup_bash_ratio"] == pytest.approx(2 / 3, abs=1e-9)


def test_edit_then_verify_detector_and_false_positive_guards():
    verify_cmds = [
        "pytest -q",
        "cd /click && python -m pytest tests/test_basic.py -xvs 2>&1",
        "python3 -m unittest discover",
        "cd /numbat && cargo test",
        "RUST_BACKTRACE=1 cargo check --all",
        "cd /repo && go test ./...",
        "cd /app && npm test 2>&1 | tail -30",
        "npx vitest run",
        "npx jest --watchAll=false",
        "npx mocha test/",
        "npx tsc --noEmit",
        "make test",
    ]
    for cmd in verify_cmds:
        assert rlvr.is_verify_bash_command(cmd), f"Expected verify match for {cmd!r}"

    non_verify_cmds = [
        'cd /Caporal.js && node -e "COMP_LINE = \'_mocha order\'"',
        'grep -rn "pytest" tests/',
        'cd /numbat && git log --oneline | grep -i "cargo"',
        'git commit -m "fix pytest and cargo check"',
        'sed -n "1,40p" test/vitest.ts',
    ]
    for cmd in non_verify_cmds:
        assert not rlvr.is_verify_bash_command(cmd), f"Unexpected verify match for {cmd!r}"

    # Verify BEFORE edit only (never after) -> verified_after_edit MUST be False!
    ep_before_only = {
        "reward": 0,
        "patch_bytes": 500,
        "samples": [
            {"text": "Baseline tests", "tool_calls": [_bash_call("cd /numbat && cargo test")]},
            {"text": "Apply edits", "tool_calls": [_edit_call("src/ast.rs")]},
            {"text": "Inspect more", "tool_calls": [_bash_call("grep -n Display src/ast.rs")]},
            {"text": "Out of turns", "tool_calls": []},
        ],
    }
    assert rlvr.episode_behavior_metrics(ep_before_only)["verified_after_edit"] is False

    # Edit/write THEN verify (even with a later write summary) -> verified_after_edit MUST be True!
    ep_after_edit = {
        "reward": 1,
        "patch_bytes": 500,
        "samples": [
            {"text": "Write fix", "tool_calls": [_edit_call("src/ast.rs", name="write")]},
            {"text": "Check build", "tool_calls": [_bash_call("cd /numbat && cargo check 2>&1")]},
            {"text": "Summary", "tool_calls": [_edit_call("SUMMARY.md", name="write")]},
            {"text": "Done", "tool_calls": []},
        ],
    }
    assert rlvr.episode_behavior_metrics(ep_after_edit)["verified_after_edit"] is True


def test_v42b_shaping_bounds_dominance_and_dr_grpo_clamping():
    base_fail = {
        "reward": 0,
        "patch_bytes": 400,
        "edits": 3,
        "nf_txt_ratio": 0.70,
        "dup_bash_ratio": 0.0,
        "prefix_dup_bash_ratio": 0.0,
        "verified_after_edit": False,
        "primitive_ops": 10,
        "output_tokens": 500,
        "budget": {"max_episode_tokens": 16384, "max_primitive_ops": 56},
    }

    # 1. out_pen == 0.0: huge output_tokens has ZERO effect.
    r_small_tok = rlvr.shaped_reward(base_fail, v42b_shaping=True)
    r_huge_tok = rlvr.shaped_reward({**base_fail, "output_tokens": 999_999}, v42b_shaping=True)
    assert r_small_tok == r_huge_tok == pytest.approx(0.02, abs=1e-12)

    # 2. Edit-then-verify gives exact +0.03 bonus over edit-without-verify (numbat fix).
    ep_verified_fail = {**base_fail, "verified_after_edit": True}
    r_ver = rlvr.shaped_reward(ep_verified_fail, v42b_shaping=True)
    assert r_ver - r_small_tok == pytest.approx(0.03, abs=1e-12)
    assert r_ver == pytest.approx(0.05, abs=1e-12)

    # 3. Prefix-dup bash penalty fires even when exact dup_bash_ratio == 0.0 (aiscript fix).
    ep_aiscript = {
        **base_fail,
        "patch_bytes": 0,
        "edits": 0,
        "nf_txt_ratio": 0.45,
        "dup_bash_ratio": 0.0,
        "prefix_dup_bash_ratio": 0.40,
    }
    r_ai = rlvr.shaped_reward(ep_aiscript, v42b_shaping=True)
    assert r_ai == pytest.approx(-0.08, abs=1e-12)
    # Meanwhile legacy v4.2 behavioral_shaping misses it (r == 0.0) — backward compatibility preserved!
    assert rlvr.shaped_reward(ep_aiscript, behavioral_shaping=True) == 0.0

    # 4. Solved-only op-efficiency: zero effect on reward == 0, smooth +0.05*(1-ops/max_ops) on reward == 1.
    assert rlvr.shaped_reward({**ep_verified_fail, "primitive_ops": 1}, v42b_shaping=True) == rlvr.shaped_reward(
        {**ep_verified_fail, "primitive_ops": 56}, v42b_shaping=True
    )
    s_fast = rlvr.shaped_reward({**ep_verified_fail, "reward": 1, "primitive_ops": 0}, v42b_shaping=True)
    s_mid = rlvr.shaped_reward({**ep_verified_fail, "reward": 1, "primitive_ops": 28}, v42b_shaping=True)
    s_slow = rlvr.shaped_reward({**ep_verified_fail, "reward": 1, "primitive_ops": 56}, v42b_shaping=True)
    s_over = rlvr.shaped_reward({**ep_verified_fail, "reward": 1, "primitive_ops": 80}, v42b_shaping=True)
    assert s_fast == pytest.approx(1.10, abs=1e-12)
    assert s_mid == pytest.approx(1.075, abs=1e-12)
    assert s_slow == pytest.approx(1.05, abs=1e-12)
    assert s_over == pytest.approx(1.05, abs=1e-12)

    # 5. Strict [-0.14, +0.10] shaping bounds and binary reward dominance across extremes.
    worst_fail = {
        **base_fail,
        "reward": 0,
        "patch_bytes": 0,
        "edits": 0,
        "nf_txt_ratio": 0.0,
        "dup_bash_ratio": 1.0,
        "prefix_dup_bash_ratio": 1.0,
    }
    worst_solve = {**worst_fail, "reward": 1, "primitive_ops": 56}
    assert rlvr.shaped_reward(worst_fail, v42b_shaping=True) == pytest.approx(-0.14, abs=1e-12)
    assert rlvr.shaped_reward(worst_solve, v42b_shaping=True) == pytest.approx(0.86, abs=1e-12)
    assert rlvr.shaped_reward(worst_solve, v42b_shaping=True) > r_ver + 0.80

    # 6. All-solved Dr. GRPO fixed-denom clamping (denom=0.50, |A| <= 0.25).
    all_solved = [
        {**ep_verified_fail, "reward": 1, "primitive_ops": 4},
        {**ep_verified_fail, "reward": 1, "primitive_ops": 52},
    ]
    adv_solved = rlvr.relative_advantages(all_solved, v42b_shaping=True)
    r0 = rlvr.shaped_reward(all_solved[0], v42b_shaping=True)
    r1 = rlvr.shaped_reward(all_solved[1], v42b_shaping=True)
    expected_a0 = max(-0.25, min(0.25, (r0 - 0.5 * (r0 + r1)) / 0.50))
    assert adv_solved[0].item() == pytest.approx(expected_a0, abs=1e-12)
    assert adv_solved[0] > 0.0 and adv_solved[1] < 0.0
    assert adv_solved.abs().max().item() <= 0.25 + 1e-12


# ---------------------------------------------------------------------------
# 2. High-Contrast 0/k Shaping Group Admission in run_rlvr_block.py
# ---------------------------------------------------------------------------


def test_run_rlvr_block_high_contrast_zero_solve_admission_opt_in(tmp_path):
    tasks = [
        {"task_id": "t-low-contrast", "language": "python", "base_commit": "c0", "image_name": "img:0"},
        {"task_id": "t-mid-contrast", "language": "rust", "base_commit": "c1", "image_name": "img:1"},
        {"task_id": "t-high-contrast", "language": "go", "base_commit": "c2", "image_name": "img:2"},
        {"task_id": "t-mixed", "language": "ts", "base_commit": "c3", "image_name": "img:3"},
    ]
    receipts_dir = tmp_path / "receipts"
    for row in tasks:
        tid = row["task_id"]
        (receipts_dir / tid).mkdir(parents=True)
        (receipts_dir / tid / "qualified.json").write_text(
            json.dumps(_qualification(tid, row["image_name"], row["base_commit"], "pool-sha"))
        )

    def make_run_episode():
        def _run(row, dest, rep, rng_seed):
            tid = row["task_id"]
            if tid == "t-mixed":
                reward = rep % 2
                turns = [
                    {"event": "turn", "text": "Fix it.", "tool_calls": [_edit_call("a.ts")]},
                    {"event": "turn", "text": "Verify.", "tool_calls": [_bash_call("npm test")]},
                    {"event": "turn", "text": "Done.", "tool_calls": []},
                ]
                patch_sha = "p-mixed"
            elif tid == "t-low-contrast":
                # Spread = 0.02 - 0.00 = 0.02 < 0.08 -> MUST NOT be admitted!
                reward = 0
                if rep == 0:
                    turns = [
                        {"event": "turn", "text": "Try edit.", "tool_calls": [_edit_call("a.py")]},
                        {"event": "turn", "text": "Done.", "tool_calls": []},
                    ]
                    patch_sha = "p-low"
                else:
                    turns = [
                        {"event": "turn", "text": "Inspect.", "tool_calls": [_bash_call("ls src/")]},
                        {"event": "turn", "text": "Done.", "tool_calls": []},
                    ]
                    patch_sha = rlvr._EMPTY_SHA256
            elif tid == "t-mid-contrast":
                # Rep 0: edit+verify (+0.05) vs Rep 1: silent 0-edit (-0.06) -> spread = 0.11 >= 0.08
                reward = 0
                if rep == 0:
                    turns = [
                        {"event": "turn", "text": "Edit.", "tool_calls": [_edit_call("lib.rs")]},
                        {"event": "turn", "text": "Check.", "tool_calls": [_bash_call("cargo check")]},
                        {"event": "turn", "text": "Done.", "tool_calls": []},
                    ]
                    patch_sha = "p-mid"
                else:
                    turns = [
                        {"event": "turn", "text": "", "tool_calls": [_bash_call("ls src/")]},
                        {"event": "turn", "text": "", "tool_calls": []},
                    ]
                    patch_sha = rlvr._EMPTY_SHA256
            else:
                # t-high-contrast: Rep 0 edit+verify (+0.05) vs Rep 1 silent + prefix-dup (-0.14) -> spread = 0.19!
                reward = 0
                if rep == 0:
                    turns = [
                        {"event": "turn", "text": "Edit go.", "tool_calls": [_edit_call("api.go")]},
                        {"event": "turn", "text": "Run go test.", "tool_calls": [_bash_call("go test ./...")]},
                        {"event": "turn", "text": "Done.", "tool_calls": []},
                    ]
                    patch_sha = "p-high"
                else:
                    turns = [
                        {"event": "turn", "text": "", "tool_calls": [_bash_call("grep -rn 'foo' a.go; sed -n '1,10p' a.go")]},
                        {"event": "turn", "text": "", "tool_calls": [_bash_call("grep -rn 'foo' b.go; sed -n '20,30p' b.go")]},
                        {"event": "turn", "text": "", "tool_calls": [_bash_call("grep -rn 'foo' c.go; sed -n '40,50p' c.go")]},
                        {"event": "turn", "text": "", "tool_calls": [_bash_call("grep -rn 'foo' d.go; sed -n '60,70p' d.go")]},
                        {"event": "turn", "text": "", "tool_calls": []},
                    ]
                    patch_sha = rlvr._EMPTY_SHA256

            trace = dest / "trajectory.jsonl"
            trace.write_text("\n".join(map(json.dumps, turns)) + "\n")
            res = {
                "task_id": tid,
                "seed": rng_seed,
                "base_commit": row["base_commit"],
                "image": row["image_name"],
                "effort": "off",
                "policy": "pol-v42b",
                "model": "pi-v42b-t3",
                "turns": len(turns),
                "output_tokens": 200,
                "primitive_ops": len(turns),
                "trajectory": trace.name,
                "classification": "solve" if reward else "test_fail",
                "reward": reward,
                "budget": {"max_episode_tokens": 16384, "max_primitive_ops": 56},
                "metadata": {"depth": 3, "renderer_hash": "rh"},
                "patch_sha256": patch_sha,
            }
            (dest / "result.json").write_text(json.dumps(res))
            return res

        return _run

    # A. Default (max_zero_solve_contrast_groups=0): ZERO 0/k groups admitted (100% live task-1677 safe!).
    m_default = rlvr_block.collect_rlvr_block(
        tasks=tasks,
        scheduler=rlvr_block.DifficultyScheduler(),
        out_dir=tmp_path / "block_default",
        policy="pol-v42b",
        renderer_hash="rh",
        arm="LP",
        depth=3,
        receipts_dir=receipts_dir,
        run_episode=make_run_episode(),
        k=2,
        target_mixed_groups=1,
        max_groups=4,
        workers=2,
    )
    assert m_default["stats"]["mixed_groups"] == 1
    assert m_default["stats"]["zero_solve_contrast_groups"] == 0
    assert len(m_default["groups"]) == 1
    assert m_default["group_weights"] == [1.0]

    # B. Opt-in max_zero_solve_contrast_groups=1: admits ONLY the highest-spread 0/k group (t-high-contrast) at 0.25!
    m_optin = rlvr_block.collect_rlvr_block(
        tasks=tasks,
        scheduler=rlvr_block.DifficultyScheduler(),
        out_dir=tmp_path / "block_optin",
        policy="pol-v42b",
        renderer_hash="rh",
        arm="LP",
        depth=3,
        receipts_dir=receipts_dir,
        run_episode=make_run_episode(),
        k=2,
        target_mixed_groups=1,
        max_zero_solve_contrast_groups=1,
        v42b_shaping=True,
        max_groups=4,
        workers=2,
    )
    assert m_optin["stats"]["mixed_groups"] == 1
    assert m_optin["stats"]["zero_solve_contrast_groups"] == 1
    assert len(m_optin["groups"]) == 2
    assert m_optin["group_weights"] == [1.0, 0.25]
    assert "t-mixed" in m_optin["groups"][0][0]
    assert "t-high-contrast" in m_optin["groups"][1][0]

    by_tid = {rec["task_id"]: rec for rec in m_optin["group_records"]}
    assert by_tid["t-low-contrast"]["shaping_spread"] < 0.08
    assert not by_tid["t-low-contrast"].get("admitted_contrast")
    assert by_tid["t-mid-contrast"]["shaping_spread"] == pytest.approx(0.11, abs=1e-5)
    assert not by_tid["t-mid-contrast"].get("admitted_contrast")
    assert by_tid["t-high-contrast"]["shaping_spread"] == pytest.approx(0.19, abs=1e-5)
    assert by_tid["t-high-contrast"]["admitted_contrast"] is True
    assert by_tid["t-high-contrast"]["group_weight"] == 0.25

    with tarfile.open(m_optin["archive"], "r:gz") as tar:
        names = tar.getnames()
    assert any(n.endswith("/receipts/t-mixed/qualified.json") for n in names)
    assert any(n.endswith("/receipts/t-high-contrast/qualified.json") for n in names)
    assert not any(n.endswith("/receipts/t-low-contrast/qualified.json") for n in names)


# ---------------------------------------------------------------------------
# 3. Per-Group group_weight 4:1 Dominance in train_rlvr_update
# ---------------------------------------------------------------------------


def test_train_rlvr_update_honors_per_group_weights_4_to_1():
    base_model = perturb(tiny()).train()
    base_bindings = rlvr.bind_replay(base_model)
    g_mixed = _build_replayable_group(
        base_bindings, task_id="mix-0", policy="pol-w", rewards=[1, 0], seed_offset=1
    )
    g_contrast = _build_replayable_group(
        base_bindings,
        task_id="zero-contrast",
        policy="pol-w",
        rewards=[0, 0],
        seed_offset=2,
        behaviors=[
            {"patch_bytes": 300, "edits": 2, "verified_after_edit": True, "nf_txt_ratio": 0.9, "prefix_dup_bash_ratio": 0.0},
            {"patch_bytes": 0, "edits": 0, "verified_after_edit": False, "nf_txt_ratio": 0.0, "prefix_dup_bash_ratio": 0.5},
        ],
    )

    def raw_pi_grads(groups_arg, explicit_weights=None):
        m = copy.deepcopy(base_model).train()
        b = rlvr.bind_replay(m)
        opt = torch.optim.SGD(b.pi, lr=0.0)  # lr=0 preserves exact post-backward grads before any update!
        # Disable clipping effect by scaling? Instead use huge clip or inspect before clip via lr=0:
        # Use patch on clip_grad_norm_ to capture exact pre-clip grads cleanly.
        captured = {}
        orig_clip = torch.nn.utils.clip_grad_norm_

        def spy_clip(parameters, max_norm, **kwargs):
            ps = list(parameters)
            captured["grads"] = [p.grad.detach().clone() for p in ps]
            return orig_clip(ps, max_norm, **kwargs)

        with patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=spy_clip):
            st = rlvr.train_rlvr_update(
                b,
                groups_arg,
                opt,
                policy="pol-w",
                arm="LP",
                step=0,
                objective="gspo",
                v42b_shaping=True,
                group_weights=explicit_weights,
            )
        return captured["grads"], st

    grads_mix, _ = raw_pi_grads([g_mixed], explicit_weights=[1.0])
    grads_zero, _ = raw_pi_grads([g_contrast], explicit_weights=[1.0])
    grads_4to1, st_4to1 = raw_pi_grads([g_mixed, g_contrast], explicit_weights=[1.0, 0.25])
    assert st_4to1["group_weights"] == [1.0, 0.25]
    assert st_4to1["shaping_only_zero_groups"] == 1

    # Exact 4:1 weighted average: 1.0/(1.0+0.25) = 0.80, 0.25/(1.0+0.25) = 0.20!
    for gm, gz, gc in zip(grads_mix, grads_zero, grads_4to1, strict=True):
        expected = 0.80 * gm + 0.20 * gz
        torch.testing.assert_close(gc, expected, rtol=1e-5, atol=1e-5)

    # Episode-level `group_weight` tagging must yield identical gradients without explicit `group_weights`.
    g_contrast_tagged = copy.deepcopy(g_contrast)
    for ep in g_contrast_tagged:
        ep["group_weight"] = 0.25
    grads_tagged, st_tagged = raw_pi_grads([g_mixed, g_contrast_tagged], explicit_weights=None)
    assert st_tagged["group_weights"] == [1.0, 0.25]
    for g1, g2 in zip(grads_4to1, grads_tagged, strict=True):
        torch.testing.assert_close(g2, g1, rtol=1e-6, atol=1e-6)

    # Invalid weights must raise ValueError.
    with pytest.raises(ValueError, match="group_weights length"):
        raw_pi_grads([g_mixed, g_contrast], explicit_weights=[1.0])
    with pytest.raises(ValueError, match="finite and positive"):
        raw_pi_grads([g_mixed, g_contrast], explicit_weights=[1.0, 0.0])


# ---------------------------------------------------------------------------
# 4. Multi-Mini-Batch GSPO (--mini-batches 2), Clipping Engagement, Rollback
# ---------------------------------------------------------------------------


def test_multi_mini_batch_gspo_steps_clipping_and_rollback():
    base_model = perturb(tiny()).train()
    base_bindings = rlvr.bind_replay(base_model)
    groups = [
        _build_replayable_group(base_bindings, task_id=f"mix-{i}", policy="pol-mb", rewards=[1, 0], seed_offset=10 + i)
        for i in range(3)
    ] + [
        _build_replayable_group(
            base_bindings,
            task_id="contrast-0",
            policy="pol-mb",
            rewards=[0, 0],
            seed_offset=20,
            behaviors=[
                {"patch_bytes": 250, "edits": 2, "verified_after_edit": True, "nf_txt_ratio": 0.9, "prefix_dup_bash_ratio": 0.0},
                {"patch_bytes": 0, "edits": 0, "verified_after_edit": False, "nf_txt_ratio": 0.0, "prefix_dup_bash_ratio": 0.6},
            ],
        )
    ]
    weights = [1.0, 1.0, 1.0, 0.25]

    # A. mini_batches=1 default -> 1 optimizer step, clip_fraction == 0.0.
    m1 = copy.deepcopy(base_model).train()
    b1 = rlvr.bind_replay(m1)
    opt1 = torch.optim.AdamW(b1.pi, lr=1e-3)
    st1 = rlvr.train_rlvr_update(
        b1, groups, opt1, policy="pol-mb", arm="LP", step=0, objective="gspo", v42b_shaping=True, group_weights=weights, mini_batches=1
    )
    assert st1["updated"] is True
    assert st1["optimizer_steps"] == 1
    assert st1["mini_batches"] == 1
    assert st1["clip_fraction"] == 0.0
    assert "per_mini_batch" not in st1
    delta1 = sum((p - q).abs().sum().item() for p, q in zip(b1.pi, base_bindings.pi, strict=True))

    # B. mini_batches=2 -> 2 optimizer steps, interleaved splits [0, 2] & [1, 3], ratio shifts on MB2!
    m2 = copy.deepcopy(base_model).train()
    b2 = rlvr.bind_replay(m2)
    opt2 = torch.optim.AdamW(b2.pi, lr=1e-3)
    st2 = rlvr.train_rlvr_update(
        b2, groups, opt2, policy="pol-mb", arm="LP", step=0, objective="gspo", v42b_shaping=True, group_weights=weights, mini_batches=2
    )
    assert st2["updated"] is True
    assert st2["optimizer_steps"] == 2
    assert st2["mini_batches_executed"] == 2
    assert len(st2["per_mini_batch"]) == 2
    assert st2["per_mini_batch"][0]["active_group_indices"] == [0, 2]
    assert st2["per_mini_batch"][1]["active_group_indices"] == [1, 3]
    assert st2["per_mini_batch"][0]["clip_fraction"] == 0.0
    assert abs(st2["per_mini_batch"][0]["mean_ratio"] - 1.0) < 1e-5
    assert abs(st2["per_mini_batch"][1]["mean_ratio"] - 1.0) > 1e-4
    delta2 = sum((p - q).abs().sum().item() for p, q in zip(b2.pi, base_bindings.pi, strict=True))
    assert delta2 > delta1 * 1.2

    # C. Mini-Batch 2 GSPO ratio clipping engages cleanly after MB1 steps (while MB0 stays 0.0 on-policy)!
    clip_groups_list = [
        _build_replayable_group(base_bindings, task_id="clip-mix-0", policy="pol-mb", rewards=[1, 0], seed_offset=10),
        _build_replayable_group(base_bindings, task_id="clip-mix-1", policy="pol-mb", rewards=[1, 0], seed_offset=10),
        _build_replayable_group(base_bindings, task_id="clip-mix-2", policy="pol-mb", rewards=[1, 0], seed_offset=10),
        _build_replayable_group(base_bindings, task_id="clip-mix-3", policy="pol-mb", rewards=[1, 0], seed_offset=12),
    ]
    m_clip = copy.deepcopy(base_model).train()
    b_clip = rlvr.bind_replay(m_clip)
    opt_clip = torch.optim.SGD(b_clip.pi, lr=1.0)
    st_clip = rlvr.train_rlvr_update(
        b_clip,
        clip_groups_list,
        opt_clip,
        policy="pol-mb",
        arm="LP",
        step=0,
        objective="gspo",
        v42b_shaping=True,
        clip_low=0.99,
        clip_high=1.01,
        mini_batches=2,
    )
    assert st_clip["per_mini_batch"][0]["clip_fraction"] == 0.0
    assert st_clip["per_mini_batch"][1]["clip_fraction"] > 0.0
    assert st_clip["clip_fraction"] > 0.0
    assert st_clip["updated"] is True

    # D. Graceful clamp when mini_batches=2 on a 1-active-group block -> 1 optimizer step.
    m_one = copy.deepcopy(base_model).train()
    b_one = rlvr.bind_replay(m_one)
    opt_one = torch.optim.AdamW(b_one.pi, lr=1e-3)
    st_one = rlvr.train_rlvr_update(
        b_one, groups[:1], opt_one, policy="pol-mb", arm="LP", step=0, objective="gspo", v42b_shaping=True, mini_batches=2
    )
    assert st_one["optimizer_steps"] == 1

    # E. Rollback safety when Mini-Batch 0 fails parity: zero weights/opt/grad mutation.
    m_bad0 = copy.deepcopy(base_model).train()
    b_bad0 = rlvr.bind_replay(m_bad0)
    opt_bad0 = torch.optim.AdamW(b_bad0.pi, lr=1e-3)
    bad_groups = copy.deepcopy(groups)
    for ep in bad_groups[0]:
        for t in ep["samples"]:
            t["chosen_logprobs"] = [x - 0.5 for x in t["chosen_logprobs"]]
    before0 = [p.detach().clone() for p in b_bad0.pi]
    with pytest.raises(rlvr.ParityError):
        rlvr.train_rlvr_update(
            b_bad0, bad_groups, opt_bad0, policy="pol-mb", arm="LP", step=0, objective="gspo", v42b_shaping=True, mini_batches=2
        )
    assert all(torch.equal(a, b) for a, b in zip(before0, b_bad0.pi, strict=True))
    assert not opt_bad0.state

    # F. Rollback safety when Mini-Batch 1 raises mid-step AFTER Mini-Batch 0 already stepped!
    m_bad1 = copy.deepcopy(base_model).train()
    b_bad1 = rlvr.bind_replay(m_bad1)
    opt_bad1 = torch.optim.AdamW(b_bad1.pi, lr=1e-3)
    before1 = [p.detach().clone() for p in b_bad1.pi]
    orig_replay = rlvr.replay_chain
    call_count = 0

    def fail_on_mb2(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count > 4:  # 2 groups x 2 eps = 4 chains in MB0; fail on MB1!
            raise RuntimeError("Simulated mid-MB2 failure")
        return orig_replay(*args, **kwargs)

    with patch.object(rlvr, "replay_chain", side_effect=fail_on_mb2):
        with pytest.raises(RuntimeError, match="Simulated mid-MB2 failure"):
            rlvr.train_rlvr_update(
                b_bad1, groups, opt_bad1, policy="pol-mb", arm="LP", step=0, objective="gspo", v42b_shaping=True, mini_batches=2
            )
    assert all(torch.equal(a, b) for a, b in zip(before1, b_bad1.pi, strict=True))
    assert not opt_bad1.state
    assert all(p.grad is None for p in b_bad1.pi)


# ---------------------------------------------------------------------------
# 5. End-to-End Driver: v4.2 -> v4.2b Seamless Resume + Mini-Batches + 0/k Group
# ---------------------------------------------------------------------------


def test_end_to_end_colab_driver_v42b_upgrade_and_v42_resume(tmp_path):
    renderer_hash = s1.renderer_id("toy")
    init_snap = tmp_path / "init_snap"
    wrapper = s1.load_model("toy", None, renderer_hash).eval()
    perturb(wrapper)
    wrapper.save_adapters(init_snap, unified=True)

    task_ids = ["toy-mix-a", "toy-contrast-b", "toy-contrast-c", "toy-mix-d"]
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"train_pool": task_ids, "training_pool_sha256": "pool-sha"}))
    receipts_dir = tmp_path / "receipts"
    for tid in task_ids:
        (receipts_dir / tid).mkdir(parents=True)
        (receipts_dir / tid / "qualified.json").write_text(
            json.dumps(_qualification(tid, "img:toy", "abc123", "pool-sha"))
        )

    sampler = {"temperature": 0.8, "top_p": 1.0, "top_k": -1, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def collect_for_snapshot(
        snap_dir: Path,
        block_dir: Path,
        sched: rlvr_block.DifficultyScheduler,
        *,
        block_task_ids: list[str],
        contrast_max: int,
    ):
        w = s1.load_model("toy", None, renderer_hash).eval()
        w.load_adapters(snap_dir)
        pol = rlvr.snapshot_id(snap_dir)
        b = rlvr.bind_replay(w)
        model_name = f"pi-{pol}-t2"

        def _run(row, dest, rep, rng_seed):
            tid = row["task_id"]
            is_mix = "mix" in tid
            p0 = [1, 5, 9]
            a0 = [10 + ((rep + k + (0 if is_mix else 5)) % 30) for k in range(64)]
            p1 = p0 + a0 + [2, 13, 14]
            a1 = [20 + ((rep + k + (0 if is_mix else 5)) % 30) for k in range(64)]
            if is_mix:
                reward = rep % 2
                tc0 = [_edit_call("a.py")] if reward else [_bash_call("ls")]
                tc1 = [_bash_call("pytest -q")] if reward else [_bash_call("ls")]
                txt = "Editing and testing." if reward else ""
                psha = "patch-mix" if reward else rlvr._EMPTY_SHA256
            else:
                reward = 0
                if rep == 0:
                    tc0, tc1, txt, psha = [_edit_call("b.py")], [_bash_call("pytest -q")], "Editing and testing.", "patch-c"
                else:
                    tc0 = [_bash_call("grep -rn 'foo' a.py; sed -n '1,10p' a.py")]
                    tc1 = [_bash_call("grep -rn 'foo' b.py; sed -n '20,30p' b.py")]
                    txt, psha = "", rlvr._EMPTY_SHA256
            t0 = _make_turn(p0, a0, sampler, text=txt, tool_calls=tc0)
            t1 = _make_turn(p1, a1, sampler, text=txt, tool_calls=tc1)
            with torch.no_grad():
                outs = rlvr.replay_chain(b, [t0, t1], depth=2)
            events = []
            for idx, (turn, (lp, top)) in enumerate(zip((t0, t1), outs, strict=True)):
                req = {"model": model_name, "messages": [{"role": "user", "content": "Fix."}], **sampler}
                turn.update(
                    event="turn",
                    index=idx,
                    policy=pol,
                    request=req,
                    chosen_logprobs=lp.tolist(),
                    greedy_ids=top.tolist(),
                )
                events.append({"event": "request", "index": idx, "policy": pol, "request": req})
                events.append(turn)
            trace = dest / "trajectory.jsonl"
            trace.write_text("\n".join(map(json.dumps, events)) + "\n")
            res = {
                "task_id": tid,
                "seed": rng_seed,
                "base_commit": "abc123",
                "image": "img:toy",
                "effort": "off",
                "policy": pol,
                "model": model_name,
                "turns": 2,
                "output_tokens": 128,
                "primitive_ops": 10 + rep * 8,
                "trajectory": trace.name,
                "classification": "solve" if reward else "test_fail",
                "reward": reward,
                "budget": {"max_episode_tokens": 256, "max_primitive_ops": 56},
                "metadata": {"depth": 2, "renderer_hash": renderer_hash},
                "sampling": sampler,
                "patch_sha256": psha,
            }
            res_path = dest / "result.json"
            res_path.write_text(json.dumps(res))
            (dest / "training_audit.json").write_text(
                json.dumps(
                    {
                        "task_id": tid,
                        "admitted": True,
                        "benchmark_revision": DEEPSWE_REVISION,
                        "candidate_sha256": CANDIDATE_HASH,
                        "result_sha256": hashlib.sha256(res_path.read_bytes()).hexdigest(),
                        "trajectory_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
                        "patch_sha256": psha,
                    }
                )
            )
            return res

        return rlvr_block.collect_rlvr_block(
            tasks=[
                {"task_id": tid, "language": "python", "base_commit": "abc123", "image_name": "img:toy"}
                for tid in block_task_ids
            ],
            scheduler=sched,
            out_dir=block_dir,
            policy=pol,
            renderer_hash=renderer_hash,
            arm="LP",
            depth=2,
            receipts_dir=receipts_dir,
            run_episode=_run,
            k=2,
            target_mixed_groups=1,
            max_zero_solve_contrast_groups=contrast_max,
            v42b_shaping=(True if contrast_max > 0 else None),
            max_groups=2,
            workers=2,
            sampling=sampler,
        )

    sched = rlvr_block.DifficultyScheduler()
    opt_state = tmp_path / "opt_lp.pt"

    # Step 1: Legacy v4.2 update (--behavioral-shaping, mini_batches=1, contrast=0)
    m1 = collect_for_snapshot(
        init_snap, tmp_path / "b1", sched, block_task_ids=["toy-contrast-b", "toy-mix-a"], contrast_max=0
    )
    snap1 = tmp_path / "lp-0001"
    p1 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/colab_stage2_rlvr_update.py"),
            "--mode", "toy",
            "--batch", m1["archive"],
            "--snapshot", str(init_snap),
            "--protocol", str(protocol),
            "--arm", "LP",
            "--objective", "gspo",
            "--behavioral-shaping",
            "--optimizer-state", str(opt_state),
            "--out-dir", str(snap1),
        ],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert p1.returncode == 0, (p1.stdout, p1.stderr)
    st1 = json.loads(p1.stdout.strip().splitlines()[-1])
    assert st1["step"] == 1 and st1["optimizer_steps"] == 1 and st1["behavioral_shaping"] is True and st1["v42b_shaping"] is False

    # Step 2: Seamlessly upgrade into v4.2b (--v42b-shaping --mini-batches 2 + 0/k contrast group) resuming opt_lp.pt!
    m2 = collect_for_snapshot(
        snap1, tmp_path / "b2", sched, block_task_ids=["toy-contrast-c", "toy-mix-d"], contrast_max=1
    )
    assert m2["group_weights"] == [1.0, 0.25]
    snap2 = tmp_path / "lp-0002"
    p2 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/colab_stage2_rlvr_update.py"),
            "--mode", "toy",
            "--batch", m2["archive"],
            "--snapshot", str(snap1),
            "--protocol", str(protocol),
            "--arm", "LP",
            "--objective", "gspo",
            "--v42b-shaping",
            "--mini-batches", "2",
            "--optimizer-state", str(opt_state),
            "--out-dir", str(snap2),
        ],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert p2.returncode == 0, (p2.stdout, p2.stderr)
    st2 = json.loads(p2.stdout.strip().splitlines()[-1])
    assert st2["updated"] is True
    assert st2["v42b_shaping"] is True
    assert st2["group_weights"] == [1.0, 0.25]
    assert st2["optimizer_steps"] == 2
    assert st2["step"] == 3  # 1 (from v4.2) + 2 (from v4.2b mini-batches=2)!
    state2 = torch.load(snap2 / "trainer.pt", weights_only=True)
    assert state2["step"] == 3


# ---------------------------------------------------------------------------
# 6. run_rlvr_iterations.py Opt-In CLI & Backward-Compatible Defaults
# ---------------------------------------------------------------------------


def test_run_rlvr_iterations_cli_defaults_and_opt_in_v42b_flags(tmp_path):
    base_argv = [
        "--start-iter", "3",
        "--end-iter", "8",
        "--init-remote-snapshot", "/content/runs/rlvr_v42/lp-0002",
        "--init-local-snapshot", "checkpoints/rlvr_v42/lp-0002",
        "--depth", "3",
        "--behavioral-shaping",
    ]
    # Defaults: 100% backward-compatible with live task-1677 (no new flags emitted!).
    args_def = rlvr_iters.parse_args(base_argv)
    assert args_def.v42b_shaping is False
    assert args_def.max_zero_solve_contrast_groups == 0
    assert args_def.mini_batches == 1
    assert args_def.ref_snapshot == ""

    cmd_def = rlvr_iters.build_collect_cmd(
        args_def,
        upstream="http://127.0.0.1:8000/v1",
        served_name="qwen4-t3",
        api_key="k",
        local_snap=Path("checkpoints/rlvr_v42/lp-0002"),
        it=3,
        block_dir=tmp_path / "b3",
        archive=tmp_path / "b3.tar.gz",
    )
    assert "--v42b-shaping" not in cmd_def
    assert "--max-zero-solve-contrast-groups" not in cmd_def

    upd_def = rlvr_iters.build_update_flags(
        depth=args_def.depth,
        behavioral_shaping=args_def.behavioral_shaping,
        v42b_shaping=args_def.v42b_shaping,
        mini_batches=args_def.mini_batches,
        ref_snapshot=args_def.ref_snapshot,
    )
    assert "--behavioral-shaping" in upd_def
    assert "--v42b-shaping" not in upd_def
    assert "--mini-batches" not in upd_def
    assert "--ref-snapshot" not in upd_def

    # Opt-in v4.2b flags: cleanly wired to BOTH run_rlvr_block.py and colab_stage2_rlvr_update.py!
    opt_argv = [
        *base_argv,
        "--v42b-shaping",
        "--max-zero-solve-contrast-groups", "1",
        "--mini-batches", "2",
        "--ref-snapshot", "/content/runs/rlvr_v42/lp-0004",
    ]
    args_v42b = rlvr_iters.parse_args(opt_argv)
    assert args_v42b.v42b_shaping is True
    assert args_v42b.max_zero_solve_contrast_groups == 1
    assert args_v42b.mini_batches == 2
    assert args_v42b.ref_snapshot == "/content/runs/rlvr_v42/lp-0004"

    cmd_v42b = rlvr_iters.build_collect_cmd(
        args_v42b,
        upstream="http://127.0.0.1:8000/v1",
        served_name="qwen4-t3",
        api_key="k",
        local_snap=Path("checkpoints/rlvr_v42/lp-0002"),
        it=3,
        block_dir=tmp_path / "b3",
        archive=tmp_path / "b3.tar.gz",
    )
    assert "--v42b-shaping" in cmd_v42b
    idx = cmd_v42b.index("--max-zero-solve-contrast-groups")
    assert cmd_v42b[idx + 1] == "1"

    upd_v42b = rlvr_iters.build_update_flags(
        depth=args_v42b.depth,
        behavioral_shaping=args_v42b.behavioral_shaping,
        v42b_shaping=args_v42b.v42b_shaping,
        mini_batches=args_v42b.mini_batches,
        ref_snapshot=args_v42b.ref_snapshot,
    )
    assert "--v42b-shaping" in upd_v42b
    assert "--efficiency-shaping" not in upd_v42b
    assert "--mini-batches 2" in upd_v42b
    assert "--ref-snapshot /content/runs/rlvr_v42/lp-0004" in upd_v42b
