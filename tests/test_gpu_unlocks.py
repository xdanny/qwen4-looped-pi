"""CPU unit tests verifying Unlock A (chunked QSA + fla GVA), Unlock B (prefix coalescing,
anchor-trimmed Prelude unloading, single-pass parity, GSPO [0.85, 1.15], floor-clamped
verifier-gated shaping, difficulty scheduler + block packaging), and Unlock C (50-prompt
5-language Stage 1 retention prompts).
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
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import masking_utils
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    torch_chunk_gated_delta_rule,
)

from qwen4_looped_pi import fp8_kernels
from qwen4_looped_pi.data_pipeline import CANDIDATE_HASH, DEEPSWE_REVISION, PROTOCOL, _qualification
from qwen4_looped_pi.fp8_kernels import (
    chunked_qsa_gather_attention,
    patch_chunked_qsa,
    windowed_gdn_forward,
)
from qwen4_looped_pi.model import LoopedQwen4MoeWrapper
from qwen4_looped_pi.training_rlvr import (
    ParityError,
    bind_anchor_replay,
    bind_replay,
    clipped_policy_loss,
    coalesce_prefix_chains,
    extract_chain_anchors,
    relative_advantages,
    replay_chain,
    replay_turn,
    shaped_reward,
    snapshot_id,
    train_rlvr_update,
    unload_prelude,
)
from scripts import build_retention_prompts as retention_builder
from scripts import colab_stage1_train as s1
from scripts import run_rlvr_block as rlvr_block
from tests.test_loop_math_and_bptt import loop_config, perturb, tiny, tiny_config, token_ids

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# ---------------------------------------------------------------------------
# Unlock A: Chunked Sparse QSA Attention & fla GVA Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "atol_fwd", "atol_bwd"),
    [
        (torch.float32, 1e-4, 1e-4),
        (torch.bfloat16, 5e-3, 5e-3),
    ],
)
def test_chunked_qsa_forward_backward_parity_and_no_dense_mask(dtype, atol_fwd, atol_bwd):
    from transformers.masking_utils import create_compression_mask

    # 1. Direct Qwen4MoeTextAttention forward + backward parity against BOTH stock sdpa and stock eager.
    for impl in ("eager", "sdpa"):
        cfg = tiny_config()
        cfg._attn_implementation = impl
        torch.manual_seed(101)
        stock_model = Qwen4MoeForCausalLM(cfg).to(dtype=dtype).train()
        patched_model = copy.deepcopy(stock_model)
        patch_chunked_qsa(patched_model, q_chunk_size=7, indexer_chunk_size=11)

        mask_2d = torch.ones(2, 41, dtype=torch.long)
        mask_2d[0, :5] = 0
        x_s = torch.randn(2, 41, cfg.hidden_size, dtype=dtype, requires_grad=True)
        x_p = x_s.detach().clone().requires_grad_(True)
        pos = torch.arange(41).expand(3, 2, -1)
        rope = stock_model.model.rotary_emb(x_s, pos)
        cmask = create_compression_mask(cfg, x_s, mask_2d, None, layer_idx=3)

        attn_s = stock_model.model.layers[3].self_attn
        attn_p = patched_model.model.layers[3].self_attn
        ys, _ = attn_s(x_s, rope, attention_mask=cmask)
        with (
            patch.object(
                masking_utils,
                "build_attention_mask_from_topk",
                side_effect=AssertionError("dense top-k mask should not be built"),
            ),
            patch.object(
                F,
                "scaled_dot_product_attention",
                side_effect=AssertionError("dense SDPA should not be invoked"),
            ),
        ):
            yp, _ = attn_p(x_p, rope, attention_mask=cmask)
            (yp[mask_2d.bool()].float() ** 2).mean().backward()
        (ys[mask_2d.bool()].float() ** 2).mean().backward()

        assert torch.isfinite(yp).all()
        fwd_diff = (yp[mask_2d.bool()].float() - ys[mask_2d.bool()].float()).abs().max().item()
        assert fwd_diff < atol_fwd, f"attn ({impl}, {dtype}) fwd diff {fwd_diff} >= {atol_fwd}"
        dx_diff = (x_p.grad.float() - x_s.grad.float()).abs().max().item()
        assert dx_diff < atol_bwd, f"attn ({impl}, {dtype}) dx diff {dx_diff} >= {atol_bwd}"
        for (name, ps), (_, pp) in zip(attn_s.named_parameters(), attn_p.named_parameters(), strict=True):
            if ps.grad is None:
                assert pp.grad is None, name
                continue
            assert pp.grad is not None and torch.isfinite(pp.grad).all(), name
            gdiff = (pp.grad.float() - ps.grad.float()).abs().max().item()
            assert gdiff < atol_bwd, f"attn.{name} ({impl}, {dtype}) grad diff {gdiff} >= {atol_bwd}"

    # 2. Full 12-layer Qwen4MoeForCausalLM forward + backward parity (never calling dense SDPA/mask).
    cfg = tiny_config()
    cfg._attn_implementation = "sdpa" if dtype == torch.float32 else "eager"
    torch.manual_seed(101)
    stock_full = Qwen4MoeForCausalLM(cfg).to(dtype=dtype).train()
    patched_full = copy.deepcopy(stock_full)
    patch_chunked_qsa(patched_full, q_chunk_size=7, indexer_chunk_size=11)

    ids = token_ids(41, batch=2)
    mask = torch.ones_like(ids)
    mask[0, :5] = 0

    stock_out = stock_full(ids, attention_mask=mask, use_cache=False).logits
    with (
        patch.object(
            masking_utils,
            "build_attention_mask_from_topk",
            side_effect=AssertionError("dense top-k mask should not be built"),
        ),
        patch.object(
            F,
            "scaled_dot_product_attention",
            side_effect=AssertionError("dense SDPA should not be invoked"),
        ),
    ):
        patched_out = patched_full(ids, attention_mask=mask, use_cache=False).logits
        (patched_out[mask.bool()].float() ** 2).mean().backward()
    (stock_out[mask.bool()].float() ** 2).mean().backward()

    assert torch.isfinite(patched_out).all()
    full_diff = (patched_out[mask.bool()].float() - stock_out[mask.bool()].float()).abs().max().item()
    assert full_diff < atol_fwd, f"full ({dtype}) fwd diff {full_diff} >= {atol_fwd}"
    for (name, ps), (_, pp) in zip(stock_full.named_parameters(), patched_full.named_parameters(), strict=True):
        if ps.grad is None:
            assert pp.grad is None, name
            continue
        assert pp.grad is not None and torch.isfinite(pp.grad).all(), name
        gdiff = (pp.grad.float() - ps.grad.float()).abs().max().item()
        assert gdiff < atol_bwd, f"{name} ({dtype}) grad diff {gdiff} >= {atol_bwd}"


def test_chunked_qsa_with_looped_wrapper_bptt_and_kv_cache():
    stock_wrapper = perturb(tiny()).train()
    patched_wrapper = copy.deepcopy(stock_wrapper)
    patch_chunked_qsa(patched_wrapper, q_chunk_size=5, indexer_chunk_size=9)

    ids = token_ids(29, batch=1)
    for depth in (2, 3):
        stock_wrapper.zero_grad(set_to_none=True)
        patched_wrapper.zero_grad(set_to_none=True)
        out_s = stock_wrapper(ids, num_passes=depth, pi_enabled=True, labels=ids, use_cache=False)
        out_p = patched_wrapper(ids, num_passes=depth, pi_enabled=True, labels=ids, use_cache=False)
        assert (out_p.logits - out_s.logits).abs().max().item() < 1e-4
        out_s.loss.backward()
        out_p.loss.backward()
        for (name, ps), (_, pp) in zip(
            stock_wrapper.named_parameters(), patched_wrapper.named_parameters(), strict=True
        ):
            if ps.grad is not None:
                assert pp.grad is not None, name
                assert (pp.grad - ps.grad).abs().max().item() < 1e-4, name

    # Verify cached prefill + incremental decode parity between patched and stock wrapper.
    stock_wrapper.eval()
    patched_wrapper.eval()
    with torch.inference_mode():
        s_step1 = stock_wrapper(ids[:, :17], num_passes=2, pi_enabled=True, use_cache=True)
        s_step2 = stock_wrapper(ids[:, 17:], num_passes=2, pi_enabled=True, cache=s_step1.cache, use_cache=True)
        p_step1 = patched_wrapper(ids[:, :17], num_passes=2, pi_enabled=True, use_cache=True)
        p_step2 = patched_wrapper(ids[:, 17:], num_passes=2, pi_enabled=True, cache=p_step1.cache, use_cache=True)
        assert (p_step1.logits - s_step1.logits).abs().max().item() < 1e-5
        assert (p_step2.logits - s_step2.logits).abs().max().item() < 1e-5


def test_chunked_qsa_gather_enforces_causal_and_validity_masking():
    torch.manual_seed(7)
    q = torch.randn(1, 4, 6, 8, requires_grad=True)
    k = torch.randn(1, 2, 6, 8, requires_grad=True)
    v = torch.randn(1, 2, 6, 8, requires_grad=True)
    # Include invalid (-1, out-of-range 99) and future indices (5 for query 0).
    topk = torch.tensor(
        [
            [
                [-1, 0, 5, 99],
                [0, 1, 4, -1],
                [-1, -1, -1, -1],  # All-invalid row -> must produce finite 0 and finite grads!
                [0, 1, 2, 3],
                [1, 2, 3, 4],
                [2, 3, 4, 5],
            ]
        ],
        dtype=torch.int32,
    )
    out = chunked_qsa_gather_attention(q, k, v, topk, scaling=8**-0.5, q_chunk_size=2, enforce_causal=True)
    assert out.shape == (1, 6, 4, 8)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0, 2], torch.zeros(4, 8))
    # Query 0 can only see key 0 (future key 5 is masked out), so output equals value at key 0.
    expected_q0 = v[0, :, 0, :].repeat_interleave(2, dim=0)
    torch.testing.assert_close(out[0, 0], expected_q0, rtol=1e-5, atol=1e-6)
    out.square().mean().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()


def test_windowed_gdn_fla_gva_safety_and_default_window_size():
    gdn = tiny().text_model.layers[4].linear_attn
    assert gdn.num_k_heads == 2 and gdn.num_v_heads == 4  # True GVA (H_k != H_v)
    torch.manual_seed(19)
    x = torch.randn(1, 40, 64, requires_grad=True)
    s0 = torch.randn(1, 4, 8, 8, requires_grad=True)
    tail = torch.randn(1, gdn.conv_dim, 3, requires_grad=True)

    calls = []

    def strict_no_gva_fla(q, k, v, **kwargs):
        calls.append((q.shape[2], v.shape[2]))
        if q.shape[2] != v.shape[2]:
            raise AssertionError("Mock fla kernel requires num_k_heads == num_v_heads")
        return torch_chunk_gated_delta_rule(q, k, v, **kwargs)

    y_ref, s_ref, t_ref = windowed_gdn_forward(
        gdn, x, window_size=16, initial_state=s0, conv_state=tail, return_state=True
    )
    gx_ref, gs_ref, gt_ref = torch.autograd.grad(y_ref.sum() + s_ref.sum() + t_ref.sum(), (x, s0, tail))

    y_gva, s_gva, t_gva = windowed_gdn_forward(
        gdn,
        x,
        window_size=16,
        initial_state=s0,
        conv_state=tail,
        return_state=True,
        chunk_fn=strict_no_gva_fla,
    )
    gx_gva, gs_gva, gt_gva = torch.autograd.grad(y_gva.sum() + s_gva.sum() + t_gva.sum(), (x, s0, tail))

    # Confirm the mock first rejected (2, 4) and then succeeded with expanded (4, 4).
    assert (2, 4) in calls and (4, 4) in calls
    torch.testing.assert_close(y_gva, y_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(s_gva, s_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(t_gva, t_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gx_gva, gx_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gs_gva, gs_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gt_gva, gt_ref, rtol=1e-5, atol=1e-6)

    # Verify default gdn_window_size behavior on LoopedQwen4MoeWrapper.
    base = Qwen4MoeForCausalLM(tiny_config())
    with patch("qwen4_looped_pi.model.fla_chunk_gdn_available", return_value=False):
        w_no_fla = LoopedQwen4MoeWrapper(base, loop_config())
        assert w_no_fla.gdn_window_size == 256
    with patch("qwen4_looped_pi.model.fla_chunk_gdn_available", return_value=True):
        w_fla = LoopedQwen4MoeWrapper(base, loop_config())
        assert w_fla.gdn_window_size == 4096
        w_custom = LoopedQwen4MoeWrapper(base, loop_config(), gdn_window_size=1024)
        assert w_custom.gdn_window_size == 1024


# ---------------------------------------------------------------------------
# Unlock B: Prefix-Chain Coalescing, Prelude Unloading, Single-Pass Parity,
# GSPO [0.85, 1.15], Floor-Clamped Shaping, Difficulty Scheduler + Packaging
# ---------------------------------------------------------------------------


def _make_turn(prefix, sampled, sampling):
    return {
        "prompt_token_ids": list(prefix),
        "sampled_token_ids": list(sampled),
        "chosen_logprobs": [0.0] * len(sampled),
        "greedy_ids": [0] * len(sampled),
        "usage": {"prompt_tokens": len(prefix), "completion_tokens": len(sampled)},
        "sampling": dict(sampling),
        "replay_ready": True,
    }


def test_prefix_chain_coalescing_exact_parity_single_and_forked_chains():
    model = perturb(s1.load_model("toy", None, "coalesce-test")).train()
    bindings = bind_replay(model)

    samplers = [
        {"temperature": 0.8, "top_k": -1, "top_p": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        {"temperature": 0.9, "top_k": 20, "top_p": 0.95, "presence_penalty": 0.6, "repetition_penalty": 1.0},
        {"temperature": 0.7, "top_k": 15, "top_p": 0.9, "presence_penalty": 0.2, "repetition_penalty": 1.0},
        {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    ]

    @torch.no_grad()
    def sample_valid_turn(prefix, length, sampling):
        """Draw tokens from the exact sampled_distribution support so all logprobs are finite."""
        from qwen4_looped_pi.training_rlvr import sampled_distribution

        seq = list(prefix)
        sampled = []
        for step_idx in range(length):
            h = bindings.hidden(torch.tensor([seq], dtype=torch.long), 2)[0, -1:]
            logits = bindings.head(h)
            prev_t = torch.tensor(sampled, dtype=torch.long) if sampled else torch.empty(0, dtype=torch.long)
            dist = sampled_distribution(logits, prev_t, step_idx, sampling)
            finite_ids = torch.where(torch.isfinite(dist[0]))[0]
            top_finite = finite_ids[dist[0, finite_ids].argsort(descending=True)]
            tok = int(top_finite[step_idx % min(3, len(top_finite))].item())
            sampled.append(tok)
            seq.append(tok)
        return _make_turn(prefix, sampled, sampling)

    # Case 1: 4 contiguous turns -> 1 coalesced chain.
    t0 = sample_valid_turn([1, 5, 9, 12], 5, samplers[0])
    p1 = t0["prompt_token_ids"] + t0["sampled_token_ids"] + [2, 20, 21]
    t1 = sample_valid_turn(p1, 4, samplers[1])
    p2 = t1["prompt_token_ids"] + t1["sampled_token_ids"] + [2, 30]
    t2 = sample_valid_turn(p2, 6, samplers[2])
    p3 = t2["prompt_token_ids"] + t2["sampled_token_ids"] + [2, 40, 41, 42]
    t3 = sample_valid_turn(p3, 3, samplers[3])
    contiguous = [t0, t1, t2, t3]
    chains_c = coalesce_prefix_chains(contiguous)
    assert len(chains_c) == 1 and len(chains_c[0]) == 4

    # Case 2: 5 turns with a JSON re-serialization fork between turn 2 and turn 3 -> 2 chains.
    fork_prefix = list(p2)
    fork_prefix[1] = 88  # Perturb earlier prompt token to break prefix match!
    t_fork0 = sample_valid_turn(fork_prefix, 4, samplers[1])
    t_fork1 = sample_valid_turn(fork_prefix + t_fork0["sampled_token_ids"] + [2, 60], 3, samplers[0])
    forked = [t0, t1, t2, t_fork0, t_fork1]
    chains_f = coalesce_prefix_chains(forked)
    assert len(chains_f) == 2 and [len(c) for c in chains_f] == [3, 2]

    for turns, chains in ((contiguous, chains_c), (forked, chains_f)):
        # Turn-by-turn reference forward + backward.
        model.zero_grad(set_to_none=True)
        ref_lps, ref_tops = [], []
        for turn in turns:
            lp, top = replay_turn(bindings, turn, depth=2, head_chunk=3)
            ref_lps.append(lp)
            ref_tops.append(top)
        torch.cat(ref_lps).sum().backward()
        ref_grads = {
            k: p.grad.detach().clone()
            for k, p in model.named_parameters()
            if p.grad is not None
        }

        # Coalesced chain forward + backward with call count spy.
        model.zero_grad(set_to_none=True)
        calls = 0
        orig_hidden = bindings.hidden

        def spy_hidden(ids, depth):
            nonlocal calls
            calls += 1
            return orig_hidden(ids, depth)

        spy_bindings = copy.copy(bindings)
        spy_bindings.hidden = spy_hidden

        got_lps, got_tops = [], []
        for chain in chains:
            for lp, top in replay_chain(spy_bindings, chain, depth=2, head_chunk=3):
                got_lps.append(lp)
                got_tops.append(top)
        torch.cat(got_lps).sum().backward()

        assert calls == len(chains)
        for lp_got, lp_ref, top_got, top_ref in zip(got_lps, ref_lps, got_tops, ref_tops, strict=True):
            assert (lp_got.detach() - lp_ref.detach()).abs().max().item() < 1e-5
            assert torch.equal(top_got, top_ref)
        for k, ref_g in ref_grads.items():
            got_g = dict(model.named_parameters())[k].grad
            assert got_g is not None
            assert (got_g - ref_g).abs().max().item() < 1e-5, k


def test_gspo_clip_bounds_085_115_and_single_pass_parity_rollback():
    # Verify default GSPO [0.85, 1.15] never clips healthy +0.015 nat FP8 cross-engine offset.
    old = torch.full((64,), -2.0, dtype=torch.float64)
    new_healthy = (old + 0.015).detach().clone().requires_grad_(True)
    loss_h, st_h = clipped_policy_loss(new_healthy, old, 1.0, "gspo", return_stats=True)
    loss_h.backward()
    assert st_h["clip_fraction"] == 0.0
    assert new_healthy.grad.abs().max().item() > 0.0

    # Verify GSPO clips when sequence ratio exceeds 1.15 on positive advantage or drops below 0.85 on negative.
    new_high = (old + 0.20).detach().clone().requires_grad_(True)
    loss_hi, st_hi = clipped_policy_loss(new_high, old, 1.0, "gspo", return_stats=True)
    loss_hi.backward()
    assert st_hi["clip_fraction"] == 1.0
    assert new_high.grad.abs().max().item() == 0.0

    new_low = (old - 0.20).detach().clone().requires_grad_(True)
    loss_lo, st_lo = clipped_policy_loss(new_low, old, -1.0, "gspo", return_stats=True)
    loss_lo.backward()
    assert st_lo["clip_fraction"] == 1.0
    assert new_low.grad.abs().max().item() == 0.0

    # Single-pass parity & rollback check on a 2-episode, 2-turn-per-episode contiguous-chain batch.
    model = perturb(tiny()).train()
    bindings = bind_replay(model)
    sampler = {"temperature": 0.8, "top_k": -1, "top_p": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    group = []
    for i in range(2):
        t0 = _make_turn([1, 7, 11 + i], [15 + (k % 20) for k in range(64)], sampler)
        p1 = t0["prompt_token_ids"] + t0["sampled_token_ids"] + [2, 33]
        t1 = _make_turn(p1, [20 + (k % 20) for k in range(64)], sampler)
        with torch.no_grad():
            outs = replay_chain(bindings, [t0, t1], depth=2)
        for turn, (lp, top) in zip((t0, t1), outs, strict=True):
            # Inject realistic healthy +0.015 nat FP8 cross-engine offset (lp_HF - lp_vLLM = +0.015).
            turn["chosen_logprobs"] = (lp - 0.015).tolist()
            turn["greedy_ids"] = top.tolist()
        group.append(
            dict(
                samples=[t0, t1],
                task_id="toy-task",
                policy="pol0",
                base_commit="abc",
                image="img",
                effort="off",
                model="pi-pol0-t2",
                sampling=sampler,
                metadata={"depth": 2},
                classification="solve" if i else "test_fail",
                reward=i,
                seed=i,
                budget={"max_episode_tokens": 256},
                output_tokens=128,
                primitive_ops=4,
            )
        )

    # First corrupt chosen_logprobs so parity fails: must rollback cleanly with zero weights/opt/grad mutation!
    bad_group = copy.deepcopy(group)
    for ep in bad_group:
        for t in ep["samples"]:
            t["chosen_logprobs"] = [x - 0.5 for x in t["chosen_logprobs"]]
    opt = torch.optim.AdamW(bindings.pi, lr=2e-5)
    before = [p.detach().clone() for p in bindings.pi]
    with pytest.raises(ParityError):
        train_rlvr_update(bindings, [bad_group], opt, policy="pol0", arm="LP", step=0, objective="gspo")
    assert all(torch.equal(a, b) for a, b in zip(before, bindings.pi, strict=True))
    assert not opt.state
    assert all(p.grad is None for p in bindings.pi)

    # Now run healthy batch with a forward spy: must run EXACTLY 1 forward per episode (2 total, NOT 8!).
    calls = 0
    orig_hidden = bindings.hidden

    def count_hidden(ids, depth):
        nonlocal calls
        calls += 1
        return orig_hidden(ids, depth)

    spy = copy.copy(bindings)
    spy.hidden = count_hidden
    stats = train_rlvr_update(
        spy, [group], opt, policy="pol0", arm="LP", step=0, objective="gspo", efficiency_shaping=True
    )
    assert calls == 2  # 2 episodes × 1 coalesced chain × 1 single pass!
    assert stats["updated"] is True
    assert stats["chains_replayed"] == 2 and stats["turns_replayed"] == 4
    assert abs(stats["mean_logp_bias"] - 0.015) < 1e-4
    assert stats["clip_fraction"] == 0.0
    assert stats["grad_norm"] == stats["gradient_norm"] > 0.0
    assert stats["clip_bounds"] == [0.85, 1.15]


def test_verifier_gated_efficiency_shaping_and_floor_clamped_advantages():
    def ep(reward, ops, out_tok, peak_ctx, cap=12288):
        return {
            "reward": reward,
            "primitive_ops": ops,
            "output_tokens": out_tok,
            "budget": {"max_episode_tokens": cap},
            "samples": [{"usage": {"prompt_tokens": peak_ctx}}],
        }

    # Exact Neon formula checks + strict dominance guarantee (0.0 for fails, [0.84, 1.12] for solves).
    assert shaped_reward(ep(0, 1, 10, 1000), True) == 0.0
    assert shaped_reward(ep(1, 0, 0, 10000), True) == pytest.approx(1.12, abs=1e-12)
    assert shaped_reward(ep(1, 40, 12288, 65536), True) == pytest.approx(0.84, abs=1e-12)
    assert shaped_reward(ep(1, 64, 20000, 90000), True) == pytest.approx(0.84, abs=1e-12)
    mid_r = shaped_reward(ep(1, 20, 6144, 42768), True)
    # 1.0 + 0.12*(1 - 20/40) - 0.08*(0.5) - 0.08*(22768/45536) = 1.0 + 0.06 - 0.04 - 0.04 = 0.98
    assert mid_r == pytest.approx(0.98, abs=1e-12)

    # All-failed group -> exact zeros.
    assert torch.equal(
        relative_advantages([ep(0, 10, 1000, 10000), ep(0, 30, 5000, 40000)], True),
        torch.zeros(2, dtype=torch.float64),
    )

    # All-solved group with distinct efficiency -> fixed denom 0.50, |A| <= 0.25!
    all_solved = [
        ep(1, 8, 2000, 12000),   # R = 1.0 + 0.096 - 0.01302 - 0 = 1.08298
        ep(1, 40, 12288, 65536), # R = 0.84
    ]
    adv_solved = relative_advantages(all_solved, efficiency_shaping=True)
    assert adv_solved[0] > 0 and adv_solved[1] < 0
    assert adv_solved.abs().max().item() <= 0.25 + 1e-12
    r0, r1 = shaped_reward(all_solved[0], True), shaped_reward(all_solved[1], True)
    expected_a0 = max(-0.25, min(0.25, (r0 - 0.5 * (r0 + r1)) / 0.50))
    assert adv_solved[0].item() == pytest.approx(expected_a0, abs=1e-12)
    # Without efficiency shaping, all-solved returns zeros.
    assert torch.equal(relative_advantages(all_solved, efficiency_shaping=False), torch.zeros(2, dtype=torch.float64))

    # All-solved with identical efficiency -> zeros.
    assert torch.equal(
        relative_advantages([ep(1, 20, 4000, 15000), ep(1, 20, 4000, 15000)], True),
        torch.zeros(2, dtype=torch.float64),
    )

    # Mixed group: denom = max(std, 0.25). Construct mixed group where std > 0.25 and one with many solves (tiny std? No, binary gap gives std >= ~0.35; verify floor mathematically via 1 fail + 15 solves where std < 0.25!).
    many_solves = [ep(0, 40, 12288, 65536)] + [ep(1, 20, 6144, 15000) for _ in range(19)]
    rewards_ms = torch.tensor([shaped_reward(e, True) for e in many_solves], dtype=torch.float64)
    raw_std = float(rewards_ms.std(unbiased=False))
    assert raw_std < 0.25
    adv_ms = relative_advantages(many_solves, efficiency_shaping=True)
    expected_ms = (rewards_ms - rewards_ms.mean()) / 0.25
    torch.testing.assert_close(adv_ms, expected_ms, rtol=1e-12, atol=1e-12)


def test_anchor_trimmed_prelude_unloading_exact_parity():
    model_full = perturb(tiny()).train()
    model_trim = copy.deepcopy(model_full)

    sampler = {"temperature": 0.8, "top_k": -1, "top_p": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    group = []
    full_bindings = bind_replay(model_full)
    for i in range(2):
        t0 = _make_turn([1, 6, 8 + i], [10 + (k % 25) for k in range(64)], sampler)
        t1 = _make_turn(t0["prompt_token_ids"] + t0["sampled_token_ids"] + [2, 19], [30 + (k % 25) for k in range(64)], sampler)
        with torch.no_grad():
            outs = replay_chain(full_bindings, [t0, t1], depth=2)
        for turn, (lp, top) in zip((t0, t1), outs, strict=True):
            turn["chosen_logprobs"] = lp.tolist()
            turn["greedy_ids"] = top.tolist()
        group.append(
            dict(
                samples=[t0, t1],
                task_id="unload-test",
                policy="v1",
                base_commit="abc",
                image="img",
                effort="off",
                model="pi-v1-t2",
                sampling=sampler,
                metadata={"depth": 2},
                classification="solve" if i else "test_fail",
                reward=i,
                seed=i,
                budget={"max_episode_tokens": 256},
                output_tokens=128,
                primitive_ops=5,
            )
        )

    anchors = extract_chain_anchors(model_trim, [group])
    unload_prelude(model_trim)
    assert model_trim.text_model.embed_tokens is None
    assert all(model_trim.text_model.layers[i] is None for i in range(model_trim.loop_config.core_start))
    trim_bindings = bind_anchor_replay(model_trim, anchors)

    opt_full = torch.optim.AdamW(
        [{"params": full_bindings.pi, "lr": 2e-5}, {"params": full_bindings.loop, "lr": 3e-6}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    opt_trim = torch.optim.AdamW(
        [{"params": trim_bindings.pi, "lr": 2e-5}, {"params": trim_bindings.loop, "lr": 3e-6}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    st_full = train_rlvr_update(
        full_bindings, [group], opt_full, policy="v1", arm="LP", step=1, objective="gspo", efficiency_shaping=True
    )
    st_trim = train_rlvr_update(
        trim_bindings, [group], opt_trim, policy="v1", arm="LP", step=1, objective="gspo", efficiency_shaping=True
    )

    assert abs(st_trim["loss"] - st_full["loss"]) < 1e-6
    assert abs(st_trim["grad_norm"] - st_full["grad_norm"]) < 1e-5
    for (k, pf), (_, pt) in zip(
        model_full._adapter_tensors().items(), model_trim._adapter_tensors().items(), strict=True
    ):
        assert (pt - pf).abs().max().item() < 1e-6, k


def test_difficulty_scheduler_and_block_packaging_end_to_end(tmp_path):
    # 1. Online DifficultyScheduler unit behavior
    sched = rlvr_block.DifficultyScheduler(retire_streak=2, quarantine_streak=2, quarantine_blocks=10, borderline_cooldown=2)
    pool = [{"task_id": f"task-{i}", "language": "python"} for i in range(4)]

    # Block 0: task-0 all_solved, task-1 mixed (borderline), task-2 all_failed
    assert sched.next_task(pool)["task_id"] == "task-0"
    assert sched.record_group("task-0", [1, 1, 1, 1], block_index=0) == "all_solved"
    assert sched.record_group("task-1", [1, 0, 1, 0], block_index=0) == "mixed"
    assert sched.record_group("task-2", [0, 0, 0, 0], block_index=0) == "all_failed"
    sched.advance_block(3)

    # Block 1: task-0 2nd consecutive all_solved -> RETIRED; task-2 2nd consecutive all_failed -> QUARANTINED until block 11!
    assert sched.record_group("task-0", [1, 1, 1, 1], block_index=1) == "all_solved"
    assert sched.record_group("task-2", [0, 0, 0, 0], block_index=1) == "all_failed"
    assert sched.tasks["task-0"]["retired"] is True
    assert sched.tasks["task-2"]["quarantine_until_block"] == 11
    assert not sched.is_eligible("task-0", block_index=2)
    assert not sched.is_eligible("task-2", block_index=10)
    assert sched.is_eligible("task-2", block_index=11)
    sched.advance_block(2)

    # Block 2: task-1 is borderline and cooldown (2 - 0 >= 2) elapsed -> MUST be prioritized ahead of unseen task-3!
    assert sched.next_task(pool, block_index=2)["task_id"] == "task-1"
    state_file = tmp_path / "scheduler.json"
    sched.save(state_file)
    reloaded = rlvr_block.DifficultyScheduler.load(state_file, borderline_cooldown=2)
    assert reloaded.to_dict() == sched.to_dict()

    # 2. End-to-end collect_rlvr_block -> block.tar.gz -> colab_stage2_rlvr_update.py (with --unload-prelude, --kl-beta, --optimizer-state)!
    renderer_hash = s1.renderer_id("toy")
    snap_dir = tmp_path / "s1_snapshot"
    wrapper = s1.load_model("toy", None, renderer_hash).eval()
    perturb(wrapper)
    wrapper.save_adapters(snap_dir, unified=True)
    policy = snapshot_id(snap_dir)

    protocol = tmp_path / "protocol.json"
    task_id = "toy-train-task-0"
    protocol.write_text(json.dumps({"train_pool": [task_id], "training_pool_sha256": "pool-sha"}))
    receipts_dir = tmp_path / "receipts"
    (receipts_dir / task_id).mkdir(parents=True)
    (receipts_dir / task_id / "qualified.json").write_text(
        json.dumps(_qualification(task_id, "img:toy", "abc123", "pool-sha"))
    )

    sampler = {"temperature": 0.8, "top_p": 1.0, "top_k": -1, "presence_penalty": 0.0, "repetition_penalty": 1.0}
    model_name = f"pi-{policy}-t2"
    toy_bindings = bind_replay(wrapper)

    def fake_run_episode(row, dest, rep, rng_seed):
        p0 = [1, 5, 9]
        a0 = [10 + ((rep + k) % 30) for k in range(64)]
        p1 = p0 + a0 + [2, 13, 14]
        a1 = [20 + ((rep + k) % 30) for k in range(64)]
        t0 = _make_turn(p0, a0, sampler)
        t1 = _make_turn(p1, a1, sampler)
        with torch.no_grad():
            outs = replay_chain(toy_bindings, [t0, t1], depth=2)
        events = []
        for idx, (turn, (lp, top)) in enumerate(zip((t0, t1), outs, strict=True)):
            req = {"model": model_name, "messages": [{"role": "user", "content": "Fix it."}], **sampler}
            turn.update(
                event="turn",
                index=idx,
                policy=policy,
                request=req,
                chosen_logprobs=lp.tolist(),
                greedy_ids=top.tolist(),
            )
            events.append({"event": "request", "index": idx, "policy": policy, "request": req})
            events.append(turn)
        trace = dest / "trajectory.jsonl"
        trace.write_text("\n".join(map(json.dumps, events)) + "\n")
        reward = rep % 2
        res = {
            "task_id": row["task_id"],
            "seed": rng_seed,
            "base_commit": "abc123",
            "image": "img:toy",
            "effort": "off",
            "policy": policy,
            "model": model_name,
            "turns": 2,
            "output_tokens": 128,
            "primitive_ops": 6 + rep,
            "trajectory": trace.name,
            "classification": "solve" if reward else "test_fail",
            "reward": reward,
            "budget": {"max_episode_tokens": 256},
            "metadata": {"depth": 2, "renderer_hash": renderer_hash},
            "sampling": sampler,
            "patch_sha256": "patch-sha",
        }
        res_path = dest / "result.json"
        res_path.write_text(json.dumps(res))
        (dest / "training_audit.json").write_text(
            json.dumps(
                {
                    "task_id": row["task_id"],
                    "admitted": True,
                    "benchmark_revision": DEEPSWE_REVISION,
                    "candidate_sha256": CANDIDATE_HASH,
                    "result_sha256": hashlib.sha256(res_path.read_bytes()).hexdigest(),
                    "trajectory_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
                    "patch_sha256": "patch-sha",
                }
            )
        )
        return res

    block_sched = rlvr_block.DifficultyScheduler()
    block_dir = tmp_path / "block-0000"
    manifest = rlvr_block.collect_rlvr_block(
        tasks=[{"task_id": task_id, "language": "python", "base_commit": "abc123", "image_name": "img:toy"}],
        scheduler=block_sched,
        out_dir=block_dir,
        policy=policy,
        renderer_hash=renderer_hash,
        arm="LP",
        depth=2,
        receipts_dir=receipts_dir,
        run_episode=fake_run_episode,
        auditor=None,
        k=2,
        target_mixed_groups=1,
        max_groups=1,
        workers=2,
        sampling=sampler,
    )
    archive = Path(manifest["archive"])
    assert archive.is_file()
    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
    assert any(n.endswith("/batch.json") for n in names)
    assert any(n.endswith(f"/receipts/{task_id}/qualified.json") for n in names)

    out_snap = tmp_path / "updated-lp-0001"
    opt_state = tmp_path / "persistent_opt.pt"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/colab_stage2_rlvr_update.py"),
            "--mode",
            "toy",
            "--batch",
            str(archive),
            "--snapshot",
            str(snap_dir),
            "--protocol",
            str(protocol),
            "--arm",
            "LP",
            "--objective",
            "gspo",
            "--efficiency-shaping",
            "--gspo-clip-low",
            "0.85",
            "--gspo-clip-high",
            "1.15",
            "--pi-lr",
            "2e-5",
            "--loop-lr",
            "3e-6",
            "--kl-beta",
            "0.05",
            "--ref-snapshot",
            str(snap_dir),
            "--optimizer-state",
            str(opt_state),
            "--unload-prelude",
            "--out-dir",
            str(out_snap),
        ],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["updated"] is True
    assert summary["prelude_unloaded"] is True
    assert summary["provenance"] == ["qualified_and_audited"]
    assert summary["clip_bounds"] == [0.85, 1.15]
    assert summary["clip_fraction"] == 0.0
    assert abs(summary["mean_logp_bias"]) < 1e-4
    assert summary["mean_kl"] >= 0.0 and math.isfinite(summary["mean_kl"])
    assert summary["grad_norm"] > 0.0
    assert summary["pi_lr"] == pytest.approx(2e-5) and summary["loop_lr"] == pytest.approx(3e-6)
    assert opt_state.is_file()
    saved_opt = torch.load(opt_state, weights_only=True)
    assert saved_opt["step"] == 1 and saved_opt["cursor"] == 1 and saved_opt["optimizer"]["state"]


# ---------------------------------------------------------------------------
# Unlock C: 50-Prompt 5-Language Stage 1 Retention Prompts
# ---------------------------------------------------------------------------


def test_stage1_retention_prompts_jsonl_valid_balanced_disjoint_and_renderable():
    path = ROOT / "configs/stage1_retention_prompts.jsonl"
    assert path.is_file(), "Run scripts/build_retention_prompts.py to generate configs/stage1_retention_prompts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) == 50

    cats = Counter(r["category"] for r in rows)
    assert cats == {"multiturn_train_prefix": 30, "direct_coding": 15, "pi_tool_syntax": 5}

    langs = Counter(r["language"] for r in rows)
    assert langs == {"typescript": 10, "go": 10, "python": 10, "javascript": 10, "rust": 10}

    proto = json.loads(PROTOCOL.read_text())
    train_pool = set(proto["train_pool"])
    forbidden = (
        {r["task_id"] for r in proto["deepswe_113"]}
        | {r["task_id"] for r in proto["external_dev_24"]}
        | {r["task_id"] for r in proto["external_gate_16"]}
    )
    demo_dir = ROOT / "results/stage1_demo_collection"
    if demo_dir.is_dir():
        forbidden |= {p.name.split("__retry")[0] for p in demo_dir.iterdir() if p.is_dir()}

    for row in rows:
        assert row["task_id"] not in forbidden
        if row["category"] == "multiturn_train_prefix":
            assert row["task_id"] in train_pool
        # No raw Turn-1 issue-report prompt-only rows; every example ends on assistant turn.
        assert row["messages"][-1]["role"] == "assistant"

    report = retention_builder.verify_retention_examples(rows, protocol_path=PROTOCOL, hard_excluded=forbidden)
    assert report["total"] == 50
    assert report["min_scored_tokens"] >= 50
    assert report["total_scored_tokens"] >= 5000
