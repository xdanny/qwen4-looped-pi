"""CPU gradient-oracle tests for DetachedProgressiveHeadLoss (`head_optim.py`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from qwen4_looped_pi.config import LoopedQwen4Config
from qwen4_looped_pi.head_optim import (
    DetachedProgressiveHeadLoss,
    chunked_seq_nll_and_topk,
    make_causal_labels,
)
from qwen4_looped_pi.model import LoopedQwen4MoeWrapper
from tests.test_loop_math_and_bptt import tiny_config, token_ids


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _dense_oracle(
    h_final: torch.Tensor,
    labels: torch.Tensor,
    lm_head,
    *,
    final_norm=None,
    h_d1=None,
    h_prev=None,
    h_teacher=None,
    teacher_ids=None,
    teacher_probs=None,
    ce_weights=None,
    kl_mask=None,
    stop_mask=None,
    lam_ce=1.0,
    lam_margin=0.0,
    margin_carry=0.005,
    lam_prog=0.0,
    margin_prog=0.003,
    lam_kl=0.0,
    kl_topk=16,
    lam_stop=0.0,
    stop_token_ids=(),
    reduction="seq_mean",
    loss_scale=1.0,
):
    """Exact unchunked full-vocab PyTorch autograd oracle for verifying DetachedProgressiveHeadLoss."""
    targets = labels[:, 1:].long()
    h_s = h_final[:, :-1]
    B, S, _ = h_s.shape
    valid = targets >= 0
    cw = (ce_weights.float() if ce_weights is not None else valid.float()) * valid.float()
    seq_ce_denom = cw.sum(dim=-1)
    seq_has_ce = seq_ce_denom > 0.0
    total_ce = seq_ce_denom.sum().clamp_min(1.0)

    def _logits(h):
        x = final_norm(h) if final_norm is not None else h
        return lm_head(x).float()

    logits_s = _logits(h_s)
    logz_s = torch.logsumexp(logits_s, dim=-1, keepdim=True)
    logp_s = logits_s - logz_s
    p_s = torch.exp(logp_s)

    total_loss = logits_s.new_zeros(())
    if lam_ce > 0.0 and bool(seq_has_ce.any()):
        nll = -logp_s.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        seq_nll = (nll * cw).sum(dim=-1) / seq_ce_denom.clamp_min(1.0)
        tok_nll = (nll * cw).sum() / total_ce
        ce_loss = seq_nll.mean() if reduction == "seq_mean" else tok_nll
        total_loss = total_loss + lam_ce * ce_loss

        if lam_margin > 0.0 and h_d1 is not None:
            with torch.no_grad():
                ld1 = _logits(h_d1[:, :-1])
                nll_d1 = -(ld1 - torch.logsumexp(ld1, dim=-1, keepdim=True)).gather(
                    -1, targets.clamp_min(0).unsqueeze(-1)
                ).squeeze(-1)
                seq_d1 = (nll_d1 * cw).sum(dim=-1) / seq_ce_denom.clamp_min(1.0)
                tok_d1 = (nll_d1 * cw).sum() / total_ce
            if reduction == "seq_mean":
                gap = torch.where(seq_has_ce, seq_nll - seq_d1 + margin_carry, torch.zeros_like(seq_nll))
                total_loss = total_loss + lam_margin * F.relu(gap).mean()
            else:
                total_loss = total_loss + lam_margin * F.relu(tok_nll - tok_d1 + margin_carry)

        if lam_prog > 0.0 and h_prev is not None:
            with torch.no_grad():
                lp2 = _logits(h_prev[:, :-1])
                nll_p2 = -(lp2 - torch.logsumexp(lp2, dim=-1, keepdim=True)).gather(
                    -1, targets.clamp_min(0).unsqueeze(-1)
                ).squeeze(-1)
                seq_p2 = (nll_p2 * cw).sum(dim=-1) / seq_ce_denom.clamp_min(1.0)
                tok_p2 = (nll_p2 * cw).sum() / total_ce
            if reduction == "seq_mean":
                gap = torch.where(seq_has_ce, seq_nll - seq_p2 + margin_prog, torch.zeros_like(seq_nll))
                total_loss = total_loss + lam_prog * F.relu(gap).mean()
            else:
                total_loss = total_loss + lam_prog * F.relu(tok_nll - tok_p2 + margin_prog)

    eff_ht = h_teacher if h_teacher is not None else h_d1
    km = kl_mask.bool() if kl_mask is not None else valid
    if lam_kl > 0.0 and bool(km.any()):
        if teacher_ids is not None and teacher_probs is not None:
            if teacher_ids.ndim == 2:
                logits_act = logits_s[km]
                logz_act = logz_s[km]
                logp_act = logp_s[km]
                idx = teacher_ids.long()
                probs = teacher_probs.float()
                top_lp = logp_act.gather(-1, idx)
                tail_lp = torch.logsumexp(logits_act.scatter(-1, idx, float("-inf")), dim=-1, keepdim=True) - logz_act
                all_lp = torch.cat([top_lp, tail_lp], dim=-1)
                kl_rows = (torch.special.xlogy(probs, probs) - probs * all_lp.masked_fill(probs == 0, 0.0)).sum(-1)
                if reduction == "token_mean":
                    kl_loss = kl_rows.sum() / km.float().sum().clamp_min(1.0)
                else:
                    # Group back per batch row
                    b_idx = torch.where(km)[0]
                    sums = torch.zeros(B, dtype=torch.float32)
                    sums.index_add_(0, b_idx, kl_rows)
                    kl_loss = (sums / km.float().sum(-1).clamp_min(1.0)).mean()
            else:
                idx = teacher_ids.long()
                probs = teacher_probs.float()
                top_lp = logp_s.gather(-1, idx)
                tail_lp = torch.logsumexp(logits_s.scatter(-1, idx, float("-inf")), dim=-1, keepdim=True) - logz_s
                all_lp = torch.cat([top_lp, tail_lp], dim=-1)
                kl_tok = (torch.special.xlogy(probs, probs) - probs * all_lp.masked_fill(probs == 0, 0.0)).sum(-1)
                if reduction == "seq_mean":
                    kl_loss = ((kl_tok * km.float()).sum(-1) / km.float().sum(-1).clamp_min(1.0)).mean()
                else:
                    kl_loss = (kl_tok * km.float()).sum() / km.float().sum().clamp_min(1.0)
        else:
            with torch.no_grad():
                lt = _logits(eff_ht[:, :-1])
                lzt = torch.logsumexp(lt, dim=-1, keepdim=True)
                lpt = lt - lzt
                top_lpt, idx = torch.topk(lpt, k=min(kl_topk, lt.shape[-1] - 1), dim=-1)
                top_pt = torch.exp(top_lpt)
                tail_pt = torch.exp((torch.logsumexp(lt.scatter(-1, idx, float("-inf")), dim=-1, keepdim=True) - lzt).clamp_max(0.0))
            top_lps = logp_s.gather(-1, idx)
            tail_lps = torch.logsumexp(logits_s.scatter(-1, idx, float("-inf")), dim=-1, keepdim=True) - logz_s
            kl_tok = (
                (torch.special.xlogy(top_pt, top_pt) - top_pt * top_lps).sum(-1)
                + (torch.special.xlogy(tail_pt, tail_pt) - tail_pt * tail_lps).squeeze(-1)
            )
            if reduction == "seq_mean":
                kl_loss = ((kl_tok * km.float()).sum(-1) / km.float().sum(-1).clamp_min(1.0)).mean()
            else:
                kl_loss = (kl_tok * km.float()).sum() / km.float().sum().clamp_min(1.0)
        total_loss = total_loss + lam_kl * kl_loss

    sm = stop_mask.bool() if stop_mask is not None else valid
    if lam_stop > 0.0 and len(stop_token_ids) > 0 and eff_ht is not None and bool(sm.any()):
        stop_idx = torch.tensor(tuple(dict.fromkeys(stop_token_ids)), dtype=torch.long)
        with torch.no_grad():
            lt = _logits(eff_ht[:, :-1])
            pt = torch.softmax(lt, dim=-1)
            q_stop = pt.index_select(-1, stop_idx).sum(-1, keepdim=True).clamp(1e-7, 1.0 - 1e-7)
        p_stop = p_s.index_select(-1, stop_idx).sum(-1, keepdim=True).clamp(1e-7, 1.0 - 1e-7)
        bern = (
            q_stop * (torch.log(q_stop) - torch.log(p_stop))
            + (1.0 - q_stop) * (torch.log1p(-q_stop) - torch.log1p(-p_stop))
        ).squeeze(-1)
        if reduction == "seq_mean":
            st_loss = ((bern * sm.float()).sum(-1) / sm.float().sum(-1).clamp_min(1.0)).mean()
        else:
            st_loss = (bern * sm.float()).sum() / sm.float().sum().clamp_min(1.0)
        total_loss = total_loss + lam_stop * st_loss

    return total_loss * float(loss_scale)


@pytest.mark.parametrize("reduction", ("seq_mean", "token_mean"))
@pytest.mark.parametrize("use_analytical", (True, False))
@pytest.mark.parametrize(
    "lam_margin,lam_prog,lam_kl,lam_stop",
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.6, 0.0, 0.12, 0.0),
        (0.6, 0.6, 0.12, 0.15),
    ],
)
def test_detached_head_exact_gradient_parity_against_dense_oracle(
    reduction, use_analytical, lam_margin, lam_prog, lam_kl, lam_stop
):
    torch.manual_seed(42)
    B, S_full, D, V = 3, 13, 16, 97
    lm_head = nn.Linear(D, V, bias=False).eval()
    for p in lm_head.parameters():
        p.requires_grad_(False)

    h_raw = torch.randn(B, S_full, D)
    # Construct reference h_d1 and h_prev slightly closer to targets so hinges activate cleanly.
    h_d1 = (h_raw + 0.15 * torch.randn_like(h_raw)).detach()
    h_prev = (h_raw + 0.08 * torch.randn_like(h_raw)).detach()

    # Unequal sequence supervision counts, a pure-prompt ignored chunk [0:3], and one fully masked row (row 2)!
    labels = torch.full((B, S_full), -100, dtype=torch.long)
    labels[0, 4:10] = torch.randint(0, V, (6,))
    labels[1, 6:13] = torch.randint(0, V, (7,))
    # Row 2 stays completely -100!
    ce_weights = torch.ones(B, S_full - 1)
    ce_weights[0, 3:6] = 1.5
    ce_weights[1, 8:11] = 1.5
    stop_ids = (1, 2, 7)

    # 1. Dense autograd oracle
    h_oracle = h_raw.clone().requires_grad_(True)
    oracle_loss = _dense_oracle(
        h_oracle,
        labels,
        lm_head,
        h_d1=h_d1,
        h_prev=h_prev,
        ce_weights=ce_weights,
        lam_ce=1.0,
        lam_margin=lam_margin,
        margin_carry=0.5,  # generous margin so hinges trigger reliably
        lam_prog=lam_prog,
        margin_prog=0.5,
        lam_kl=lam_kl,
        kl_topk=16,
        lam_stop=lam_stop,
        stop_token_ids=stop_ids,
        reduction=reduction,
        loss_scale=0.25,
    )
    oracle_loss.backward()

    # 2. DetachedProgressiveHeadLoss with uneven chunk_size=3 (S=12 -> chunks 3,3,3,3; also test chunk=5 below!)
    h_det = h_raw.clone().requires_grad_(True)
    engine = DetachedProgressiveHeadLoss(
        chunk_size=5,
        kl_topk=16,
        lam_ce=1.0,
        lam_margin=lam_margin,
        margin_carry=0.5,
        lam_prog=lam_prog,
        margin_prog=0.5,
        lam_kl=lam_kl,
        lam_stop=lam_stop,
        stop_token_ids=stop_ids,
        reduction=reduction,
        use_analytical_linear_vjp=use_analytical,
    )
    grad_h, metrics = engine.compute_grad(
        h_det, labels, lm_head, h_d1=h_d1, h_prev=h_prev, ce_weights=ce_weights, loss_scale=0.25
    )
    # Assert no grad populated on frozen lm_head and zero grad on last position & unscored positions.
    assert lm_head.weight.grad is None
    assert torch.equal(grad_h[:, -1], torch.zeros(B, D))
    assert torch.equal(grad_h[2], torch.zeros(S_full, D))
    assert torch.equal(grad_h[:, :3], torch.zeros(B, 3, D))

    max_err = (grad_h - h_oracle.grad).abs().max().item()
    assert max_err < 1e-5, f"max_err={max_err:.3e} (reduction={reduction}, analytical={use_analytical})"
    assert abs(metrics["loss"] * 0.25 - float(oracle_loss.item())) < 1e-5


def test_detached_head_pure_kl_retention_with_compacted_33bin_teacher():
    torch.manual_seed(11)
    B, S_full, D, V = 2, 10, 12, 64
    lm_head = nn.Linear(D, V, bias=False).eval().requires_grad_(False)
    h_student = torch.randn(B, S_full, D)
    h_teacher = torch.randn(B, S_full, D)
    kl_mask = torch.zeros(B, S_full - 1, dtype=torch.bool)
    kl_mask[0, 2:7] = True
    kl_mask[1, 1:5] = True

    with torch.no_grad():
        lt = lm_head(h_teacher[:, :-1][kl_mask]).float()
        lzt = torch.logsumexp(lt, dim=-1, keepdim=True)
        top_vals, top_idx = torch.topk(lt, k=32, dim=-1)
        tail_lp = torch.logsumexp(lt.scatter(-1, top_idx, float("-inf")), dim=-1, keepdim=True) - lzt
        teacher_probs = torch.cat([torch.exp(top_vals - lzt), torch.exp(tail_lp)], dim=-1)
        teacher_ids = top_idx.int()

    labels = torch.full((B, S_full), -100, dtype=torch.long)
    h_ora = h_student.clone().requires_grad_(True)
    ora_loss = _dense_oracle(
        h_ora,
        labels,
        lm_head,
        teacher_ids=teacher_ids,
        teacher_probs=teacher_probs,
        kl_mask=kl_mask,
        lam_ce=0.0,
        lam_kl=1.0,
        reduction="token_mean",
    )
    ora_loss.backward()

    for analytical in (True, False):
        engine = DetachedProgressiveHeadLoss(
            chunk_size=3, lam_ce=0.0, lam_kl=1.0, reduction="token_mean", use_analytical_linear_vjp=analytical
        )
        grad_h, metrics = engine.compute_grad(
            h_student.clone().requires_grad_(True),
            labels,
            lm_head,
            teacher_ids=teacher_ids,
            teacher_probs=teacher_probs,
            kl_mask=kl_mask,
        )
        max_err = (grad_h - h_ora.grad).abs().max().item()
        assert max_err < 1e-5, f"pure KL max_err={max_err:.3e}"
        assert abs(metrics["kl"] - float(ora_loss.item())) < 1e-5


def test_detached_head_full_v42_trunk_bptt_gradient_oracle_and_single_backward():
    """Verify exact gradient agreement (< 1e-4) through the FULL v4.2-Pi T=3 trunk (Pass 2, Pass 3,
    workspace entry, core_exit mixers, final_pass_only Pi QSA LoRA) with checkpointing ON and OFF!
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    cfg = tiny_config()
    v42 = LoopedQwen4Config.v42(
        hidden_size=64,
        num_hidden_layers=12,
        core_start=3,
        core_end=8,
        mixer_layers=(3, 5, 6, 7),
        pi_qsa_layers=(3, 5, 6, 7, 9),
        entry_rank=8,
        mixer_rank=8,
        pi_lora_rank=4,
        pi_lora_alpha=8.0,
        pi_enabled=True,
        pi_pass_mode="final_pass_only",
        num_passes=3,
        anchor_dropout=0.0,
    )
    torch.manual_seed(91)
    model = LoopedQwen4MoeWrapper(Qwen4MoeForCausalLM(cfg), v42).train()
    with torch.no_grad():
        for p in (*model.bridge_parameters(), *model.pi_parameters()):
            p.add_(torch.randn_like(p) * 0.04)

    ids = token_ids(11, batch=2)
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[0, 2:9] = True
    mask[1, 4:10] = True
    labels = make_causal_labels(ids, mask)
    ce_w = torch.ones(2, 10)
    ce_w[0, 2:5] = 1.5
    ce_w[1, 7:10] = 1.5

    # 1. Dense autograd reference (checkpointing OFF)
    model.gradient_checkpointing = False
    model.zero_grad(set_to_none=True)
    out_ref = model(
        ids,
        num_passes=3,
        pi_enabled=True,
        use_cache=False,
        return_logits=False,
        return_coda_from_exits=(1, 2),
        coda_exit_pi_enabled=True,
    )
    assert not out_ref.extra_coda_hiddens[1].requires_grad
    assert not out_ref.extra_coda_hiddens[2].requires_grad
    loss_ref = _dense_oracle(
        out_ref.last_hidden_state,
        labels,
        model.lm_head,
        h_d1=out_ref.extra_coda_hiddens[1],
        h_prev=out_ref.extra_coda_hiddens[2],
        ce_weights=ce_w,
        lam_ce=1.0,
        lam_margin=0.6,
        margin_carry=0.5,
        lam_prog=0.6,
        margin_prog=0.5,
        lam_kl=0.12,
        kl_topk=16,
        lam_stop=0.15,
        stop_token_ids=(2,),
        reduction="token_mean",
    )
    loss_ref.backward()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert len(ref_grads) > 0
    assert all(not n.startswith("base_model.") for n in ref_grads)

    # 2. DetachedProgressiveHeadLoss (chunk=4) with checkpointing OFF and ON — assert single trunk backward!
    for ckpt in (False, True):
        model.gradient_checkpointing = ckpt
        model.zero_grad(set_to_none=True)
        backward_calls = 0

        def _hook(_grad):
            nonlocal backward_calls
            backward_calls += 1

        out_det = model(
            ids,
            num_passes=3,
            pi_enabled=True,
            use_cache=False,
            return_logits=False,
            return_coda_from_exits=(1, 2),
            coda_exit_pi_enabled=True,
        )
        out_det.last_hidden_state.register_hook(_hook)
        engine = DetachedProgressiveHeadLoss(
            chunk_size=4,
            kl_topk=16,
            lam_ce=1.0,
            lam_margin=0.6,
            margin_carry=0.5,
            lam_prog=0.6,
            margin_prog=0.5,
            lam_kl=0.12,
            lam_stop=0.15,
            stop_token_ids=(2,),
            reduction="token_mean",
        )
        metrics = engine.backward(
            out_det.last_hidden_state,
            labels,
            model.lm_head,
            h_d1=out_det.extra_coda_hiddens[1],
            h_prev=out_det.extra_coda_hiddens[2],
            ce_weights=ce_w,
        )
        assert backward_calls == 1, f"Expected exactly 1 trunk backward, got {backward_calls}"
        assert abs(metrics["loss"] - float(loss_ref.item())) < 1e-5
        max_param_err = 0.0
        for name, rgrad in ref_grads.items():
            param = dict(model.named_parameters())[name]
            assert param.grad is not None, name
            err = (param.grad - rgrad).abs().max().item()
            max_param_err = max(max_param_err, err)
            assert err < 1e-4, f"Param {name} (ckpt={ckpt}) gradient error {err:.3e} >= 1e-4"
        assert max_param_err < 1e-5


def test_detached_head_rejects_empty_supervision():
    lm_head = nn.Linear(8, 32, bias=False).eval().requires_grad_(False)
    h = torch.randn(1, 5, 8, requires_grad=True)
    labels = torch.full((1, 5), -100, dtype=torch.long)
    with pytest.raises(ValueError, match="Empty supervision"):
        DetachedProgressiveHeadLoss().compute_grad(h, labels, lm_head)


def test_chunked_seq_nll_and_topk_matches_dense():
    torch.manual_seed(5)
    h = torch.randn(2, 7, 8)
    lm_head = nn.Linear(8, 40, bias=False).eval()
    targets = torch.randint(0, 40, (2, 7))
    targets[0, :2] = -100
    res = chunked_seq_nll_and_topk(h, targets, lm_head, chunk_size=3, topk=8, stop_token_ids=(1, 2), return_token_nll=True)
    logits = lm_head(h).float()
    expected_nll = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), reduction="none", ignore_index=-100).view(2, 7)
    torch.testing.assert_close(res["token_nll"], expected_nll, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(res["seq_mean_nll"][0], expected_nll[0, 2:].mean(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(res["seq_mean_nll"][1], expected_nll[1].mean(), rtol=1e-5, atol=1e-6)
    assert res["tk_idx"].dtype == torch.int32 and res["tk_idx"].shape == (2, 7, 8)
    assert res["stop_probs"].shape == (2, 7)
