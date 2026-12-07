"""Detached chunked LM-head loss with Dual Progressive Margins, Top-K+tail KL,
Bernoulli stop-token KL, and pre-backward VRAM eviction.

Adapted from Jason Titus's `looped_head_optim.py` and `loop_math.py` (MIT License,
see `LICENSES/Jason-Titus-MIT.txt`) and extended for Qwen4-35B-A3B (`V = 248,320`)
with exact masked-`logsumexp` tail gradients, per-token CE weights (`w_plan`/`w_edit`),
and both `seq_mean` and `token_mean` reductions.
"""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def make_causal_labels(input_ids: torch.Tensor, score_mask: torch.Tensor) -> torch.Tensor:
    """Build unshifted `[B, S_full]` labels (`-100` where unscored) from `[B, S_full-1]` mask."""
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError(f"Expected input_ids of shape [B, S>=2], got {tuple(input_ids.shape)}")
    expected_mask = (input_ids.shape[0], input_ids.shape[1] - 1)
    if tuple(score_mask.shape) != expected_mask:
        raise ValueError(f"Expected score_mask shape {expected_mask}, got {tuple(score_mask.shape)}")
    labels = torch.full_like(input_ids, -100, dtype=torch.long)
    labels[:, 1:] = torch.where(score_mask.bool(), input_ids[:, 1:].long(), labels[:, 1:])
    return labels


def _apply_head(h: torch.Tensor, lm_head: Callable, final_norm: Callable | None) -> torch.Tensor:
    x = final_norm(h) if final_norm is not None else h
    if isinstance(lm_head, nn.Linear):
        return F.linear(x.to(lm_head.weight.dtype), lm_head.weight, lm_head.bias)
    return lm_head(x)


def _masked_tail_kl_and_grad(
    logits_s: torch.Tensor,
    logp_s: torch.Tensor,
    p_s: torch.Tensor,
    top_idx: torch.Tensor,
    top_p_t: torch.Tensor,
    tail_p_t: torch.Tensor,
    *,
    need_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact top-K + masked-logsumexp tail forward KL and optional dKL/d(logits_s).

    Preserves the signed tail term `p_tail_t * (log p_tail_t - log p_tail_s)` where
    `log p_tail_s = logsumexp_{m not in K}(logits_s) - logsumexp(logits_s)`.
    """
    top_idx_l = top_idx.long()
    logz_s = torch.logsumexp(logits_s, dim=-1, keepdim=True)
    top_logp_s = logp_s.gather(-1, top_idx_l)

    masked_logits = logits_s.scatter(-1, top_idx_l, float("-inf"))
    lse_tail = torch.logsumexp(masked_logits, dim=-1, keepdim=True)
    log_p_tail_s = lse_tail - logz_s

    top_term = (
        torch.special.xlogy(top_p_t, top_p_t)
        - top_p_t * top_logp_s.masked_fill(top_p_t == 0, 0.0)
    ).sum(dim=-1)
    tail_term = (
        torch.special.xlogy(tail_p_t, tail_p_t)
        - tail_p_t * log_p_tail_s.masked_fill(tail_p_t == 0, 0.0)
    ).squeeze(-1)
    kl_tok = top_term + tail_term

    if not need_grad:
        return kl_tok, None

    total_p_t = top_p_t.sum(dim=-1, keepdim=True) + tail_p_t
    # Conditional distribution over non-top-K vocabulary: zero on top_idx, sums to 1 outside.
    q_tail_cond = torch.where(
        torch.isfinite(lse_tail),
        torch.exp((masked_logits - lse_tail).clamp_max(0.0)),
        torch.zeros_like(masked_logits),
    )
    tail_part = torch.where(tail_p_t > 0, tail_p_t * q_tail_cond, torch.zeros_like(q_tail_cond))
    kl_grad = total_p_t * p_s - tail_part
    kl_grad.scatter_add_(-1, top_idx_l, -top_p_t)
    return kl_tok, kl_grad


def _bernoulli_stop_kl_and_grad(
    p_s: torch.Tensor,
    p_t_stop: torch.Tensor,
    stop_idx: torch.Tensor,
    *,
    eps: float = 1e-7,
    need_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact Bernoulli stop-token KL `KL(Bern(q_stop) || Bern(p_stop))` and optional dL/d(logits_s)."""
    q_stop = p_t_stop.clamp(eps, 1.0 - eps)
    p_stop_raw = p_s.index_select(-1, stop_idx).sum(dim=-1, keepdim=True)
    p_stop = p_stop_raw.clamp(eps, 1.0 - eps)
    bern_kl = (
        q_stop * (torch.log(q_stop) - torch.log(p_stop))
        + (1.0 - q_stop) * (torch.log1p(-q_stop) - torch.log1p(-p_stop))
    ).squeeze(-1)

    if not need_grad:
        return bern_kl, None

    in_range = ((p_stop_raw > eps) & (p_stop_raw < (1.0 - eps))).to(dtype=p_s.dtype)
    non_stop_mult = (1.0 - (1.0 - q_stop) / (1.0 - p_stop)) * in_range
    stop_mult = (1.0 - q_stop / p_stop) * in_range
    stop_grad = p_s * non_stop_mult
    stop_values = p_s.index_select(-1, stop_idx) * stop_mult
    stop_grad.index_copy_(-1, stop_idx, stop_values)
    return bern_kl, stop_grad


@torch.no_grad()
def chunked_seq_nll_and_topk(
    h_shifted: torch.Tensor,
    targets: torch.Tensor,
    lm_head: Callable,
    final_norm: Callable | None = None,
    *,
    ce_weights: torch.Tensor | None = None,
    chunk_size: int = 256,
    topk: int = 0,
    stop_token_ids: Sequence[int] = (),
    return_token_nll: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Compute exact per-sequence weighted mean NLL `[B]` and optional top-K / stop stats under `no_grad`.

    Immediately frees chunk logits so reference hidden states can be evicted before student backward.
    """
    if h_shifted.ndim != 3:
        raise ValueError(f"Expected h_shifted [B, S, D], got {tuple(h_shifted.shape)}")
    B, S, _ = h_shifted.shape
    if tuple(targets.shape) != (B, S):
        raise ValueError(f"Expected targets {(B, S)}, got {tuple(targets.shape)}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    dev = h_shifted.device
    valid = targets >= 0
    cw = (ce_weights.to(device=dev, dtype=torch.float32) if ce_weights is not None else valid.float()) * valid.float()
    per_seq_denom = cw.sum(dim=-1)
    per_seq_sum = torch.zeros(B, dtype=torch.float32, device=dev)

    token_nll = torch.zeros((B, S), dtype=torch.float32, device=dev) if return_token_nll else None
    tk_vals = torch.zeros((B, S, topk), dtype=torch.float32, device=dev) if topk > 0 else None
    tk_idx = torch.zeros((B, S, topk), dtype=torch.int32, device=dev) if topk > 0 else None
    unique_stop = tuple(dict.fromkeys(int(i) for i in stop_token_ids))
    stop_idx = torch.tensor(unique_stop, dtype=torch.long, device=dev) if unique_stop else None
    stop_probs = torch.zeros((B, S), dtype=torch.float32, device=dev) if stop_idx is not None else None

    for s0 in range(0, S, chunk_size):
        s1 = min(S, s0 + chunk_size)
        tgt = targets[:, s0:s1]
        vm = tgt >= 0
        if not bool(vm.any()):
            continue
        logits = _apply_head(h_shifted[:, s0:s1], lm_head, final_norm).float()
        vocab = logits.shape[-1]
        if topk > 0 and vocab <= topk:
            raise ValueError(f"topk ({topk}) must be strictly smaller than vocabulary size ({vocab})")
        lse = torch.logsumexp(logits, dim=-1)
        t_logit = logits.gather(-1, tgt.clamp_min(0).unsqueeze(-1).long()).squeeze(-1)
        nll = (lse - t_logit).masked_fill(~vm, 0.0)
        per_seq_sum = per_seq_sum + (nll * cw[:, s0:s1]).sum(dim=-1)
        if token_nll is not None:
            token_nll[:, s0:s1] = nll
        if topk > 0:
            vals, idx = torch.topk(logits, k=topk, dim=-1)
            tk_vals[:, s0:s1] = vals - lse.unsqueeze(-1)
            tk_idx[:, s0:s1] = idx.to(torch.int32)
        if stop_idx is not None:
            logp = logits - lse.unsqueeze(-1)
            stop_probs[:, s0:s1] = torch.exp(logp.index_select(-1, stop_idx)).sum(dim=-1)
        del logits, lse, t_logit, nll

    seq_mean_nll = per_seq_sum / per_seq_denom.clamp_min(1.0)
    total_denom = per_seq_denom.sum().clamp_min(1.0)
    token_mean_nll = per_seq_sum.sum() / total_denom
    return {
        "seq_mean_nll": seq_mean_nll,
        "token_mean_nll": token_mean_nll,
        "seq_weight_sum": per_seq_denom,
        "token_nll": token_nll,
        "tk_logp": tk_vals,
        "tk_idx": tk_idx,
        "stop_probs": stop_probs,
    }


def _normalize_precomputed_teacher(
    teacher_ids: torch.Tensor,
    teacher_probs: torch.Tensor,
    kl_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Accept either compacted `[N_kl, K]`/`[N_kl, K+1]` or uncompacted `[B, S, K]`/`[B, S, K+1]`."""
    B, S = kl_mask.shape
    if teacher_ids.ndim == 2:
        n_kl = int(kl_mask.sum().item())
        if teacher_ids.shape[0] != n_kl or teacher_probs.shape[0] != n_kl:
            raise ValueError(
                f"Compacted teacher_ids/probs length ({teacher_ids.shape[0]}, {teacher_probs.shape[0]}) "
                f"does not match kl_mask count ({n_kl})"
            )
        if teacher_probs.shape[-1] != teacher_ids.shape[-1] + 1:
            raise ValueError("teacher_probs must have K + 1 columns (top-K plus tail mass)")
        return teacher_ids, teacher_probs, True
    if teacher_ids.ndim == 3:
        if tuple(teacher_ids.shape[:2]) != (B, S) or tuple(teacher_probs.shape[:2]) != (B, S):
            raise ValueError("3D teacher_ids/teacher_probs must match [B, S] shape")
        if teacher_probs.shape[-1] != teacher_ids.shape[-1] + 1:
            raise ValueError("teacher_probs must have K + 1 columns (top-K plus tail mass)")
        return teacher_ids, teacher_probs, False
    raise ValueError(f"Unsupported teacher_ids rank {teacher_ids.ndim}")


class DetachedProgressiveHeadLoss:
    """Detached chunked LM-head VJP engine with Dual Progressive Margins, Top-K+tail KL,
    Bernoulli stop-token KL, per-token CE weights, and pre-backward VRAM eviction.

    Typical usage:
        head_loss = DetachedProgressiveHeadLoss(chunk_size=256, kl_topk=64, ...)
        grad_h, metrics = head_loss.compute_grad(h_final, labels, lm_head, ...)
        h_final.backward(grad_h)  # single trunk backward after chunk workspace is freed!
    """

    def __init__(
        self,
        *,
        chunk_size: int = 256,
        kl_topk: int = 64,
        lam_ce: float = 1.0,
        lam_margin: float = 0.0,
        margin_carry: float = 0.005,
        lam_prog: float = 0.0,
        margin_prog: float = 0.003,
        lam_kl: float = 0.0,
        lam_stop: float = 0.0,
        stop_token_ids: Sequence[int] = (),
        reduction: str = "seq_mean",
        empty_cuda_cache: bool = True,
        use_analytical_linear_vjp: bool = True,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if reduction not in ("seq_mean", "token_mean"):
            raise ValueError(f"Unsupported reduction {reduction!r}; expected 'seq_mean' or 'token_mean'")
        self.chunk_size = int(chunk_size)
        self.kl_topk = int(kl_topk)
        self.lam_ce = float(lam_ce)
        self.lam_margin = float(lam_margin)
        self.margin_carry = float(margin_carry)
        self.lam_prog = float(lam_prog)
        self.margin_prog = float(margin_prog)
        self.lam_kl = float(lam_kl)
        self.lam_stop = float(lam_stop)
        self.stop_token_ids = tuple(dict.fromkeys(int(i) for i in stop_token_ids))
        self.reduction = str(reduction)
        self.empty_cuda_cache = bool(empty_cuda_cache)
        self.use_analytical_linear_vjp = bool(use_analytical_linear_vjp)

    def compute_grad(
        self,
        h_final: torch.Tensor,
        labels: torch.Tensor,
        lm_head: Callable,
        *,
        final_norm: Callable | None = None,
        h_d1: torch.Tensor | None = None,
        h_prev: torch.Tensor | None = None,
        L_d1: torch.Tensor | None = None,
        L_prev: torch.Tensor | None = None,
        h_teacher: torch.Tensor | None = None,
        teacher_ids: torch.Tensor | None = None,
        teacher_probs: torch.Tensor | None = None,
        ce_weights: torch.Tensor | None = None,
        kl_mask: torch.Tensor | None = None,
        stop_mask: torch.Tensor | None = None,
        lam_ce: float | None = None,
        lam_margin: float | None = None,
        margin_carry: float | None = None,
        lam_prog: float | None = None,
        margin_prog: float | None = None,
        lam_kl: float | None = None,
        lam_stop: float | None = None,
        stop_token_ids: Sequence[int] | None = None,
        kl_topk: int | None = None,
        chunk_size: int | None = None,
        reduction: str | None = None,
        loss_scale: float = 1.0,
        model: Any = None,
        empty_cuda_cache: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute exact upstream gradient `grad_h_final` (`[B, S_full, D]`) and scalar metrics.

        Frees all vocab/chunk scratch buffers and optionally calls `torch.cuda.empty_cache()`
        BEFORE returning, so the caller's single `h_final.backward(grad_h_final)` never overlaps
        with `[chunk, V]` logit allocations.
        """
        if h_final.ndim != 3 or h_final.shape[1] < 2:
            raise ValueError(f"h_final must have shape [B, S>=2, D], got {tuple(h_final.shape)}")
        if tuple(labels.shape) != tuple(h_final.shape[:2]):
            raise ValueError(f"labels shape {tuple(labels.shape)} != h_final[:2] {tuple(h_final.shape[:2])}")

        eff_chunk = self.chunk_size if chunk_size is None else int(chunk_size)
        eff_topk = self.kl_topk if kl_topk is None else int(kl_topk)
        eff_lam_ce = self.lam_ce if lam_ce is None else float(lam_ce)
        eff_lam_margin = self.lam_margin if lam_margin is None else float(lam_margin)
        eff_margin_carry = self.margin_carry if margin_carry is None else float(margin_carry)
        eff_lam_prog = self.lam_prog if lam_prog is None else float(lam_prog)
        eff_margin_prog = self.margin_prog if margin_prog is None else float(margin_prog)
        eff_lam_kl = self.lam_kl if lam_kl is None else float(lam_kl)
        eff_lam_stop = self.lam_stop if lam_stop is None else float(lam_stop)
        eff_reduction = self.reduction if reduction is None else str(reduction)
        eff_empty = self.empty_cuda_cache if empty_cuda_cache is None else bool(empty_cuda_cache)
        eff_stop_ids = (
            self.stop_token_ids
            if stop_token_ids is None
            else tuple(dict.fromkeys(int(i) for i in stop_token_ids))
        )
        if eff_reduction not in ("seq_mean", "token_mean"):
            raise ValueError(f"Unsupported reduction {eff_reduction!r}")

        dev = h_final.device
        targets = labels[:, 1:].long()
        h_fin_s = h_final[:, :-1]
        B, S, D = h_fin_s.shape
        valid = targets >= 0

        if ce_weights is not None:
            if tuple(ce_weights.shape) != (B, S):
                raise ValueError(f"ce_weights shape {tuple(ce_weights.shape)} != {(B, S)}")
            cw_full = ce_weights.to(device=dev, dtype=torch.float32) * valid.float()
        else:
            cw_full = valid.float()

        seq_ce_denom = cw_full.sum(dim=-1)  # [B]
        seq_has_ce = seq_ce_denom > 0.0
        total_ce_weight = seq_ce_denom.sum()
        has_ce = eff_lam_ce > 0.0 and bool((seq_ce_denom > 0.0).any())

        # Resolve KL mask and source (either precomputed teacher bins or online h_teacher / h_d1).
        eff_h_teacher = h_teacher if h_teacher is not None else h_d1
        has_precomputed_kl = teacher_ids is not None and teacher_probs is not None
        if kl_mask is not None:
            if tuple(kl_mask.shape) != (B, S):
                raise ValueError(f"kl_mask shape {tuple(kl_mask.shape)} != {(B, S)}")
            km_full = kl_mask.to(device=dev, dtype=torch.bool)
        else:
            km_full = valid
        has_kl = eff_lam_kl > 0.0 and bool(km_full.any()) and (has_precomputed_kl or eff_h_teacher is not None)

        if has_precomputed_kl and has_kl:
            t_ids_norm, t_probs_norm, is_compacted_teacher = _normalize_precomputed_teacher(
                teacher_ids.to(device=dev), teacher_probs.to(device=dev, dtype=torch.float32), km_full
            )
            # Precompute prefix sum of kl_mask per chunk when teacher is compacted in row-major [B, S] order.
            # Notice: compacted teacher_ids/probs come from `tensor[km_full]` which flattens B then S!
            # Map each (b, s) to its compacted row index once cleanly.
            if is_compacted_teacher:
                flat_pos = torch.full((B * S,), -1, dtype=torch.long, device=dev)
                flat_pos[km_full.reshape(-1)] = torch.arange(
                    int(km_full.sum().item()), dtype=torch.long, device=dev
                )
                compacted_index = flat_pos.view(B, S)
            else:
                compacted_index = None
        else:
            t_ids_norm = t_probs_norm = compacted_index = None
            is_compacted_teacher = False

        # Resolve stop-token Bernoulli KL mask.
        if stop_mask is not None:
            if tuple(stop_mask.shape) != (B, S):
                raise ValueError(f"stop_mask shape {tuple(stop_mask.shape)} != {(B, S)}")
            sm_full = stop_mask.to(device=dev, dtype=torch.bool)
        else:
            sm_full = valid
        has_stop = (
            eff_lam_stop > 0.0
            and len(eff_stop_ids) > 0
            and eff_h_teacher is not None
            and bool(sm_full.any())
        )
        stop_idx = torch.tensor(eff_stop_ids, dtype=torch.long, device=dev) if has_stop else None

        if not (has_ce or has_kl or has_stop):
            raise ValueError("Empty supervision batch: no active CE, KL, or stop positions")

        # 1. Compute detached reference sequence NLLs when Dual Progressive Margins are enabled.
        need_d1_margin = eff_lam_margin > 0.0 and (L_d1 is not None or h_d1 is not None) and bool(seq_has_ce.any())
        need_prev_margin = eff_lam_prog > 0.0 and (L_prev is not None or h_prev is not None) and bool(seq_has_ce.any())
        need_hinge_sweep = need_d1_margin or need_prev_margin

        L_d1_vec = None
        if need_d1_margin:
            if L_d1 is not None:
                L_d1_vec = L_d1.detach().to(device=dev, dtype=torch.float32).reshape(B)
            else:
                L_d1_vec = chunked_seq_nll_and_topk(
                    h_d1[:, :-1].detach(), targets, lm_head, final_norm, ce_weights=cw_full, chunk_size=eff_chunk
                )["seq_mean_nll"]

        L_prev_vec = None
        if need_prev_margin:
            if L_prev is not None:
                L_prev_vec = L_prev.detach().to(device=dev, dtype=torch.float32).reshape(B)
            else:
                L_prev_vec = chunked_seq_nll_and_topk(
                    h_prev[:, :-1].detach(), targets, lm_head, final_norm, ce_weights=cw_full, chunk_size=eff_chunk
                )["seq_mean_nll"]

        # 2. Detached student NLL sweep ONLY when a margin hinge is active (otherwise computed in the single VJP pass!).
        if need_hinge_sweep:
            student_ref = chunked_seq_nll_and_topk(
                h_fin_s.detach(), targets, lm_head, final_norm, ce_weights=cw_full, chunk_size=eff_chunk
            )
            L_T_vec = student_ref["seq_mean_nll"]
            L_T_tok = student_ref["token_mean_nll"]
            if eff_reduction == "seq_mean":
                if need_d1_margin:
                    gap_d1 = torch.where(
                        seq_has_ce, L_T_vec - L_d1_vec + eff_margin_carry, torch.zeros_like(L_T_vec)
                    )
                    hinge_d1 = ((gap_d1 > 0.0) & seq_has_ce).float()
                    margin_d1_val = float(torch.clamp(gap_d1, min=0.0).mean().item())
                else:
                    hinge_d1 = torch.zeros(B, dtype=torch.float32, device=dev)
                    margin_d1_val = 0.0
                if need_prev_margin:
                    gap_prev = torch.where(
                        seq_has_ce, L_T_vec - L_prev_vec + eff_margin_prog, torch.zeros_like(L_T_vec)
                    )
                    hinge_prev = ((gap_prev > 0.0) & seq_has_ce).float()
                    margin_prev_val = float(torch.clamp(gap_prev, min=0.0).mean().item())
                else:
                    hinge_prev = torch.zeros(B, dtype=torch.float32, device=dev)
                    margin_prev_val = 0.0
                alpha_eff_vec = eff_lam_ce + eff_lam_margin * hinge_d1 + eff_lam_prog * hinge_prev
                ce_scale_vec = (alpha_eff_vec / (float(B) * seq_ce_denom.clamp_min(1.0))) * float(loss_scale)
            else:
                # token_mean: single scalar hinge over weighted token mean NLL across the batch.
                if need_d1_margin:
                    L_d1_tok = (L_d1_vec * seq_ce_denom).sum() / total_ce_weight.clamp_min(1.0)
                    gap_d1_s = L_T_tok - L_d1_tok + eff_margin_carry
                    hinge_d1_s = float(gap_d1_s.item() > 0.0)
                    margin_d1_val = float(max(0.0, float(gap_d1_s.item())))
                else:
                    hinge_d1_s = 0.0
                    margin_d1_val = 0.0
                if need_prev_margin:
                    L_prev_tok = (L_prev_vec * seq_ce_denom).sum() / total_ce_weight.clamp_min(1.0)
                    gap_prev_s = L_T_tok - L_prev_tok + eff_margin_prog
                    hinge_prev_s = float(gap_prev_s.item() > 0.0)
                    margin_prev_val = float(max(0.0, float(gap_prev_s.item())))
                else:
                    hinge_prev_s = 0.0
                    margin_prev_val = 0.0
                alpha_eff_s = eff_lam_ce + eff_lam_margin * hinge_d1_s + eff_lam_prog * hinge_prev_s
                ce_scale_vec = torch.full(
                    (B,),
                    (alpha_eff_s / float(total_ce_weight.clamp_min(1.0).item())) * float(loss_scale),
                    dtype=torch.float32,
                    device=dev,
                )
        else:
            margin_d1_val = 0.0
            margin_prev_val = 0.0
            if eff_reduction == "seq_mean":
                ce_scale_vec = (eff_lam_ce / (float(B) * seq_ce_denom.clamp_min(1.0))) * float(loss_scale)
            else:
                ce_scale_vec = torch.full(
                    (B,),
                    (eff_lam_ce / float(total_ce_weight.clamp_min(1.0).item())) * float(loss_scale),
                    dtype=torch.float32,
                    device=dev,
                )

        # KL and stop-hazard per-sequence denominators/scales.
        seq_kl_denom = km_full.float().sum(dim=-1)
        total_kl_count = seq_kl_denom.sum().clamp_min(1.0)
        if eff_reduction == "seq_mean":
            kl_scale_vec = (eff_lam_kl / (float(B) * seq_kl_denom.clamp_min(1.0))) * float(loss_scale)
        else:
            kl_scale_vec = torch.full(
                (B,),
                (eff_lam_kl / float(total_kl_count.item())) * float(loss_scale),
                dtype=torch.float32,
                device=dev,
            )

        seq_stop_denom = sm_full.float().sum(dim=-1)
        total_stop_count = seq_stop_denom.sum().clamp_min(1.0)
        if eff_reduction == "seq_mean":
            stop_scale_vec = (eff_lam_stop / (float(B) * seq_stop_denom.clamp_min(1.0))) * float(loss_scale)
        else:
            stop_scale_vec = torch.full(
                (B,),
                (eff_lam_stop / float(total_stop_count.item())) * float(loss_scale),
                dtype=torch.float32,
                device=dev,
            )

        # 3. Detached chunked VJP accumulation into preallocated grad_h_final [B, S_full, D].
        grad_h_final = torch.zeros_like(h_final)
        ce_sum_seq = torch.zeros(B, dtype=torch.float32, device=dev)
        kl_sum_seq = torch.zeros(B, dtype=torch.float32, device=dev)
        stop_sum_seq = torch.zeros(B, dtype=torch.float32, device=dev)

        can_use_analytical = (
            self.use_analytical_linear_vjp
            and final_norm is None
            and isinstance(lm_head, nn.Linear)
        )
        w_head = lm_head.weight.detach() if can_use_analytical else None
        b_head = lm_head.bias.detach() if (can_use_analytical and lm_head.bias is not None) else None

        sync_ctx = (
            model.no_sync() if (model is not None and hasattr(model, "no_sync")) else contextlib.nullcontext()
        )
        active_any = (cw_full > 0.0) | (km_full if has_kl else False) | (sm_full if has_stop else False)

        with sync_ctx:
            for s0 in range(0, S, eff_chunk):
                s1 = min(S, s0 + eff_chunk)
                chunk_active = active_any[:, s0:s1]
                if not bool(chunk_active.any()):
                    continue

                cw_c = cw_full[:, s0:s1]
                tgt_c = targets[:, s0:s1]
                km_c = km_full[:, s0:s1] if has_kl else None
                sm_c = sm_full[:, s0:s1] if has_stop else None

                if can_use_analytical:
                    with torch.no_grad():
                        hs_c = h_fin_s[:, s0:s1].detach()
                        logits_s = F.linear(hs_c.to(w_head.dtype), w_head, b_head).float()
                        vocab = logits_s.shape[-1]
                        logz_s = torch.logsumexp(logits_s, dim=-1, keepdim=True)
                        logp_s = logits_s - logz_s
                        p_s = torch.exp(logp_s)
                        d_logits = torch.zeros_like(logits_s)

                        if has_ce and bool((cw_c > 0.0).any()):
                            tgt_safe = tgt_c.clamp_min(0).unsqueeze(-1)
                            nll_c = -logp_s.gather(-1, tgt_safe).squeeze(-1)
                            ce_sum_seq = ce_sum_seq + (nll_c * cw_c).sum(dim=-1)
                            scale_ce = (cw_c * ce_scale_vec.unsqueeze(-1)).unsqueeze(-1)
                            d_logits.add_(p_s * scale_ce)
                            d_logits.scatter_add_(-1, tgt_safe, -scale_ce)

                        logits_t = None
                        if (has_kl and not has_precomputed_kl and bool(km_c.any())) or (
                            has_stop and bool(sm_c.any())
                        ):
                            ht_c = eff_h_teacher[:, s0:s1].detach()
                            logits_t = F.linear(ht_c.to(w_head.dtype), w_head, b_head).float()
                            logp_t = logits_t - torch.logsumexp(logits_t, dim=-1, keepdim=True)

                        if has_kl and bool(km_c.any()):
                            if has_precomputed_kl:
                                if is_compacted_teacher:
                                    # Compute only on active KL positions in this chunk, then scatter back.
                                    act_b, act_t = torch.where(km_c)
                                    row_ids = compacted_index[:, s0:s1][act_b, act_t]
                                    ids_sub = t_ids_norm[row_ids]
                                    probs_sub = t_probs_norm[row_ids]
                                    kl_sub, grad_sub = _masked_tail_kl_and_grad(
                                        logits_s[act_b, act_t],
                                        logp_s[act_b, act_t],
                                        p_s[act_b, act_t],
                                        ids_sub,
                                        probs_sub[:, :-1],
                                        probs_sub[:, -1:],
                                        need_grad=True,
                                    )
                                    kl_sum_seq.index_add_(0, act_b, kl_sub)
                                    d_logits[act_b, act_t] += grad_sub * kl_scale_vec[act_b].unsqueeze(-1)
                                else:
                                    ids_c = t_ids_norm[:, s0:s1]
                                    probs_c = t_probs_norm[:, s0:s1]
                                    kl_c, grad_c = _masked_tail_kl_and_grad(
                                        logits_s,
                                        logp_s,
                                        p_s,
                                        ids_c,
                                        probs_c[..., :-1],
                                        probs_c[..., -1:],
                                        need_grad=True,
                                    )
                                    km_f = km_c.float()
                                    kl_sum_seq = kl_sum_seq + (kl_c * km_f).sum(dim=-1)
                                    d_logits.add_(grad_c * (km_f * kl_scale_vec.unsqueeze(-1)).unsqueeze(-1))
                            else:
                                k = min(eff_topk, vocab - 1)
                                if k < 1:
                                    raise ValueError(f"Vocabulary size {vocab} too small for top-K + tail KL")
                                top_logp_t, top_idx = torch.topk(logp_t, k=k, dim=-1)
                                top_p_t = torch.exp(top_logp_t)
                                # Exact teacher tail mass via masked logsumexp (avoids 1 - sum underflow).
                                lse_t_tail = torch.logsumexp(
                                    logits_t.scatter(-1, top_idx, float("-inf")), dim=-1, keepdim=True
                                )
                                lse_t = torch.logsumexp(logits_t, dim=-1, keepdim=True)
                                tail_p_t = torch.exp((lse_t_tail - lse_t).clamp_max(0.0))
                                kl_c, grad_c = _masked_tail_kl_and_grad(
                                    logits_s, logp_s, p_s, top_idx, top_p_t, tail_p_t, need_grad=True
                                )
                                km_f = km_c.float()
                                kl_sum_seq = kl_sum_seq + (kl_c * km_f).sum(dim=-1)
                                d_logits.add_(grad_c * (km_f * kl_scale_vec.unsqueeze(-1)).unsqueeze(-1))

                        if has_stop and bool(sm_c.any()):
                            p_t_stop = torch.exp(logp_t.index_select(-1, stop_idx)).sum(dim=-1, keepdim=True)
                            bern_c, grad_s = _bernoulli_stop_kl_and_grad(p_s, p_t_stop, stop_idx, need_grad=True)
                            sm_f = sm_c.float()
                            stop_sum_seq = stop_sum_seq + (bern_c * sm_f).sum(dim=-1)
                            d_logits.add_(grad_s * (sm_f * stop_scale_vec.unsqueeze(-1)).unsqueeze(-1))

                        # Project [B, C, V] -> [B, C, D] immediately and free vocab buffers!
                        grad_c = F.linear(d_logits.to(w_head.dtype), w_head.t()).to(grad_h_final.dtype)
                        grad_h_final[:, s0:s1].copy_(grad_c)
                        del hs_c, logits_s, logz_s, logp_s, p_s, d_logits, grad_c
                        if logits_t is not None:
                            del logits_t, logp_t
                else:
                    # General detached leaf-autograd fallback (supports custom lm_head / final_norm).
                    h_chunk = h_fin_s[:, s0:s1].detach().requires_grad_(True)
                    logits_s = _apply_head(h_chunk, lm_head, final_norm).float()
                    vocab = logits_s.shape[-1]
                    logz_s = torch.logsumexp(logits_s, dim=-1, keepdim=True)
                    logp_s = logits_s - logz_s
                    p_s = torch.exp(logp_s)
                    chunk_loss = logits_s.new_zeros(())

                    if has_ce and bool((cw_c > 0.0).any()):
                        tgt_safe = tgt_c.clamp_min(0).unsqueeze(-1)
                        nll_c = -logp_s.gather(-1, tgt_safe).squeeze(-1)
                        ce_sum_seq = ce_sum_seq + (nll_c.detach() * cw_c).sum(dim=-1)
                        chunk_loss = chunk_loss + (nll_c * cw_c * ce_scale_vec.unsqueeze(-1)).sum()

                    logits_t = None
                    if (has_kl and not has_precomputed_kl and bool(km_c.any())) or (
                        has_stop and bool(sm_c.any())
                    ):
                        with torch.no_grad():
                            logits_t = _apply_head(eff_h_teacher[:, s0:s1].detach(), lm_head, final_norm).float()
                            logp_t = logits_t - torch.logsumexp(logits_t, dim=-1, keepdim=True)

                    if has_kl and bool(km_c.any()):
                        if has_precomputed_kl:
                            if is_compacted_teacher:
                                act_b, act_t = torch.where(km_c)
                                row_ids = compacted_index[:, s0:s1][act_b, act_t]
                                ids_sub = t_ids_norm[row_ids]
                                probs_sub = t_probs_norm[row_ids]
                                kl_sub, _ = _masked_tail_kl_and_grad(
                                    logits_s[act_b, act_t],
                                    logp_s[act_b, act_t],
                                    p_s[act_b, act_t],
                                    ids_sub,
                                    probs_sub[:, :-1],
                                    probs_sub[:, -1:],
                                    need_grad=False,
                                )
                                kl_sum_seq.index_add_(0, act_b, kl_sub.detach())
                                chunk_loss = chunk_loss + (kl_sub * kl_scale_vec[act_b]).sum()
                            else:
                                ids_c = t_ids_norm[:, s0:s1]
                                probs_c = t_probs_norm[:, s0:s1]
                                kl_c, _ = _masked_tail_kl_and_grad(
                                    logits_s,
                                    logp_s,
                                    p_s,
                                    ids_c,
                                    probs_c[..., :-1],
                                    probs_c[..., -1:],
                                    need_grad=False,
                                )
                                km_f = km_c.float()
                                kl_sum_seq = kl_sum_seq + (kl_c.detach() * km_f).sum(dim=-1)
                                chunk_loss = chunk_loss + (kl_c * km_f * kl_scale_vec.unsqueeze(-1)).sum()
                        else:
                            k = min(eff_topk, vocab - 1)
                            if k < 1:
                                raise ValueError(f"Vocabulary size {vocab} too small for top-K + tail KL")
                            with torch.no_grad():
                                top_logp_t, top_idx = torch.topk(logp_t, k=k, dim=-1)
                                top_p_t = torch.exp(top_logp_t)
                                lse_t_tail = torch.logsumexp(
                                    logits_t.scatter(-1, top_idx, float("-inf")), dim=-1, keepdim=True
                                )
                                lse_t = torch.logsumexp(logits_t, dim=-1, keepdim=True)
                                tail_p_t = torch.exp((lse_t_tail - lse_t).clamp_max(0.0))
                            kl_c, _ = _masked_tail_kl_and_grad(
                                logits_s, logp_s, p_s, top_idx, top_p_t, tail_p_t, need_grad=False
                            )
                            km_f = km_c.float()
                            kl_sum_seq = kl_sum_seq + (kl_c.detach() * km_f).sum(dim=-1)
                            chunk_loss = chunk_loss + (kl_c * km_f * kl_scale_vec.unsqueeze(-1)).sum()

                    if has_stop and bool(sm_c.any()):
                        with torch.no_grad():
                            p_t_stop = torch.exp(logp_t.index_select(-1, stop_idx)).sum(dim=-1, keepdim=True)
                        bern_c, _ = _bernoulli_stop_kl_and_grad(p_s, p_t_stop, stop_idx, need_grad=False)
                        sm_f = sm_c.float()
                        stop_sum_seq = stop_sum_seq + (bern_c.detach() * sm_f).sum(dim=-1)
                        chunk_loss = chunk_loss + (bern_c * sm_f * stop_scale_vec.unsqueeze(-1)).sum()

                    (grad_c,) = torch.autograd.grad(chunk_loss, h_chunk)
                    grad_h_final[:, s0:s1].copy_(grad_c.to(grad_h_final.dtype))
                    del h_chunk, logits_s, logz_s, logp_s, p_s, chunk_loss, grad_c
                    if logits_t is not None:
                        del logits_t, logp_t

        # 4. Aggregate scalar metrics and evict scratch caches BEFORE returning for trunk backward.
        if eff_reduction == "seq_mean":
            ce_val = float((ce_sum_seq / seq_ce_denom.clamp_min(1.0)).mean().item()) if has_ce else 0.0
            kl_val = float((kl_sum_seq / seq_kl_denom.clamp_min(1.0)).mean().item()) if has_kl else 0.0
            stop_val = float((stop_sum_seq / seq_stop_denom.clamp_min(1.0)).mean().item()) if has_stop else 0.0
        else:
            ce_val = float((ce_sum_seq.sum() / total_ce_weight.clamp_min(1.0)).item()) if has_ce else 0.0
            kl_val = float((kl_sum_seq.sum() / total_kl_count).item()) if has_kl else 0.0
            stop_val = float((stop_sum_seq.sum() / total_stop_count).item()) if has_stop else 0.0

        total_val = (
            eff_lam_ce * ce_val
            + eff_lam_margin * margin_d1_val
            + eff_lam_prog * margin_prev_val
            + eff_lam_kl * kl_val
            + eff_lam_stop * stop_val
        )
        metrics = {
            "loss": total_val,
            "ce": ce_val,
            "kl": kl_val,
            "stop_kl": stop_val,
            "margin_d1": margin_d1_val,
            "margin_prev": margin_prev_val,
            "scored_tokens": float(valid.sum().item() if has_ce else km_full.sum().item()),
        }
        del ce_sum_seq, kl_sum_seq, stop_sum_seq, cw_full
        if L_d1_vec is not None:
            del L_d1_vec
        if L_prev_vec is not None:
            del L_prev_vec
        if eff_empty and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return grad_h_final, metrics

    def backward(self, h_final: torch.Tensor, labels: torch.Tensor, lm_head: Callable, **kwargs) -> dict[str, float]:
        """Compute detached head VJP, evict vocab workspace, and invoke `h_final.backward(grad_h)` once."""
        grad_h, metrics = self.compute_grad(h_final, labels, lm_head, **kwargs)
        h_final.backward(grad_h)
        del grad_h
        return metrics


def detached_progressive_head_loss(
    h_final: torch.Tensor,
    labels: torch.Tensor,
    lm_head: Callable,
    **kwargs,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Functional shortcut to `DetachedProgressiveHeadLoss().compute_grad(...)`."""
    return DetachedProgressiveHeadLoss().compute_grad(h_final, labels, lm_head, **kwargs)
