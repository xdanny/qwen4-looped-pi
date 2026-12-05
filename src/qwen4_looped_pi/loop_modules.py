"""Recurrent workspace and independent low-rank updates. Pass indices are one-based.

Supports both `qwen4_loop_pi_v1` (selector-gated bridges) and `qwen4_loop_pi_v2`
(Open-Channel v4.2 / Jason Titus canonical bridges without `C` selectors, with
`mul_ref_rms` / `rms_match` `s_hat_mode`, `delta_rms_match`, `anchor_dropout`,
`force_carry`, `anchor_only`, and outlier-guarded per-stream/global `LoopCD-Hidden`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import LoopedQwen4Config


RMS_EPS = 1e-6


def _rms(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    return (x.square().mean(dim=-1, keepdim=True) + eps).sqrt()


def _match(x: torch.Tensor, reference: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    return x * (_rms(reference.detach(), eps) / _rms(x, eps))


def _matrix(rows: int, cols: int, scale: float | None = None) -> nn.Parameter:
    std = (1.0 / math.sqrt(cols)) if scale is None else float(scale)
    return nn.Parameter(torch.empty(rows, cols, dtype=torch.float32).normal_(std=std))


def _extra_pass(pass_idx: int, num_passes: int) -> None:
    if (pass_idx, num_passes) not in ((2, 2), (2, 3), (3, 3)):
        raise ValueError(f"Unsupported extra-pass horizon {(pass_idx, num_passes)}")


def clamp_pass_slot(idx: int, table_rows: int, max_trained_passes: int | None = None) -> int:
    """Clamp slot index into `[0, cap]` where `cap = min(table_rows - 1, max(max_trained_passes - 2, 0))`."""
    if table_rows <= 0:
        return 0
    cap = table_rows - 1
    if max_trained_passes is not None:
        cap = min(cap, max(int(max_trained_passes) - 2, 0))
    return max(0, min(int(idx), cap))


def pass_slot_indices(
    pass_idx: int,
    num_passes: int,
    table_rows: int,
    max_trained_passes: int | None = None,
) -> tuple[int, int]:
    """Return clamped `(j, k)` slot indices for 1-based extra pass `p in 2..T`."""
    if pass_idx < 2 or pass_idx > num_passes:
        raise ValueError(f"Unsupported extra-pass horizon {(pass_idx, num_passes)}")
    j = clamp_pass_slot(pass_idx - 2, table_rows, max_trained_passes)
    k = clamp_pass_slot(num_passes - pass_idx, table_rows, max_trained_passes)
    return j, k


# ==============================================================================
# v1 (`qwen4_loop_pi_v1`) Selector-Gated Bridge & Horizon Modules (Preserved)
# ==============================================================================


class _HCBridge(nn.Module):
    def __init__(self, hidden_size, hc_count, gate_names):
        super().__init__()
        self.stream_shape = (hc_count, hidden_size)
        for gate in gate_names:
            for suffix in ("_0", "_p3", "_rem1"):
                self.register_parameter(gate + suffix, nn.Parameter(torch.zeros(self.stream_shape)))

    def streams(self, x):
        if x.shape[-1] == math.prod(self.stream_shape):
            return x.unflatten(-1, self.stream_shape).float()
        if x.shape[-2:] != self.stream_shape:
            raise ValueError(f"Expected a workspace with streams of shape {self.stream_shape}")
        return x.float()

    def gate(self, name, pass_idx, num_passes):
        result = getattr(self, name + "_0").float()
        if pass_idx == 3:
            result = result + getattr(self, name + "_p3").float()
        if num_passes - pass_idx == 1:
            result = result + getattr(self, name + "_rem1").float()
        return result.tanh()


class HCWorkspaceEntry(_HCBridge):
    def __init__(self, hidden_size=2048, hc_count=4, rank=128):
        super().__init__(hidden_size, hc_count, ("g_state", "g_mix"))
        width = hc_count * hidden_size
        self.norm_a = nn.Parameter(torch.zeros(self.stream_shape))
        self.norm_s = nn.Parameter(torch.zeros(self.stream_shape))
        self.A = _matrix(rank, 2 * width)
        self.B = _matrix(width, rank)
        self.C = nn.Parameter(torch.zeros(hc_count, rank))

    def forward(self, anchor, previous, pass_idx, num_passes, carry_suppressed=False):
        _extra_pass(pass_idx, num_passes)
        with torch.autocast(device_type=anchor.device.type, enabled=False):
            a = self.streams(anchor)
            u = (1 + self.norm_a.float()) * a / _rms(a)
            if carry_suppressed:
                v = torch.zeros_like(u)
            else:
                s = self.streams(previous)
                v = (1 + self.norm_s.float()) * s / _rms(s)
            z = F.linear(torch.cat((v.flatten(-2), u.flatten(-2)), dim=-1), self.A.float())
            d = F.linear(z, self.B.float()).unflatten(-1, self.stream_shape)
            selector = F.linear(z, self.C.float()).sigmoid().unsqueeze(-1)
            update = self.gate("g_mix", pass_idx, num_passes) * _match(d, a)
            if not carry_suppressed:
                update = update + self.gate("g_state", pass_idx, num_passes) * (_match(v, a) - a)
            return (a + selector * update).reshape_as(anchor).to(anchor.dtype)


class HCCrossPassMixer(_HCBridge):
    def __init__(self, hidden_size=2048, hc_count=4, rank=64):
        super().__init__(hidden_size, hc_count, ("g_scale", "g_carry"))
        width = hc_count * hidden_size
        self.norm = nn.Parameter(torch.zeros(self.stream_shape))
        self.A = _matrix(rank, width)
        self.B = _matrix(width, rank)
        self.C = nn.Parameter(torch.zeros(hc_count, rank))

    def forward(self, current, previous, pass_idx, num_passes, carry_suppressed=False):
        _extra_pass(pass_idx, num_passes)
        with torch.autocast(device_type=current.device.type, enabled=False):
            x = self.streams(current)
            scale = 1 + self.norm.float()
            zx = F.linear((scale * x / _rms(x)).flatten(-2), self.A.float())
            update = self.gate("g_scale", pass_idx, num_passes) * x
            if carry_suppressed:
                z = zx
            else:
                m = self.streams(previous)
                zm = F.linear((scale * m / _rms(m)).flatten(-2), self.A.float())
                d = F.linear(zm, self.B.float()).unflatten(-1, self.stream_shape)
                update = update + self.gate("g_carry", pass_idx, num_passes) * _match(d, x)
                z = zm + zx
            selector = F.linear(z, self.C.float()).sigmoid().unsqueeze(-1)
            return (x + selector * update).reshape_as(current).to(current.dtype)


class PiLoRA(nn.Module):
    """An additive delta only. Coda uses the same factors with its own rank and scale."""

    def __init__(self, in_features, out_features, rank=32, alpha=64.0):
        super().__init__()
        self.A = _matrix(rank, in_features)
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = F.linear(x.float(), self.A.float())
            return F.linear(z, self.B.float()) * self.scaling


class HorizonLoRA(PiLoRA):
    def __init__(self, in_features, out_features, rank=16, alpha=32.0):
        super().__init__(in_features, out_features, rank, alpha)
        self.delta_p3 = nn.Parameter(torch.zeros(rank))
        self.delta_rem1 = nn.Parameter(torch.zeros(rank))

    def forward(self, x, pass_idx, num_passes):
        _extra_pass(pass_idx, num_passes)
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = F.linear(x.float(), self.A.float())
            if pass_idx == 3:
                z = z * (1 + self.delta_p3.float())
            if num_passes - pass_idx == 1:
                z = z * (1 + self.delta_rem1.float())
            return F.linear(z, self.B.float()) * self.scaling


# ==============================================================================
# v2 (`qwen4_loop_pi_v2`) Canonical Titus / Open-Channel v4.2 Modules
# ==============================================================================


class GroupedRMSNorm(nn.Module):
    """Per-stream FP32 RMSNorm with zero-centered `(1 + weight)` parameterization."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        xf = x4.float()
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return xf * inv_rms * (1.0 + self.weight.float())


class HCWorkspaceEntryV42(nn.Module):
    """Open-Channel v4.2 / Titus canonical 4-stream recurrent workspace entry (no `C` selector).

    Canonical parameter names (under `loop.workspace_entry.*`):
      `norm_s.weight`, `norm_a.weight`, `entry_a`, `entry_b`,
      `g_state_base`, `g_mix_base`,
      `g_state_pass`, `g_state_rem`, `g_mix_pass`, `g_mix_rem`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        hc_count: int = 4,
        rank: int = 128,
        *,
        max_extra_passes: int = 3,
        max_trained_passes: int = 3,
        per_pass_conditioning: bool = True,
        s_hat_mode: str = "mul_ref_rms",
        delta_rms_match: bool = True,
        anchor_dropout: float = 0.0,
        eps: float = RMS_EPS,
    ) -> None:
        super().__init__()
        if s_hat_mode not in ("mul_ref_rms", "rms_match"):
            raise ValueError(f"Unsupported s_hat_mode {s_hat_mode!r}")
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.stream_shape = (self.hc_count, self.hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.rank = eff_rank
        self.max_extra_passes = int(max_extra_passes)
        self.max_trained_passes = int(max_trained_passes)
        self.per_pass = bool(per_pass_conditioning and self.max_extra_passes > 0)
        self.s_hat_mode = str(s_hat_mode)
        self.delta_rms_match = bool(delta_rms_match)
        self.anchor_dropout = float(anchor_dropout)
        self.eps = float(eps)

        self.norm_s = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=self.eps)
        self.norm_a = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=self.eps)
        in_cat = 2 * self.stream_dim
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.entry_a = _matrix(eff_rank, in_cat, scale=1.0 / math.sqrt(in_cat))
        self.entry_b = _matrix(self.stream_dim, eff_rank, scale=b_scale)

        self.g_state_base = nn.Parameter(torch.zeros(self.stream_shape, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(self.stream_shape, dtype=torch.float32))
        if self.per_pass:
            table_shape = (self.max_extra_passes, self.hc_count, self.hidden_size)
            self.g_state_pass = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))
            self.g_state_rem = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))
            self.g_mix_pass = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))
            self.g_mix_rem = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))

    def _streams(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == self.stream_dim:
            return x.unflatten(-1, self.stream_shape).float()
        if x.shape[-2:] != self.stream_shape:
            raise ValueError(f"Expected a workspace with streams of shape {self.stream_shape}")
        return x.float()

    def effective_gates(
        self,
        pass_idx: int,
        num_passes: int,
        *,
        max_trained_passes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gs = self.g_state_base.float()
        gm = self.g_mix_base.float()
        if self.per_pass:
            j, k = pass_slot_indices(
                pass_idx,
                num_passes,
                self.max_extra_passes,
                self.max_trained_passes if max_trained_passes is None else max_trained_passes,
            )
            gs = gs + self.g_state_pass[j].float() + self.g_state_rem[k].float()
            gm = gm + self.g_mix_pass[j].float() + self.g_mix_rem[k].float()
        return gs, gm

    def forward(
        self,
        anchor: torch.Tensor,
        previous: torch.Tensor,
        pass_idx: int,
        num_passes: int,
        *,
        anchor_only: bool = False,
        force_carry: bool = False,
        anchor_dropout: float | None = None,
        max_trained_passes: int | None = None,
    ) -> torch.Tensor:
        if anchor_only:
            return anchor
        with torch.autocast(device_type=anchor.device.type, enabled=False):
            af = self._streams(anchor)
            ref_af = af.detach()
            p_drop = self.anchor_dropout if anchor_dropout is None else float(anchor_dropout)
            if self.training and p_drop > 0.0 and not force_carry:
                a_eff = F.dropout(af, p=p_drop, training=True)
            else:
                a_eff = af
            sf = self._streams(previous)
            ns = self.norm_s(sf)
            na = self.norm_a(a_eff)
            if self.s_hat_mode == "mul_ref_rms":
                s_hat = ns * _rms(ref_af, self.eps)
            else:
                s_hat = _match(ns, ref_af, self.eps)
            cat_flat = torch.cat((ns.flatten(-2), na.flatten(-2)), dim=-1)
            delta = F.linear(F.linear(cat_flat, self.entry_a.float()), self.entry_b.float()).reshape_as(af)
            gs, gm = self.effective_gates(pass_idx, num_passes, max_trained_passes=max_trained_passes)
            gs_eff = torch.ones_like(gs) if force_carry else torch.tanh(gs)
            if self.delta_rms_match:
                delta_scaled = _match(delta, ref_af, self.eps)
                out = a_eff + gs_eff * (s_hat - a_eff) + torch.tanh(gm) * delta_scaled
            else:
                out = a_eff + gs_eff * (s_hat - a_eff) + gm * delta
            return out.reshape_as(anchor).to(anchor.dtype)


class HCCrossPassMixerV42(nn.Module):
    """Open-Channel v4.2 / Titus canonical 4-stream cross-pass mixer (no `C` selector).

    Canonical parameter names (under `loop.cross_pass_mixers.{lid}.*`):
      `norm.weight`, `mix_a`, `mix_b`, `gamma`, `delta_kappa`,
      `gamma_pass`, `gamma_rem`, `dkappa_pass`, `dkappa_rem`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        hc_count: int = 4,
        rank: int = 128,
        *,
        max_extra_passes: int = 3,
        max_trained_passes: int = 3,
        per_pass_conditioning: bool = True,
        delta_rms_match: bool = True,
        eps: float = RMS_EPS,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.stream_shape = (self.hc_count, self.hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.rank = eff_rank
        self.max_extra_passes = int(max_extra_passes)
        self.max_trained_passes = int(max_trained_passes)
        self.per_pass = bool(per_pass_conditioning and self.max_extra_passes > 0)
        self.delta_rms_match = bool(delta_rms_match)
        self.eps = float(eps)

        self.norm = GroupedRMSNorm(self.hc_count, self.hidden_size, eps=self.eps)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.mix_a = _matrix(eff_rank, self.stream_dim, scale=1.0 / math.sqrt(self.stream_dim))
        self.mix_b = _matrix(self.stream_dim, eff_rank, scale=b_scale)

        self.gamma = nn.Parameter(torch.zeros(self.stream_shape, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(self.stream_shape, dtype=torch.float32))
        if self.per_pass:
            table_shape = (self.max_extra_passes, self.hc_count, self.hidden_size)
            self.gamma_pass = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))
            self.gamma_rem = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))
            self.dkappa_pass = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))
            self.dkappa_rem = nn.Parameter(torch.zeros(table_shape, dtype=torch.float32))

    def _streams(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == self.stream_dim:
            return x.unflatten(-1, self.stream_shape).float()
        if x.shape[-2:] != self.stream_shape:
            raise ValueError(f"Expected a workspace with streams of shape {self.stream_shape}")
        return x.float()

    def effective_gates(
        self,
        pass_idx: int,
        num_passes: int,
        *,
        max_trained_passes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.gamma.float()
        dk = self.delta_kappa.float()
        if self.per_pass:
            j, k = pass_slot_indices(
                pass_idx,
                num_passes,
                self.max_extra_passes,
                self.max_trained_passes if max_trained_passes is None else max_trained_passes,
            )
            g = g + self.gamma_pass[j].float() + self.gamma_rem[k].float()
            dk = dk + self.dkappa_pass[j].float() + self.dkappa_rem[k].float()
        return g, dk

    def forward(
        self,
        current: torch.Tensor,
        previous: torch.Tensor,
        pass_idx: int,
        num_passes: int,
        *,
        anchor_only: bool = False,
        max_trained_passes: int | None = None,
    ) -> torch.Tensor:
        if anchor_only:
            return current
        with torch.autocast(device_type=current.device.type, enabled=False):
            x4 = self._streams(current)
            m4 = self._streams(previous)
            u_flat = self.norm(m4).flatten(-2)
            delta4 = F.linear(F.linear(u_flat, self.mix_a.float()), self.mix_b.float()).reshape_as(m4)
            g, dk = self.effective_gates(pass_idx, num_passes, max_trained_passes=max_trained_passes)
            if self.delta_rms_match:
                delta_scaled = _match(delta4, x4.detach(), self.eps)
                out4 = x4 + torch.tanh(dk) * x4 + torch.tanh(g) * delta_scaled
            else:
                out4 = x4 + dk * x4 + g * delta4
            return out4.reshape_as(current).to(current.dtype)


class TitusLoRA(nn.Module):
    """Canonical Titus horizon-modulated LoRA (`lora_a`, `lora_b`, optional `pass_delta`, `rem_delta`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 32.0,
        *,
        max_extra_passes: int = 0,
        max_trained_passes: int = 3,
        per_pass_conditioning: bool = True,
    ) -> None:
        super().__init__()
        eff_rank = min(int(rank), int(in_features), int(out_features))
        if eff_rank <= 0:
            raise ValueError(f"TitusLoRA rank must be positive, got {rank}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = eff_rank
        self.scaling = (float(alpha) / float(eff_rank)) if float(alpha) > 0.0 else 1.0
        self.max_extra_passes = int(max_extra_passes)
        self.max_trained_passes = int(max_trained_passes)
        self.has_pass_gates = bool(per_pass_conditioning and self.max_extra_passes > 0)

        self.lora_a = _matrix(eff_rank, self.in_features, scale=1.0 / math.sqrt(self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, eff_rank, dtype=torch.float32))
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(self.max_extra_passes, eff_rank, dtype=torch.float32))
            self.rem_delta = nn.Parameter(torch.zeros(self.max_extra_passes, eff_rank, dtype=torch.float32))

    @property
    def B(self) -> nn.Parameter:
        """Compatibility alias for zero-check helpers."""
        return self.lora_b

    def forward(
        self,
        x: torch.Tensor,
        pass_idx: int | None = None,
        num_passes: int | None = None,
        *,
        slot_override: tuple[int, int] | None = None,
        max_trained_passes: int | None = None,
    ) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = F.linear(x.float(), self.lora_a.float())
            if self.has_pass_gates:
                if slot_override is not None:
                    j, k = slot_override
                elif pass_idx is not None and num_passes is not None:
                    j, k = pass_slot_indices(
                        pass_idx,
                        num_passes,
                        self.max_extra_passes,
                        self.max_trained_passes if max_trained_passes is None else max_trained_passes,
                    )
                else:
                    raise ValueError("Core TitusLoRA requires pass_idx/num_passes or slot_override")
                gate = 1.0 + self.pass_delta[j].float() + self.rem_delta[k].float()
                h = h * gate
            return F.linear(h, self.lora_b.float()) * self.scaling


# ==============================================================================
# LoopCD-Hidden (per_stream / global + optional outlier & span gating)
# ==============================================================================


def apply_loop_cd_hidden(
    s_T: torch.Tensor,
    s_ref: torch.Tensor | None,
    omega: float,
    rms_match: bool = True,
    *,
    hc_count: int = 4,
    has_stream_axis: bool | None = None,
    rms_mode: str = "per_stream",
    outlier_rms_thresh: float = 0.0,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """LoopCD-Hidden extrapolation before Coda (`per_stream` or `global`, optional outlier & span guard).

    Set `has_stream_axis=False` for packed `[N, hc_count * D]` or `[B, S, hc_count * D]` tensors
    so `N == hc_count` is never confused with a single `[hc_count, D]` token.
    """
    if float(omega) == 0.0:
        return s_T
    if s_ref is None:
        raise ValueError("s_ref is required when omega != 0")
    if rms_mode not in ("per_stream", "global"):
        raise ValueError(f"Unsupported rms_mode {rms_mode!r}")
    if float(outlier_rms_thresh) < 0.0 or not math.isfinite(float(outlier_rms_thresh)):
        raise ValueError(f"outlier_rms_thresh must be finite and non-negative, got {outlier_rms_thresh!r}")

    with torch.autocast(device_type=s_T.device.type, enabled=False):
        final = s_T.float()
        ref = s_ref.float()
        if has_stream_axis is None:
            # Backward-compatible inference: decoder supplies [B, S, C*D]; also accept single [C, D].
            has_stream_axis = final.ndim >= 4 or (final.ndim == 2 and final.shape[-2] == hc_count)

        if rms_mode == "global":
            if has_stream_axis:
                final_work = final.flatten(-2)
                ref_work = ref.flatten(-2)
            else:
                final_work = final
                ref_work = ref
        else:
            if has_stream_axis:
                final_work = final
                ref_work = ref
            else:
                final_work = final.unflatten(-1, (hc_count, -1))
                ref_work = ref.unflatten(-1, (hc_count, -1))

        thresh = float(outlier_rms_thresh)
        if thresh > 0.0:
            sigma = _rms(final_work)
            keep_mask = final_work.abs() <= (thresh * sigma)
        else:
            keep_mask = None

        if active_mask is not None:
            t_mask = active_mask.to(device=final_work.device, dtype=torch.bool)
            while t_mask.ndim < final_work.ndim:
                t_mask = t_mask.unsqueeze(-1)
            extrap_mask = t_mask if keep_mask is None else (keep_mask & t_mask)
        else:
            extrap_mask = keep_mask

        if extrap_mask is None:
            z = final_work + float(omega) * (final_work - ref_work)
            if rms_match:
                z = _match(z, final_work)
        else:
            delta = torch.where(extrap_mask, final_work - ref_work, torch.zeros_like(final_work))
            z = final_work + float(omega) * delta
            if rms_match:
                km = (keep_mask if keep_mask is not None else torch.ones_like(final_work, dtype=torch.bool)).to(
                    dtype=final_work.dtype
                )
                cnt = km.sum(dim=-1, keepdim=True)
                cnt_safe = cnt.clamp_min(1.0)
                src_ms = (z * km).square().sum(dim=-1, keepdim=True) / cnt_safe
                ref_ms = (final_work * km).square().sum(dim=-1, keepdim=True) / cnt_safe
                scale = (ref_ms + RMS_EPS).sqrt() / (src_ms + RMS_EPS).sqrt()
                z_scaled = torch.where(cnt > 0.0, z * scale, z)
                z = torch.where(extrap_mask, z_scaled, final_work)

        return z.reshape_as(s_T).to(s_T.dtype)


outlier_guarded_loopcd_hidden_per_stream = apply_loop_cd_hidden


# ==============================================================================
# Exact Parameter Counting (v1 and v2)
# ==============================================================================


def count_adapter_parameters(config: LoopedQwen4Config, text_config=None) -> dict[str, int]:
    """Count from projection dimensions. Supply the HF text config for alternate backbones."""
    c = config
    d, streams = c.hidden_size, c.hc_count
    width = d * streams
    if text_config is None:
        qsa = {i for i in range(c.num_hidden_layers) if (i + 1) % 4 == 0}
        q, kv, k, v, v_heads, experts, shared = 2 * d, d // 4, d, 2 * d, 32, 256, d // 4
    else:
        t = text_config
        qsa = {i for i, kind in enumerate(t.layer_types) if kind != "linear_attention"}
        q = t.num_attention_heads * t.head_dim
        kv = t.num_key_value_heads * t.head_dim
        k = t.linear_num_key_heads * t.linear_key_head_dim
        v_heads = t.linear_num_value_heads
        v = v_heads * t.linear_value_head_dim
        experts, shared = t.num_experts, t.shared_expert_intermediate_size
    qsa_sizes = ((d, 2 * q), (d, kv), (d, kv), (q, d))
    gdn_sizes = ((d, 2 * k + v), (d, v), (d, v_heads), (d, v_heads), (v, d))
    shared_sizes = ((d, shared), (d, shared), (shared, d))
    router_size = (d, experts)
    mlp_sizes = (router_size,) + shared_sizes

    if not c.is_v2 or c.bridge_recipe == "pi_v1_selectors":
        entry = 8 * width + (3 * width + streams) * c.entry_rank
        mixers = len(c.tap_layers) * (7 * width + (2 * width + streams) * c.mixer_rank)
        loop = entry + mixers
        for i in range(c.core_start, c.early_coda_end):
            sites = (qsa_sizes if i in qsa else gdn_sizes) + mlp_sizes
            loop += c.loop_lora_rank * sum(a + b + 2 * (i < c.core_end) for a, b in sites)
        pi = len(c.pi_qsa_layers) * c.pi_lora_rank * sum(a + b for a, b in qsa_sizes)
        return {"loop": loop, "pi": pi, "joint": loop + pi}

    # v2 (`bridge_recipe == "titus"`)
    extra_rows = c.max_extra_passes if c.per_pass_conditioning else 0
    eff_entry_r = min(c.entry_rank, width)
    eff_mix_r = min(c.mixer_rank, width)
    # Entry: norm_s + norm_a (2*W) + g_state_base + g_mix_base (2*W) + 4*extra_rows*W + entry_a (r*2W) + entry_b (W*r)
    entry = (4 + 4 * extra_rows) * width + 3 * width * eff_entry_r
    # Mixer: norm (W) + gamma + delta_kappa (2*W) + 4*extra_rows*W + mix_a (r*W) + mix_b (W*r)
    mixers = len(c.mixer_layers) * ((3 + 4 * extra_rows) * width + 2 * width * eff_mix_r)
    loop = entry + mixers
    if c.loop_lora_rank > 0 or c.gate_lora_rank > 0:
        for i in range(c.core_start, c.core_end):
            if c.loop_lora_rank > 0:
                sites = (qsa_sizes if i in qsa else gdn_sizes) + shared_sizes
                for a, b in sites:
                    r = min(c.loop_lora_rank, a, b)
                    loop += r * (a + b + 2 * extra_rows)
            if c.gate_lora_rank > 0:
                a, b = router_size
                r = min(c.gate_lora_rank, a, b)
                loop += r * (a + b + 2 * extra_rows)
    if c.coda_lora_layers > 0 and (c.coda_lora_rank > 0 or c.coda_gate_lora_rank > 0):
        for i in range(c.core_end, c.core_end + c.coda_lora_layers):
            if c.coda_lora_rank > 0:
                sites = (qsa_sizes if i in qsa else gdn_sizes) + shared_sizes
                for a, b in sites:
                    r = min(c.coda_lora_rank, a, b)
                    loop += r * (a + b)
            if c.coda_gate_lora_rank > 0:
                a, b = router_size
                r = min(c.coda_gate_lora_rank, a, b)
                loop += r * (a + b)
    pi = 0
    if c.pi_lora_rank > 0 and c.pi_qsa_layers:
        pi = len(c.pi_qsa_layers) * c.pi_lora_rank * sum(a + b for a, b in qsa_sizes)
    return {"loop": loop, "pi": pi, "joint": loop + pi}
