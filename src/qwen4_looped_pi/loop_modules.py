"""Recurrent workspace and independent low-rank updates. Pass indices are one-based."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import LoopedQwen4Config


def _rms(x):
    return (x.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()


def _match(x, reference):
    return x * (_rms(reference.detach()) / _rms(x))


def _matrix(rows, cols):
    return nn.Parameter(torch.empty(rows, cols).normal_(std=1 / math.sqrt(cols)))


def _extra_pass(pass_idx, num_passes):
    if (pass_idx, num_passes) not in ((2, 2), (2, 3), (3, 3)):
        raise ValueError(f"Unsupported extra-pass horizon {(pass_idx, num_passes)}")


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


def apply_loop_cd_hidden(s_T, s_ref, omega, rms_match=True, *, hc_count=4, has_stream_axis=None):
    """Mix flat token features or explicit streams. Set has_stream_axis for ambiguous batches."""
    if omega == 0:
        return s_T
    with torch.autocast(device_type=s_T.device.type, enabled=False):
        final = s_T.float()
        z = final + omega * (final - s_ref.float())
        if rms_match:
            if has_stream_axis is None:
                # The decoder always supplies [B,S,C*D]. Also accept a single [C,D] token.
                has_stream_axis = final.ndim >= 4 or (final.ndim == 2 and final.shape[-2] == hc_count)
            if not has_stream_axis:
                final = final.unflatten(-1, (hc_count, -1))
            z = _match(z.reshape_as(final), final)
        return z.reshape_as(s_T).to(s_T.dtype)


def count_adapter_parameters(config: LoopedQwen4Config, text_config=None) -> dict[str, int]:
    """Count from projection dimensions. Supply the HF text config for alternate backbones."""
    c = config
    d, streams = c.hidden_size, c.hc_count
    width = d * streams
    entry = 8 * width + (3 * width + streams) * c.entry_rank
    mixers = len(c.tap_layers) * (7 * width + (2 * width + streams) * c.mixer_rank)
    if text_config is None:
        qsa = {i for i in range(c.num_hidden_layers) if (i + 1) % 4 == 0}
        q, kv, k, v, v_heads, experts, shared = 2*d, d//4, d, 2*d, 32, 256, d//4
    else:
        t = text_config
        qsa = {i for i, kind in enumerate(t.layer_types) if kind != "linear_attention"}
        q = t.num_attention_heads * t.head_dim
        kv = t.num_key_value_heads * t.head_dim
        k = t.linear_num_key_heads * t.linear_key_head_dim
        v_heads = t.linear_num_value_heads
        v = v_heads * t.linear_value_head_dim
        experts, shared = t.num_experts, t.shared_expert_intermediate_size
    qsa_sizes = ((d, 2*q), (d, kv), (d, kv), (q, d))
    gdn_sizes = ((d, 2*k + v), (d, v), (d, v_heads), (d, v_heads), (v, d))
    mlp_sizes = ((d, experts), (d, shared), (d, shared), (shared, d))
    loop = entry + mixers
    for i in range(c.core_start, c.early_coda_end):
        sites = (qsa_sizes if i in qsa else gdn_sizes) + mlp_sizes
        loop += c.loop_lora_rank * sum(a + b + 2 * (i < c.core_end) for a, b in sites)
    pi = len(c.pi_qsa_layers) * c.pi_lora_rank * sum(a + b for a, b in qsa_sizes)
    return {"loop": loop, "pi": pi, "joint": loop + pi}
