"""Frozen Qwen4 expert storage, bounded backward replay, chunked QSA and GDN time windows."""

import importlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import FP8_MODEL, FP8_REVISION


_FLA_GVA_NEEDS_EXPAND = None


def fla_chunk_gdn_available(device=None) -> bool:
    """Return True when flash-linear-attention's chunk GDN kernel is usable on the target CUDA device."""
    if device is None:
        if not torch.cuda.is_available():
            return False
    else:
        if torch.device(device).type != "cuda":
            return False
    try:
        mod = importlib.import_module("fla.ops.gated_delta_rule")
        return callable(getattr(mod, "chunk_gated_delta_rule", None))
    except Exception:
        return False


def _call_chunk_gated_delta_rule(
    chunk_fn,
    q,
    k,
    v,
    *,
    g,
    beta,
    initial_state,
    output_final_state=True,
    use_qk_l2norm_in_kernel=True,
    default_fn=None,
):
    """Invoke chunk GDN safely when H_k != H_v (GVA), expanding q/k if fla rejects GVA."""
    global _FLA_GVA_NEEDS_EXPAND
    is_gva = q.shape[2] != v.shape[2]
    is_default = default_fn is not None and chunk_fn is default_fn
    if is_gva:
        if v.shape[2] % q.shape[2] != 0:
            raise ValueError(f"GDN value heads ({v.shape[2]}) must be a multiple of key heads ({q.shape[2]})")
        ratio = v.shape[2] // q.shape[2]
        if is_default and _FLA_GVA_NEEDS_EXPAND is True:
            q = q.repeat_interleave(ratio, dim=2)
            k = k.repeat_interleave(ratio, dim=2)
            return chunk_fn(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
    try:
        return chunk_fn(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    except (AssertionError, ValueError, RuntimeError):
        if not is_gva:
            raise
        ratio = v.shape[2] // q.shape[2]
        out = chunk_fn(
            q.repeat_interleave(ratio, dim=2),
            k.repeat_interleave(ratio, dim=2),
            v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if is_default:
            _FLA_GVA_NEEDS_EXPAND = True
        return out


def chunked_qsa_gather_attention(
    query_states,
    key_states,
    value_states,
    topk_indices,
    *,
    scaling,
    q_chunk_size=512,
    dropout=0.0,
    training=False,
    enforce_causal=True,
    checkpoint_chunks=True,
):
    """Exact differentiable query-chunked top-k gather sparse attention without dense [B,1,S,S] masks."""
    if q_chunk_size < 1:
        raise ValueError("q_chunk_size must be positive")
    batch, num_q_heads, q_len, head_dim = query_states.shape
    _, num_kv_heads, kv_len, _ = key_states.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("Query heads must be divisible by KV heads")
    num_kv_groups = num_q_heads // num_kv_heads
    q_offset = kv_len - q_len

    k_flat = key_states.transpose(1, 2).reshape(batch * kv_len, num_kv_heads, head_dim)
    v_flat = value_states.transpose(1, 2).reshape(batch * kv_len, num_kv_heads, head_dim)
    batch_offsets = torch.arange(batch, device=query_states.device, dtype=torch.long)[:, None, None] * kv_len

    def run_chunk(q_c, k_f, v_f, idx_c, q_start):
        c_len = q_c.shape[2]
        idx_long = idx_c.long()
        valid = (idx_long >= 0) & (idx_long < kv_len)
        if enforce_causal:
            q_pos = torch.arange(q_start, q_start + c_len, device=idx_long.device, dtype=torch.long) + q_offset
            valid = valid & (idx_long <= q_pos[None, :, None])
        valid_cols = valid.any(dim=(0, 1))
        if not bool(valid_cols.any()):
            return q_c.transpose(1, 2) * 0.0
        idx_sel = idx_long[:, :, valid_cols]
        valid_sel = valid[:, :, valid_cols]
        safe_idx = idx_sel.clamp(0, kv_len - 1)
        flat_idx = (safe_idx + batch_offsets).reshape(-1)
        k_eff = idx_sel.shape[-1]

        k_g = k_f.index_select(0, flat_idx).view(batch, c_len, k_eff, num_kv_heads, head_dim).transpose(2, 3)
        v_g = v_f.index_select(0, flat_idx).view(batch, c_len, k_eff, num_kv_heads, head_dim).transpose(2, 3)
        q_g = q_c.view(batch, num_kv_heads, num_kv_groups, c_len, head_dim).permute(0, 3, 1, 2, 4)

        scores = torch.matmul(q_g, k_g.transpose(-1, -2)).float() * scaling
        valid_mask = valid_sel[:, :, None, None, :]
        has_valid = valid_mask.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~valid_mask, float("-inf"))
        scores = torch.where(has_valid, scores, torch.zeros_like(scores))
        weights = F.softmax(scores, dim=-1, dtype=torch.float32)
        weights = torch.where(has_valid, weights, torch.zeros_like(weights)).to(q_c.dtype)
        if dropout > 0.0 and training:
            weights = F.dropout(weights, p=dropout, training=True)
        out = torch.matmul(weights, v_g)
        return out.reshape(batch, c_len, num_q_heads, head_dim)

    outputs = []
    use_ckpt = (
        checkpoint_chunks
        and torch.is_grad_enabled()
        and (query_states.requires_grad or k_flat.requires_grad or v_flat.requires_grad)
    )
    for start in range(0, q_len, q_chunk_size):
        end = min(start + q_chunk_size, q_len)
        q_c = query_states[:, :, start:end, :]
        idx_c = topk_indices[:, start:end, :]
        if use_ckpt:
            out_c = checkpoint(run_chunk, q_c, k_flat, v_flat, idx_c, start, use_reentrant=False)
        else:
            out_c = run_chunk(q_c, k_flat, v_flat, idx_c, start)
        outputs.append(out_c)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)


def _chunked_indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_rotary_pos_emb,
        prepare_compression_groups,
        select_topk_indices,
    )

    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    chunk_size = getattr(self, "_qsa_indexer_chunk_size", 2048)
    with torch.no_grad():
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
        group_size = self.compress_ratio
        tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None

        cos, sin = position_embeddings
        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
        )

        q = self.q_layernorm(q.reshape(*hidden_shape))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(*hidden_shape).squeeze(2)

        rope_dim = cos.shape[-1]
        states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        groups, tail = prepare_compression_groups(states, attention_mask, group_size=group_size, tail=tail)
        keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)

        k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k = apply_rotary_pos_emb(
            k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)

        if cache is not None:
            k = cache.update_compressed_states(
                k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
            )

        attn_mask_2d = torch.atleast_2d(attention_mask)
        counts = attn_mask_2d[:, -(seq_length + 1) :, None]
        increments = counts.diff(dim=1)
        query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
        sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
        first_group = sequence_starts // group_size
        complete_groups = query_counts // group_size

        candidates = torch.arange(k.shape[1], device=q.device)
        offsets = torch.arange(group_size, device=q.device)
        group_budget = self.token_budget // group_size
        k_t = k.transpose(-1, -2).float().unsqueeze(1)
        denom = math.sqrt(self.index_head_dim)

        topk_chunks = []
        for start in range(0, seq_length, chunk_size):
            end = min(start + chunk_size, seq_length)
            scores = torch.matmul(q[:, start:end].float(), k_t)
            scores = scores.relu().sum(dim=-2) / denom
            invalid = (candidates < first_group[:, start:end]) | (candidates >= complete_groups[:, start:end])
            scores = scores.masked_fill(invalid, float("-inf"))
            selected_groups = select_topk_indices(scores, group_budget)
            indices = (selected_groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
            if indices.shape[-1] < self.token_budget:
                indices = F.pad(indices, (0, self.token_budget - indices.shape[-1]), value=-1)
            tail_ranks = complete_groups[:, start:end] * group_size + offsets[:-1]
            indices = torch.cat(
                (indices, tail_ranks.masked_fill(tail_ranks >= query_counts[:, start:end], -1)), dim=-1
            )
            kv_idx = (
                torch.searchsorted(attn_mask_2d, indices.flatten(1), right=True, out_int32=True).reshape_as(
                    indices
                )
                - 1
                + attn_mask_2d[0, 0]
            )
            topk_chunks.append(kv_idx)
        return topk_chunks[0] if len(topk_chunks) == 1 else torch.cat(topk_chunks, dim=1)


def _chunked_qsa_attention_forward(
    self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs
):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    topk_indices = self.indexer(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        cache=cache,
        **kwargs,
    )

    attn_output = chunked_qsa_gather_attention(
        query_states,
        key_states,
        value_states,
        topk_indices,
        scaling=self.scaling,
        q_chunk_size=getattr(self, "_qsa_query_chunk_size", 512),
        dropout=0.0 if not self.training else self.attention_dropout,
        training=self.training,
        enforce_causal=True,
        checkpoint_chunks=True,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def patch_chunked_qsa(model, *, q_chunk_size=512, indexer_chunk_size=2048):
    """Patch Qwen4MoeTextAttention and Qwen4MoeTextQSAIndexer in-place for O(S*K) chunked sparse QSA."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextAttention,
        Qwen4MoeTextQSAIndexer,
    )

    if q_chunk_size < 1 or indexer_chunk_size < 1:
        raise ValueError("Chunk sizes must be positive")
    for module in model.modules():
        if isinstance(module, Qwen4MoeTextQSAIndexer):
            module._qsa_indexer_chunk_size = indexer_chunk_size
            module._chunked_qsa_patched = True
            module.forward = MethodType(_chunked_indexer_forward, module)
        elif isinstance(module, Qwen4MoeTextAttention):
            module._qsa_query_chunk_size = q_chunk_size
            module._chunked_qsa_patched = True
            module.forward = MethodType(_chunked_qsa_attention_forward, module)
    return model


def _ceildiv(n, d):
    return (n + d - 1) // d


def dequantize_blockwise(weight, scale_inv, dtype=torch.bfloat16, block_size=128):
    """Reconstruct one [out,in] matrix, including partial edge blocks."""
    if scale_inv is None:
        return weight.to(dtype)
    rows, cols = weight.shape
    expected = (_ceildiv(rows, block_size), _ceildiv(cols, block_size))
    if scale_inv.shape != expected:
        raise ValueError(f"Expected block scales {expected}, got {tuple(scale_inv.shape)}")
    if rows % block_size == 0 and cols % block_size == 0:
        blocks = weight.float().reshape(expected[0], block_size, expected[1], block_size)
        return (blocks * scale_inv.float()[:, None, :, None]).reshape_as(weight).to(dtype)
    scales = scale_inv.float().repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)
    return (weight.float() * scales[:rows, :cols]).to(dtype)


def _expert_weights(gate_up, down, gate_up_scale, down_scale, expert, block, dtype):
    gu = gate_up[expert]
    gs = gate_up_scale[expert] if gate_up_scale is not None else None
    ds = down_scale[expert] if down_scale is not None else None
    intermediate = gu.shape[0] // 2
    # Gate and up are quantized separately on disk. A partial gate block must never
    # share the first up-projection scale, even when testing a very small expert.
    if gs is not None and intermediate % block:
        gu = torch.cat([
            dequantize_blockwise(w, s, dtype, block)
            for w, s in zip(gu.chunk(2), gs.chunk(2))
        ])
    else:
        gu = dequantize_blockwise(gu, gs, dtype, block)
    return gu, dequantize_blockwise(down[expert], ds, dtype, block)


def _routed_swiglu(x, probability, gu, down):
    gate, up = F.linear(x, gu).chunk(2, dim=-1)
    y = F.linear(F.silu(gate) * up, down)
    return (y * probability.unsqueeze(-1)).to(x.dtype)


def _assignments(order, counts, top_k):
    offset = 0
    for expert, count in enumerate(counts):
        if count:
            slots = order[offset:offset + count]
            yield expert, slots, slots // top_k
            offset += count


class FrozenFP8ExpertsFunction(torch.autograd.Function):
    """Reconstruct at most one selected expert at once on CPU or CUDA.

    Backward replays its BF16 operations with gradients only on selected rows
    and probabilities. PyTorch supplies the exact local SwiGLU/cast derivatives.
    """

    @staticmethod
    def forward(ctx, x, indices, probabilities, gate_up, down, gate_up_scale, down_scale, block):
        if x.ndim != 2 or indices.ndim != 2 or indices.shape != probabilities.shape or indices.shape[0] != x.shape[0]:
            raise ValueError("Expected expert inputs [tokens,D] and routing tensors [tokens,K]")
        n_experts = gate_up.shape[0]
        flat = indices.flatten().long()
        counts = torch.bincount(flat, minlength=n_experts).tolist()
        if len(counts) > n_experts + 1:
            raise ValueError("Selected expert outside the bank")
        # Qwen accepts the sentinel n_experts and contributes zero for that route.
        ctx.counts = counts[:n_experts]
        ctx.block = block
        ctx.amp_enabled = torch.is_autocast_enabled(x.device.type)
        ctx.amp_dtype = torch.get_autocast_dtype(x.device.type)
        order = flat.argsort(stable=True)
        ctx.save_for_backward(x, order, probabilities, gate_up, down, gate_up_scale, down_scale)
        output = torch.zeros_like(x)
        for expert, slots, rows in _assignments(order, ctx.counts, indices.shape[1]):
            gu, dw = _expert_weights(gate_up, down, gate_up_scale, down_scale, expert, block, x.dtype)
            y = _routed_swiglu(x[rows], probabilities.flatten()[slots], gu, dw)
            output.index_add_(0, rows, y)
            del gu, dw
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, order, probs, gate_up, down, gs, ds = ctx.saved_tensors
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dp = torch.zeros_like(probs, memory_format=torch.contiguous_format) if ctx.needs_input_grad[2] else None
        for expert, slots, rows in _assignments(order, ctx.counts, probs.shape[1]):
            gu, dw = _expert_weights(gate_up, down, gs, ds, expert, ctx.block, x.dtype)
            with torch.enable_grad(), torch.autocast(x.device.type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled):
                local_x = x[rows].detach().requires_grad_()
                local_p = probs.flatten()[slots].detach().requires_grad_()
                y = _routed_swiglu(local_x, local_p, gu.detach(), dw.detach())
                gx, gp = torch.autograd.grad(y, (local_x, local_p), grad_output[rows])
            if dx is not None:
                dx.index_add_(0, rows, gx)
            if dp is not None:
                dp.view(-1).index_copy_(0, slots, gp)
            del gu, dw
        return dx, None, dp, None, None, None, None, None


class FrozenFP8ExpertBank(nn.Module):
    def __init__(self, gate_up_proj, down_proj, gate_up_scale_inv=None, down_scale_inv=None, *, block_size=128):
        super().__init__()
        self.block_size = block_size
        for name, value in (("gate_up_proj", gate_up_proj), ("down_proj", down_proj),
                            ("gate_up_scale_inv", gate_up_scale_inv), ("down_scale_inv", down_scale_inv)):
            self.register_buffer(name, value.detach() if value is not None else None)

    @classmethod
    def empty(cls, experts, hidden, intermediate, *, device, block_size=128):
        fp8 = torch.float8_e4m3fn
        hi, mid = _ceildiv(hidden, block_size), _ceildiv(intermediate, block_size)
        return cls(
            torch.empty(experts, 2 * intermediate, hidden, device=device, dtype=fp8),
            torch.empty(experts, hidden, intermediate, device=device, dtype=fp8),
            torch.empty(experts, 2 * mid, hi, device=device, dtype=torch.float32),
            torch.empty(experts, hi, mid, device=device, dtype=torch.float32),
            block_size=block_size,
        )

    def _apply(self, fn, recurse=True):
        # A parent model.to(dtype=...) must preserve FP8 storage and FP32 scales.
        for name, buf in self.named_buffers(recurse=False):
            device = fn(buf.new_empty(0)).device
            self._buffers[name] = buf.to(device=device)
        return self

    def load_piece(self, expert, projection, kind, value):
        if not 0 <= expert < self.gate_up_proj.shape[0]:
            raise ValueError(f"Expert index {expert} outside bank")
        is_scale = kind == "weight_scale_inv"
        if projection == "down_proj":
            dest = (self.down_scale_inv if is_scale else self.down_proj)[expert]
        else:
            dest = (self.gate_up_scale_inv if is_scale else self.gate_up_proj)[expert]
            dest = dest.chunk(2, dim=0)[int(projection == "up_proj")]
        if dest.shape != value.shape or (not is_scale and value.dtype != dest.dtype):
            raise ValueError(f"Invalid {projection}.{kind} shape or dtype for expert {expert}")
        dest.copy_(value)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return FrozenFP8ExpertsFunction.apply(
            hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj,
            self.gate_up_scale_inv, self.down_scale_inv, self.block_size,
        )


def windowed_gdn_forward(gdn, hidden_states, attention_mask=None, *, window_size=256,
                         initial_state=None, conv_state=None, return_state=False, checkpoint_windows=True,
                         chunk_fn=None):
    """Differentiable Qwen4 GDN for one document per row, with both boundary states attached."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule

    active_chunk_fn = torch_chunk_gated_delta_rule if chunk_fn is None else chunk_fn
    batch, length, _ = hidden_states.shape
    if window_size < 1 or length == 0:
        raise ValueError("GDN requires a positive window size and a nonempty sequence")
    if attention_mask is not None:
        hidden_states = (hidden_states * attention_mask.unsqueeze(-1)).to(hidden_states.dtype)
    kernel = gdn.conv1d.weight
    tail_len = kernel.shape[-1] - 1
    if conv_state is None:
        conv_state = hidden_states.new_zeros(batch, kernel.shape[0], tail_len)
    if initial_state is None:
        initial_state = hidden_states.new_zeros(
            batch, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim, dtype=torch.float32,
        )
    matrix = initial_state.float()

    def scan_window(x, matrix, tail):
        b, n, _ = x.shape
        qkv = gdn.in_proj_qkv(x).transpose(1, 2)
        history = torch.cat((tail, qkv), dim=-1)
        filtered = F.conv1d(history.to(kernel.dtype), kernel, gdn.conv1d.bias, groups=kernel.shape[0])
        q, k, v = F.silu(filtered).transpose(1, 2).split([gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
        q = q.reshape(b, n, -1, gdn.head_k_dim)
        k = k.reshape_as(q)
        v = v.reshape(b, n, -1, gdn.head_v_dim)
        beta = gdn.in_proj_b(x).sigmoid()
        decay = -gdn.A_log.float().exp() * F.softplus(gdn.in_proj_a(x).float() + gdn.dt_bias)
        # The released torch chunk rule keeps one terminal matrix per internal chunk.
        # Disable mixed precision for its FP32 triangular solve and matrix updates.
        with torch.autocast(device_type=x.device.type, enabled=False):
            out, terminal = _call_chunk_gated_delta_rule(
                active_chunk_fn,
                q,
                k,
                v,
                g=decay,
                beta=beta,
                initial_state=matrix,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                default_fn=torch_chunk_gated_delta_rule,
            )
        z = gdn.in_proj_z(x).reshape(-1, gdn.head_v_dim)
        out = gdn.norm(out.reshape_as(z), z).reshape(b, n, -1)
        # clone releases the full window's storage while preserving the tail's gradient.
        next_tail = history.narrow(-1, history.shape[-1] - tail_len, tail_len).clone()
        return gdn.out_proj(out), terminal.float(), next_tail

    outputs = []
    for x in hidden_states.split(window_size, dim=1):
        if checkpoint_windows and torch.is_grad_enabled():
            y, matrix, conv_state = checkpoint(scan_window, x, matrix, conv_state, use_reentrant=False)
        else:
            y, matrix, conv_state = scan_window(x, matrix, conv_state)
        outputs.append(y)
    y = torch.cat(outputs, dim=1)
    return (y, matrix, conv_state) if return_state else y


class OffloadedFP8Embedding(nn.Module):
    """Qwen's host-resident Engram. Only the gathered rows cross to the compute device."""

    def __init__(self, rows, width, device, dtype):
        super().__init__()
        self.num_embeddings = rows
        self.embedding_dim = width
        self.compute_device = torch.device(device)
        self.output_dtype = dtype
        self.register_buffer("weight", torch.empty(rows, width, device="cpu", dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.empty(1, device="cpu", dtype=torch.float32))

    def _apply(self, fn, recurse=True):
        marker = fn(torch.empty(0, device=self.compute_device, dtype=self.output_dtype))
        self.compute_device, self.output_dtype = marker.device, marker.dtype
        return self

    def forward(self, ids):
        raw = self.weight.view(torch.uint8).index_select(0, ids.reshape(-1).cpu())
        rows = raw.to(self.compute_device).view(self.weight.dtype).float()
        return (rows * self.weight_scale.to(rows.device)).to(self.output_dtype).reshape(*ids.shape, -1)


_EXPERT = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)")
_TABLE = re.compile(r"layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight")


def load_qwen4_fp8(model_id_or_path=FP8_MODEL, *, revision=None, device="cuda",
                   anchor_trimmed=False, core_start=12, dtype=torch.bfloat16, local_files_only=False):
    """Stream the official text tensors into final storage and return a frozen HF causal LM.

    A trimmed model starts at the physical core_start layer and accepts saved Prelude anchors
    through LoopedQwen4MoeWrapper.forward_from_anchors. Remote downloads are shard-selective.
    """
    from huggingface_hub import hf_hub_download
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding

    local = Path(model_id_or_path).is_dir()
    checkpoint_id = str(model_id_or_path)
    if not local and checkpoint_id == FP8_MODEL and revision is None:
        revision = FP8_REVISION

    def resolve(filename):
        if local:
            return Path(model_id_or_path) / filename
        return Path(hf_hub_download(str(model_id_or_path), filename, revision=revision, local_files_only=local_files_only))

    config_path = resolve("config.json")
    # Pin all subsequent shard downloads to the snapshot containing this config.
    # This also identifies a Hugging Face snapshot supplied as a local directory.
    snapshot = config_path.parent
    if snapshot.parent.name == "snapshots" and re.fullmatch(r"[a-f0-9]{40}", snapshot.name):
        revision = snapshot.name
        if snapshot.parent.parent.name.startswith("models--"):
            checkpoint_id = snapshot.parent.parent.name.removeprefix("models--").replace("--", "/")
    raw = json.loads(config_path.read_text())
    quant = raw.get("quantization_config", {})
    block_shape = quant.get("weight_block_size", [128, 128])
    if quant.get("quant_method") != "fp8" or len(block_shape) != 2 or block_shape[0] != block_shape[1]:
        raise ValueError("Expected a square blockwise FP8 checkpoint")
    config = Qwen4MoeTextConfig.from_dict(raw.get("text_config", raw))
    config._attn_implementation = "sdpa"
    config._name_or_path = checkpoint_id
    config._commit_hash = revision or ""
    first = core_start if anchor_trimmed else 0
    if not 0 <= first < config.num_hidden_layers:
        raise ValueError("core_start outside checkpoint layers")
    if config.hidden_act != "silu":
        raise ValueError("The frozen expert bank expects SwiGLU")
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    trunk = model.model
    trunk.rotary_emb = Qwen4MoeTextRotaryEmbedding(config).to(device)
    if anchor_trimmed:
        trunk.embed_tokens = None
        for i in range(first):
            trunk.layers[i] = None
    tables = {}
    for i in range(first, config.num_hidden_layers):
        layer = trunk.layers[i]
        layer.mlp.experts = FrozenFP8ExpertBank.empty(
            config.num_experts, config.hidden_size, config.moe_intermediate_size,
            device=device, block_size=block_shape[0],
        )
        if layer.ple is not None:
            ng = layer.ple.ple_embedding
            embedding = ng.ngram_embedding
            tables[i] = OffloadedFP8Embedding(embedding.num_embeddings, embedding.embedding_dim, device, dtype)
            ng.ngram_embedding = tables[i]

    weight_map = json.loads(resolve("model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    table_parts = defaultdict(list)
    for key, shard in weight_map.items():
        if key == "lm_head.weight":
            sub = key
        elif key.startswith("model.language_model."):
            sub = key.removeprefix("model.language_model.")
        else:
            continue
        if anchor_trimmed and (sub.startswith("embed_tokens.") or
                               (sub.startswith("layers.") and int(sub.split(".")[1]) < first)):
            continue
        match = _TABLE.fullmatch(sub)
        if match:
            table_parts[int(match[1])].append((int(match[2]), shard, key))
        else:
            shards[shard].append((key, sub))

    expert_pieces = defaultdict(int)
    table_scales = set()
    for shard, keys in shards.items():
        with safe_open(resolve(shard), framework="pt", device="cpu") as reader:
            for key, sub in keys:
                tensor = reader.get_tensor(key)
                match = _EXPERT.fullmatch(sub)
                if match:
                    layer_id, expert_id = int(match[1]), int(match[2])
                    trunk.layers[layer_id].mlp.experts.load_piece(expert_id, match[3], match[4], tensor)
                    expert_pieces[layer_id] += 1
                elif sub.endswith("ngram_embedding.weight_scale"):
                    layer_id = int(sub.split(".")[1])
                    tables[layer_id].weight_scale.copy_(tensor.reshape(1))
                    table_scales.add(layer_id)
                else:
                    parent, name = sub.rsplit(".", 1)
                    module = (model if sub == "lm_head.weight" else trunk).get_submodule(parent)
                    old = getattr(module, name)
                    if old.shape != tensor.shape:
                        raise ValueError(f"{key} shape {tensor.shape} differs from {old.shape}")
                    target_dtype = dtype if tensor.is_floating_point() else tensor.dtype
                    if name in ("A_log", "dt_bias") and tensor.dtype == torch.float32:
                        target_dtype = torch.float32
                    tensor = tensor.to(device=device, dtype=target_dtype)
                    setattr(module, name, nn.Parameter(tensor, requires_grad=False) if isinstance(old, nn.Parameter) else tensor)
    for i in range(first, config.num_hidden_layers):
        if expert_pieces[i] != 6 * config.num_experts:
            raise ValueError(f"Incomplete FP8 expert bank at layer {i}")
    for layer_id, table in tables.items():
        offset = 0
        parts = sorted(table_parts[layer_id])
        if layer_id not in table_scales or [n for n, _, _ in parts] != list(range(config.split_ngram_parts)):
            raise ValueError(f"Incomplete Engram shards or scale at layer {layer_id}")
        for _, shard, key in parts:
            with safe_open(resolve(shard), framework="pt", device="cpu") as reader:
                part = reader.get_tensor(key)
                if part.dtype != table.weight.dtype or part.shape[1:] != (table.embedding_dim,):
                    raise ValueError(f"Invalid FP8 Engram shard {key}")
                rows = part.shape[0]
                table.weight.narrow(0, offset, rows).copy_(part)
                offset += rows
        if offset != table.num_embeddings:
            raise ValueError(f"Engram table at layer {layer_id} contains {offset} rows")
    missing = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if missing:
        raise ValueError(f"Missing text tensors: {missing[:10]}")
    patch_chunked_qsa(model)
    return model.requires_grad_(False).eval()
