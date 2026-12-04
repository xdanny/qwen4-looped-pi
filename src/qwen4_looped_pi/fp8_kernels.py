"""Frozen Qwen4 expert storage, bounded backward replay and GDN time windows."""

import json
import re
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import FP8_MODEL, FP8_REVISION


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
                         initial_state=None, conv_state=None, return_state=False, checkpoint_windows=True):
    """Differentiable Qwen4 GDN for one document per row, with both boundary states attached."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule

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
            out, terminal = torch_chunk_gated_delta_rule(
                q, k, v, g=decay, beta=beta, initial_state=matrix, output_final_state=True,
                use_qk_l2norm_in_kernel=True,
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
    return model.requires_grad_(False).eval()
