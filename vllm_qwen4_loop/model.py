"""Fixed-profile Qwen4 model for the NVIDIA Qwen4 vLLM build."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import torch
from torch import nn

from . import ARCH
from .layers import (PACKED, TAPS, HCCrossPassMixer, HCWorkspaceEntry, SlicedLoRALinear, digest,
                     fold_bridge, fold_site, load_checkpoint, loop_cd_hidden, packed_slices,
                     read_profile, sites, visits)


def module_view(source):
    """A distinct module shell with the physical module's immutable storage."""
    view = copy.copy(source)
    for field in ("_modules", "_parameters", "_buffers"):
        setattr(view, field, getattr(source, field).copy())
    return view


def _loaded_aliases(model, loaded, before):
    """Keep the native strict loader's accounting when a projection gains a .base parent."""
    known = {id(param) for name, param in before if name in loaded}
    return loaded | {name for name, param in model.named_parameters() if id(param) in known}


def cache_slots(layer):
    if layer.layer_type == "linear_attention":
        return [(layer.linear_attn, "prefix")]
    attn = layer.self_attn
    return [(attn, "layer_name"), (attn.indexer.raw_key_cache, "prefix"),
            (attn.indexer.compressed_key_cache, "prefix")]


def move_cache_slots(layer, context, old, new):
    """Keep weight-loader names physical and make every Coda cache ID logical."""
    for module, attr in cache_slots(layer):
        key = getattr(module, attr)
        target = new + key[len(old):]
        if not key.startswith(old + ".") or context.get(key) is not module or target in context:
            raise RuntimeError(f"Unexpected vLLM cache registration {key!r} -> {target!r}")
        context[target] = context.pop(key)
        setattr(module, attr, target)
    if layer.layer_type != "linear_attention":
        layer.self_attn.indexer.prefix = new + ".self_attn.indexer"


def share_attention_weights(dst, src, *, linear):
    """Alias whole weight-owning leaves, including their post-load quantization state."""
    if linear:
        for name in ("in_proj_qkvz", "in_proj_ba", "out_proj", "conv1d", "norm", "dt_bias", "A_log"):
            setattr(dst, name, getattr(src, name))
    else:
        if dst.fuse_indexer_projection != src.fuse_indexer_projection:
            raise RuntimeError("Physical and logical QSA projection layouts differ")
        for name in ("qkv_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            setattr(dst, name, getattr(src, name))
        for name in ("q_layernorm", "k_layernorm", "rotary_emb", "index_qk_proj"):
            if hasattr(src.indexer, name):
                setattr(dst.indexer, name, getattr(src.indexer, name))
        for name, value in src.named_buffers(recurse=False):
            if "scale" in name:
                setattr(dst, name, value)
        for name, value in src.named_parameters(recurse=False):
            setattr(dst, name, value)


def _new_attention(native, physical, config, trunk, physical_id, prefix):
    view = module_view(physical)
    if view.layer_type == "linear_attention":
        attn = native.QwenGatedDeltaNetAttention(
            trunk.config, vllm_config=config, prefix=prefix + ".linear_attn",
            gqa_interleaved_layout=False, reduce_results=True, overlap_ba_proj=True)
        share_attention_weights(attn, physical.linear_attn, linear=True)
        view.linear_attn = attn
    else:
        attn = native.Qwen4ExpQSAAttention(
            vllm_config=config, config=trunk.config, layer_id=physical_id,
            topk_indices_buffer=trunk.topk_indices_buffer, quant_config=config.quant_config,
            prefix=prefix + ".self_attn", reduce_results=True)
        share_attention_weights(attn, physical.self_attn, linear=False)
        view.self_attn = attn
    return view


def new_core_visit(native, physical, config, trunk, physical_id, prefix):
    """Construct with physical quantization rules, then register logical cache names."""
    context = config.compilation_config.static_forward_context
    old = prefix.rsplit(".layers.", 1)[0] + f".layers.{physical_id}"
    saved = {getattr(owner, attr): owner for owner, attr in cache_slots(physical)}
    if any(context.get(k) is not owner for k, owner in saved.items()):
        raise RuntimeError(f"Missing native cache owner for {old}")
    for key in saved:
        del context[key]
    try:
        view = _new_attention(native, physical, config, trunk, physical_id, old)
        move_cache_slots(view, context, old, prefix)
    finally:
        context.update(saved)
    return view


def adapt_projections(layer, pairs):
    """Install projected deltas on the actual native projection entry points."""
    remaining = dict(pairs)
    replacements = []
    for path, parts in PACKED.items():
        parent_path, leaf = path.rsplit(".", 1)
        if not any(f"{parent_path}.{name}" in remaining for name, _ in parts):
            continue
        parent = layer.get_submodule(parent_path)
        base = getattr(parent, leaf)
        boundaries = packed_slices(path, base.output_size)
        slices = []
        for name, (lo, hi) in boundaries.items():
            pair = remaining.pop(f"{parent_path}.{name}", None)
            if pair is not None:
                slices.append((lo, hi, pair))
        wrapper = SlicedLoRALinear(base, slices)
        setattr(parent, leaf, wrapper)
        replacements.append((parent, leaf, base, wrapper))
    for path, pair in remaining.items():
        parent_path, leaf = path.rsplit(".", 1)
        parent = layer.get_submodule(parent_path)
        base = getattr(parent, leaf)
        wrapper = SlicedLoRALinear(base, [(0, pair[1].shape[0], pair)])
        setattr(parent, leaf, wrapper)
        replacements.append((parent, leaf, base, wrapper))
    return replacements


class Execution(nn.Module):
    def __init__(self, native, config, trunk, raw, policy):
        super().__init__()
        self.policy = policy
        self.order = visits(policy.num_passes)
        self.layers = nn.ModuleList()
        self.entries, self.mixers = nn.ModuleDict(), nn.ModuleDict()
        self.replacements = []
        device = trunk.layers[12].linear_attn.A_log.device
        context = config.compilation_config.static_forward_context
        moe_registry = config.compilation_config.static_all_moe_layers
        original_moe_order = list(moe_registry)
        root = trunk.layers[12].linear_attn.prefix.rsplit(".layers.", 1)[0]
        if policy.num_passes > 1:
            for v, i, _ in self.order:
                if i >= 28:
                    move_cache_slots(trunk.layers[i], context, f"{root}.layers.{i}", f"{root}.layers.{v}")
        # Build every repeat before installing any pass-specific projection.
        for v, i, p in self.order:
            physical = trunk.layers[i]
            if 12 <= i < 28 and p > 1:
                view = new_core_visit(native, physical, config, trunk, i, f"{root}.layers.{v}")
            else:
                view = module_view(physical)
            self.layers.append(view)

        for v, i, p in self.order:
            view = self.layers[v]
            pairs = {}
            for site in sites(i):
                pair = fold_site(raw, i, site, p, policy)
                if pair is not None and torch.count_nonzero(pair[1]).item():
                    pairs[site] = tuple(t.to(device) for t in pair)
            if not pairs:
                continue
            if any(k.startswith("mlp.") for k in pairs):
                moe = module_view(view.mlp)
                if not getattr(moe, "defer_shared_add", False) or moe.shared_expert is None:
                    raise RuntimeError("Loop router/shared adapters require the native TP=1 separate shared expert")
                moe.shared_expert = module_view(moe.shared_expert)
                view.mlp = moe
            self.replacements.extend(adapt_projections(view, pairs))
            if "linear_attn.out_proj" in pairs:
                view.linear_attn._fused_gdn_gated_rms_norm = None
            if any(k.startswith("mlp.") for k in pairs):
                # The native runner computes routing internally. A visit must own
                # its gate and dispatch name while sharing the packed routed bank.
                src = trunk.layers[i].mlp.experts
                moe.experts = type(src)(
                    layer_name=f"{root}.loop_moe.layers.{v}.experts",
                    moe_config=src.moe_config, router=src.router, routed_experts=src.routed_experts,
                    gate=moe.gate, enable_dbo=src.enable_dbo,
                    routed_input_transform=src.routed_input_transform,
                    routed_output_transform=src.routed_output_transform,
                    routed_scaling_factor=src.routed_scaling_factor, routed_scale_mode=src.routed_scale_mode)
        if policy.num_passes > 1:
            # Native builds without explicit op layer names consume this list
            # once per call. Repeated visits without deltas still consume an entry.
            physical_ops = [layer.mlp.experts.layer_name for layer in trunk.layers]
            start = original_moe_order.index(physical_ops[0])
            end = start + len(physical_ops)
            if original_moe_order[start:end] != physical_ops:
                raise RuntimeError("The native MoE registration order differs from the physical decoder")
            moe_registry[:] = (original_moe_order[:start] + [layer.mlp.experts.layer_name for layer in self.layers]
                               + original_moe_order[end:])
        for p in range(2, policy.num_passes + 1):
            self.entries[str(p)] = HCWorkspaceEntry(
                fold_bridge(raw, "entry", p, policy.num_passes), policy.carry_suppressed).to(device)
            for i in TAPS:
                self.mixers[f"{p}_{i}"] = HCCrossPassMixer(
                    fold_bridge(raw, f"mixers.{i}", p, policy.num_passes), policy.carry_suppressed).to(device)

    def forward(self, trunk, input_ids, positions, inputs_embeds, query_start_loc, ngram_context):
        x = trunk.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        x = torch.cat([x] * trunk.config.hc_count, -1)
        bo = inj = last = None
        taps, previous = {}, {}
        anchor = first = previous_exit = None
        T = self.policy.num_passes
        for v, i, p in self.order:
            layer = self.layers[v]
            if i == 0:
                trunk._start_layer_ple_prefetch(self.layers[1], input_ids, query_start_loc, ngram_context)
            if T > 1 and (i == 12 or i in TAPS or i == 28):
                x = last.mlp_hyper_connection.combine(x, bo, inj)
                bo = inj = None
                if i == 12:
                    if p == 1:
                        anchor = x.clone()
                    else:
                        previous_exit = x
                        if p == 2:
                            first = x.clone()
                        previous, taps = taps, {}
                        x = self.entries[str(p)](anchor, x)
                elif i in TAPS:
                    if p < T:
                        taps[i] = x.clone()
                    if p > 1:
                        x = self.mixers[f"{p}_{i}"](x, previous[i])
                else:
                    ref = first if self.policy.loop_cd_ref == "first" else previous_exit
                    x = loop_cd_hidden(x, ref, self.policy.loop_cd_omega, self.policy.loop_cd_rms_match)
            x, bo, inj = layer(hidden_states=x, prev_block_output=bo, prev_injection=inj,
                               positions=positions, input_ids=input_ids, query_start_loc=query_start_loc,
                               ngram_context=ngram_context)
            last = layer
        _, hidden, _ = trunk.hyper_connection_mixer.combine_and_mix(x, bo, inj)
        return hidden


def _model_class():
    from vllm.config import set_current_vllm_config
    from vllm.models.qwen4_exp.nvidia import model as native

    @native.MULTIMODAL_REGISTRY.register_processor(
        native.Qwen3VLMultiModalProcessor, info=native.Qwen4ExpProcessingInfo,
        dummy_inputs=native.Qwen3VLDummyInputsBuilder)
    class LoopedQwen4MoeForConditionalGeneration(native.Qwen4ExpForConditionalGeneration):
        def __init__(self, *, vllm_config, prefix="model"):
            profile = os.environ.get("QWEN4_LOOP_PROFILE")
            if not profile:
                raise ValueError("Set QWEN4_LOOP_PROFILE to a profile.json file")
            self._profile_path = Path(profile)
            self._manifest, self._policy = read_profile(profile)
            stamp = getattr(vllm_config, "additional_config", {}).get("qwen4_loop_profile_sha256")
            if stamp and digest(profile) != stamp:
                raise ValueError("QWEN4_LOOP_PROFILE changed between engine configuration and worker startup")
            if vllm_config.cache_config.cache_dtype == "nvfp4":
                raise ValueError("The native NVFP4 KV kernel gates on the stock architecture. Use BF16 KV.")
            if not self._policy.stock:
                parallel = vllm_config.parallel_config
                if (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
                        parallel.data_parallel_size) != (1, 1, 1) or parallel.enable_eplb:
                    raise ValueError("The looped Qwen4 backend requires TP=PP=DP=1 and static expert placement")
                if vllm_config.speculative_config is not None or not vllm_config.model_config.multimodal_config.language_model_only:
                    raise ValueError("Select --language-model-only and ordinary autoregressive decoding")
                if vllm_config.model_config.tokenizer_mode != "qwen4":
                    raise RuntimeError("The loop model requires the native qwen4 renderer")
                cfg = vllm_config.model_config.hf_text_config
                if (cfg.hidden_size, cfg.hc_count, cfg.num_hidden_layers) != (2048, 4, 40):
                    raise ValueError("Expected the Qwen4-35B-A3B text trunk")
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            self._engine_config = vllm_config
            self.execution = None

        def load_weights(self, weights):
            if self._policy.stock:
                return super().load_weights(weights)
            if self.execution is not None:
                # Restore physical projection names for the native checkpoint loader.
                for parent, key, base, wrapper in self.execution.replacements:
                    setattr(parent, key, base)
                try:
                    loaded = super().load_weights(weights)
                    before = list(self.named_parameters())
                finally:
                    for parent, key, base, wrapper in self.execution.replacements:
                        setattr(parent, key, wrapper)
                return _loaded_aliases(self, loaded, before)
            raw, _ = load_checkpoint(self._profile_path, self._manifest, self._policy)
            loaded = super().load_weights(weights)
            before = list(self.named_parameters())
            trunk = self.language_model.model
            with set_current_vllm_config(self._engine_config), trunk.layers[12].linear_attn.A_log.device:
                self.execution = Execution(native, self._engine_config, trunk, raw, self._policy)
            return _loaded_aliases(self, loaded, before)

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            if self._policy.stock:
                return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
            if self.execution is None:
                raise RuntimeError("The native checkpoint must finish loading before loop inference")
            return self.execution(self.language_model.model, input_ids, positions, inputs_embeds,
                                  kwargs.get("query_start_loc"), kwargs.get("ngram_context"))

    return LoopedQwen4MoeForConditionalGeneration


def __getattr__(name):
    if name == ARCH:
        cls = _model_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
