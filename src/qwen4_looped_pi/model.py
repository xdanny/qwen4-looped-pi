"""Recurrent-depth execution of the stock four-stream Qwen4 text decoder."""

import copy
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from safetensors.torch import load, save_file
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.modeling_utils import slice_logits_to_keep
from transformers.utils import ModelOutput

from .config import (
    BASE_MODEL, BASE_REVISION, FP8_MODEL, FP8_REVISION, GDN_PROJECTIONS, MLP_SITES,
    QSA_PROJECTIONS, LoopedQwen4Config, ProfileManifest,
)
from .fp8_kernels import fla_chunk_gdn_available, windowed_gdn_forward
from .loop_modules import HCCrossPassMixer, HCWorkspaceEntry, HorizonLoRA, PiLoRA, apply_loop_cd_hidden


_POLICY_FIELDS = ("num_passes", "pi_enabled", "loop_cd_omega", "loop_cd_ref", "loop_cd_rms_match", "carry_suppressed")


@dataclass(frozen=True)
class PreludeAnchors:
    hidden_states: torch.Tensor
    attention_mask: torch.Tensor | dict | None
    position_ids: torch.Tensor


@dataclass
class LoopedQwen4Output(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    cache: object | None = None
    core_exits: tuple[torch.Tensor, ...] | None = None

    @property
    def past_key_values(self):
        return self.cache


class LoopedQwen4Cache:
    """Request-owned native caches. The first cache also owns the Prelude and Coda."""

    def __init__(self, config, policy, owner, versions, factory=DynamicCache):
        self.policy = policy
        self.owner = owner
        self.versions = versions
        self.valid = True
        self.passes = tuple(factory(config=config) for _ in range(policy.num_passes))
        self.tokens_seen = 0

    def get_seq_length(self):
        return self.tokens_seen

    def reorder_cache(self, beam_idx):
        with _cache_write(self):
            for cache in self.passes:
                cache.reorder_cache(beam_idx)
        return self


@contextmanager
def _cache_write(cache):
    try:
        yield
    except BaseException:
        # A decoder failure can leave a subset of the native in-place caches advanced.
        if cache is not None:
            cache.valid = False
        raise


@dataclass(frozen=True)
class _LayerInputs:
    rope: tuple
    indexed_mask: torch.Tensor | None
    conv_mask: torch.Tensor | None
    ple_ids: torch.Tensor | None
    kwargs: dict


def _insert_module(root, path, value):
    parts = path.split(".")
    for part in parts[:-1]:
        if part not in root:
            root[part] = nn.ModuleDict()
        root = root[part]
    root[parts[-1]] = value


def _view(module, replacements):
    """Copy only containers along changed paths. All physical parameters stay shared."""
    layer = copy.copy(module)
    layer._modules = module._modules.copy()
    bound_forward = module.__dict__.get("forward")
    if isinstance(bound_forward, MethodType) and bound_forward.__self__ is module:
        layer.forward = MethodType(bound_forward.__func__, layer)
    children = {}
    for path, replacement in replacements.items():
        name, dot, rest = path.partition(".")
        if dot:
            children.setdefault(name, {})[rest] = replacement
        else:
            layer._modules[name] = replacement
    for name, changes in children.items():
        layer._modules[name] = _view(module._modules[name], changes)
    return layer


class _AdaptedProjection(nn.Module):
    def __init__(self, base, pi, loop, p, total):
        super().__init__()
        self.base, self.pi, self.loop = base, pi, loop
        self.p, self.total = p, total
        self.router = hasattr(base, "top_k") and hasattr(base, "norm_topk_prob")

    def forward(self, x):
        if self.router:
            x = x.reshape(-1, self.base.weight.shape[1])
            base = F.linear(x, self.base.weight)
        else:
            base = self.base(x)
        y = base.float()
        if self.pi is not None:
            y = y + self.pi(x)
        if self.loop is not None:
            delta = self.loop(x, self.p, self.total) if isinstance(self.loop, HorizonLoRA) else self.loop(x)
            y = y + delta
        y = y.to(base.dtype)
        if not self.router:
            return y
        probs, indices = F.softmax(y, dtype=torch.float32, dim=-1).topk(self.base.top_k, dim=-1)
        if self.base.norm_topk_prob:
            probs = probs / probs.sum(dim=-1, keepdim=True)
        return y, probs.to(y.dtype), indices


class _WindowedGDN(nn.Module):
    def __init__(self, gdn, window_size):
        super().__init__()
        self.gdn, self.window_size = gdn, window_size

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if cache is not None or any(kwargs.get(k) is not None for k in ("seq_idx", "cu_seq_lens_q")):
            raise ValueError("Windowed GDN training requires uncached, unpacked documents")
        return windowed_gdn_forward(self.gdn, hidden_states, attention_mask, window_size=self.window_size)


def _digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class LoopedQwen4MoeWrapper(nn.Module):
    def __init__(self, base_model, config=None, *, gradient_checkpointing=True, gdn_window_size=None,
                 base_model_id=None, base_revision=None, renderer_hash="", cache_factory=DynamicCache):
        super().__init__()
        self.base_model = base_model.requires_grad_(False)
        self.loop_config = config if config is not None else LoopedQwen4Config()
        self.gradient_checkpointing = gradient_checkpointing
        self.cache_factory = cache_factory
        for path in ("", "model", "model.language_model", "language_model"):
            try:
                text = base_model.get_submodule(path)
            except AttributeError:
                continue
            if hasattr(text, "layers") and hasattr(text, "hyper_connection_mixer"):
                self._text_path = path
                break
        else:
            raise TypeError("Expected a Qwen4 text backbone or a causal/conditional LM containing one")
        self._anchor_trimmed = text.embed_tokens is None
        c, t = self.loop_config, text.config
        if (c.hidden_size, c.hc_count, c.num_hidden_layers) != (t.hidden_size, t.hc_count, len(text.layers)):
            raise ValueError("Loop configuration and backbone geometry disagree")
        if any(i - 1 >= c.core_start for i in getattr(t, "ple_layer_ids", ())):
            raise ValueError("PLE must be wholly contained in the frozen Prelude")
        outer = getattr(base_model, "config", t)
        name = getattr(outer, "_name_or_path", None) or getattr(t, "_name_or_path", None) or type(text).__name__
        revision = getattr(outer, "_commit_hash", None) or getattr(t, "_commit_hash", None) or ""
        self.base_model_id = base_model_id or name
        self.base_revision = base_revision if base_revision is not None else revision
        self.quantized_checkpoint = self.quantized_checkpoint_revision = None
        if name == FP8_MODEL or self.base_model_id == FP8_MODEL:
            self.quantized_checkpoint = FP8_MODEL
            self.quantized_checkpoint_revision = revision or base_revision
            self.base_model_id = BASE_MODEL
            if base_model_id != BASE_MODEL or base_revision is None:
                self.base_revision = BASE_REVISION if self.quantized_checkpoint_revision == FP8_REVISION else ""
        self.renderer_hash = renderer_hash
        self._cache_owner = object()
        self._zero_versions = {}

        self.loop = nn.Module()
        first_device = next(text.layers[c.core_start].parameters()).device
        if gdn_window_size is None:
            self.gdn_window_size = 4096 if fla_chunk_gdn_available(first_device) else 256
        else:
            if gdn_window_size < 1:
                raise ValueError("gdn_window_size must be positive")
            self.gdn_window_size = int(gdn_window_size)
        self.loop.entry = HCWorkspaceEntry(c.hidden_size, c.hc_count, c.entry_rank).to(device=first_device)
        self.loop.mixers = nn.ModuleDict()
        self.loop.core_lora, self.loop.coda_lora = nn.ModuleDict(), nn.ModuleDict()
        self.pi = nn.Module()
        self.pi.lora = nn.ModuleDict()
        self._sites = {}
        for i in range(c.core_start, c.early_coda_end):
            layer = text.layers[i]
            is_qsa = hasattr(layer, "self_attn")
            group, names = ("self_attn", QSA_PROJECTIONS) if is_qsa else ("linear_attn", GDN_PROJECTIONS)
            self._sites[i] = tuple(f"{group}.{name}" for name in names) + MLP_SITES
            if (i in c.tap_layers or i in c.pi_qsa_layers) and not is_qsa:
                raise ValueError(f"Tap and Pi sites must be QSA layers, got layer {i}")
            if i in c.tap_layers:
                self.loop.mixers[str(i)] = HCCrossPassMixer(c.hidden_size, c.hc_count, c.mixer_rank).to(
                    device=next(layer.parameters()).device
                )
            group = self.loop.core_lora if i < c.core_end else self.loop.coda_lora
            group[str(i)] = nn.ModuleDict()
            if i in c.pi_qsa_layers:
                self.pi.lora[str(i)] = nn.ModuleDict()
            for site in self._sites[i]:
                weight = layer.get_submodule(site).weight
                out_size, in_size = weight.shape
                kind = HorizonLoRA if i < c.core_end else PiLoRA
                factors = kind(in_size, out_size, c.loop_lora_rank, c.loop_lora_alpha)
                _insert_module(group[str(i)], site, factors.to(device=weight.device))
                if i in c.pi_qsa_layers and site.startswith("self_attn."):
                    self.pi.lora[str(i)][site.split(".")[-1]] = PiLoRA(
                        in_size, out_size, c.pi_lora_rank, c.pi_lora_alpha,
                    ).to(device=weight.device)
        self.training = base_model.training
        self.loop.train(self.training)
        self.pi.train(self.training)

    def _versions(self, policy):
        groups = ([self.loop] if policy.num_passes > 1 else []) + ([self.pi] if policy.pi_enabled else [])
        return tuple((id(p), None if p.is_inference() else p._version) for m in groups for p in m.parameters())

    @property
    def text_model(self):
        return self.base_model.get_submodule(self._text_path)

    @property
    def lm_head(self):
        return getattr(self.base_model, "lm_head", None)

    def _policy(self, kwargs):
        values = {name: kwargs.pop(name) for name in _POLICY_FIELDS if name in kwargs}
        return replace(self.loop_config, **{k: v for k, v in values.items() if v is not None})

    def _get_cache(self, kwargs, policy, default):
        cache = kwargs.pop("cache", None)
        old = kwargs.pop("past_key_values", None)
        if cache is not None and old is not None:
            raise ValueError("Pass one cache object")
        cache = cache if cache is not None else old
        use_cache = kwargs.pop("use_cache", None)
        if use_cache is None:
            use_cache = cache is not None or (default and not self.training and getattr(self.text_model.config, "use_cache", True))
        if cache is not None and (not isinstance(cache, LoopedQwen4Cache) or not cache.valid or cache.policy != policy
                                  or cache.owner is not self._cache_owner or not use_cache
                                  or cache.versions != self._versions(policy)):
            raise ValueError("Cache belongs to a different policy or wrapper. Prefill a fresh cache")
        if use_cache and self.training and torch.is_grad_enabled():
            raise ValueError("Disable inference caching for gradient training")
        if use_cache and cache is None:
            cache = LoopedQwen4Cache(self.text_model.config, policy, self._cache_owner,
                                     self._versions(policy), self.cache_factory)
        return cache

    def _layer_inputs(self, embeddings, mask, positions, cache, ple_ids, kwargs, *, from_anchors=False):
        text = self.text_model
        batch, length = embeddings.shape[:2]
        if positions is None:
            start = 0 if cache is None else cache.get_seq_length()
            positions = torch.arange(start, start + length, device=embeddings.device).expand(3, batch, -1)
        elif positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(3, -1, -1)
        elif positions.shape[0] == 4:
            positions = positions[1:]
        elif positions.shape[0] == 1:
            positions = positions.expand(3, -1, -1)
        if isinstance(mask, dict):
            indexed, conv = mask["indexed_attention"], mask.get("linear_attention")
        else:
            native = None if cache is None else cache.passes[0]
            start = self.loop_config.core_start if from_anchors else 0
            mask_layer = next(i for i, t in enumerate(text.config.layer_types) if i >= start and t != "linear_attention")
            indexed = create_compression_mask(text.config, embeddings, mask, native, layer_idx=mask_layer, **kwargs)
            conv = create_recurrent_attention_mask(text.config, embeddings, mask, native)
        if ple_ids is not None and conv is not None:
            eos = text.config.eos_token_id
            ple_ids = torch.where(conv.bool(), ple_ids, eos[0] if isinstance(eos, list) else eos)
        return positions, _LayerInputs(text.rotary_emb(embeddings, positions), indexed, conv, ple_ids, kwargs)

    @torch.no_grad()
    def _prelude(self, input_ids, mask, positions, embeds, ple_ids, cache, kwargs):
        text = self.text_model
        if text.embed_tokens is None:
            raise ValueError("This checkpoint is anchor-trimmed. Supply saved Prelude anchors")
        if (input_ids is None) == (embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if embeds is None:
            embeds = text.embed_tokens(input_ids)
        if getattr(text.config, "ple_layer_ids", ()) and ple_ids is None:
            ple_ids = input_ids if input_ids is not None else text.reverse_embedding(embeds)
        positions, context = self._layer_inputs(embeds, mask, positions, cache, ple_ids, kwargs)
        h = embeds.repeat(1, 1, self.loop_config.hc_count)
        native = cache.passes[0] if cache is not None else None
        for i in range(self.loop_config.core_start):
            h = self._decoder(h, i, 1, 1, False, context, native, False)
        return PreludeAnchors(h, mask, positions), context

    def extract_prelude_anchors(self, input_ids=None, attention_mask=None, *, position_ids=None,
                                inputs_embeds=None, ple_input_ids=None, **kwargs):
        anchors, _ = self._prelude(input_ids, attention_mask, position_ids, inputs_embeds, ple_input_ids, None, kwargs)
        return anchors

    @staticmethod
    def _call(layer, x, context, native_cache):
        return layer(x, position_embeddings=context.rope, attention_mask=context.indexed_mask,
                     conv_mask=context.conv_mask, cache=native_cache, ple_input_ids=context.ple_ids, **context.kwargs)

    def _eval_zero(self, adapter):
        if self.training or torch.is_grad_enabled():
            return False
        b = adapter.B
        # A tensor constructed under inference_mode has no version counter.
        if b.is_inference():
            return not bool(torch.count_nonzero(b))
        key = (id(b), b._version)
        if self._zero_versions.get(adapter, (None,))[0] != key:
            self._zero_versions[adapter] = (key, not bool(torch.count_nonzero(b)))
        return self._zero_versions[adapter][1]

    def _decoder(self, x, i, p, total, pi_enabled, context, native_cache, scan):
        physical = self.text_model.layers[i]
        layer = physical
        c = self.loop_config
        core = c.core_start <= i < c.core_end and p > 1
        coda = c.core_end <= i < c.early_coda_end and total > 1
        pi_layer = pi_enabled and i in c.pi_qsa_layers
        if core or coda or pi_layer:
            bank = self.loop.core_lora if core else self.loop.coda_lora
            changes = {}
            for site in self._sites[i]:
                loop = bank[str(i)].get_submodule(site) if core or coda else None
                pi = self.pi.lora[str(i)][site.split(".")[-1]] if pi_layer and site.startswith("self_attn.") else None
                if pi is not None and self._eval_zero(pi):
                    pi = None
                if loop is not None or pi is not None:
                    changes[site] = _AdaptedProjection(layer.get_submodule(site), pi, loop, p, total)
            if changes:
                layer = _view(layer, changes)
        if scan and hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "head_k_dim"):
            layer = _view(layer, {"linear_attn": _WindowedGDN(layer.linear_attn, self.gdn_window_size)})
        if getattr(layer, "gradient_checkpointing", False):
            # A caller may have enabled HF's reentrant checkpoint on the physical
            # layer. Only our visit-level checkpoint sees the adapter dependencies.
            if layer is physical:
                layer = _view(physical, {})
            layer.gradient_checkpointing = False
        return self._call(layer, x, context, native_cache)

    def _visit(self, x, i, p, policy, ctx, cache):
        c = self.loop_config
        trained = ((p > 1 and c.core_start <= i < c.core_end) or
                   (policy.num_passes > 1 and c.core_end <= i < c.early_coda_end) or
                   (policy.pi_enabled and i in c.pi_qsa_layers))
        differentiable = cache is None and torch.is_grad_enabled() and (trained or x.requires_grad)
        native = None if cache is None else cache.passes[p - 1 if c.core_start <= i < c.core_end else 0]
        args = (x, i, p, policy.num_passes, policy.pi_enabled, ctx, native, differentiable)
        if differentiable and self.gradient_checkpointing:
            # The original physical layer and horizon are explicit checkpoint inputs.
            return checkpoint(self._decoder, *args, use_reentrant=False)
        return self._decoder(*args)

    def _run(self, anchor, context, policy, cache, *, labels, logits_to_keep, return_logits,
             return_core_exits, return_dict):
        hidden = anchor
        first = previous = None
        previous_taps = {}
        exits = [] if return_core_exits else None
        ckpt_bridge = cache is None and torch.is_grad_enabled() and self.gradient_checkpointing
        for p in range(1, policy.num_passes + 1):
            if p > 1:
                if ckpt_bridge:
                    hidden = checkpoint(
                        self.loop.entry, anchor, previous, p, policy.num_passes, policy.carry_suppressed,
                        use_reentrant=False,
                    )
                else:
                    hidden = self.loop.entry(anchor, previous, p, policy.num_passes, policy.carry_suppressed)
            taps = {}
            for i in range(policy.core_start, policy.core_end):
                if i in policy.tap_layers:
                    if p < policy.num_passes:
                        taps[i] = hidden
                    if p > 1:
                        mixer = self.loop.mixers[str(i)]
                        if ckpt_bridge:
                            hidden = checkpoint(
                                mixer, hidden, previous_taps[i], p, policy.num_passes, policy.carry_suppressed,
                                use_reentrant=False,
                            )
                        else:
                            hidden = mixer(hidden, previous_taps[i], p, policy.num_passes, policy.carry_suppressed)
                hidden = self._visit(hidden, i, p, policy, context, cache)
            if p == 1:
                first = hidden
            if exits is not None:
                exits.append(hidden)
            if p < policy.num_passes:
                previous, previous_taps = hidden, taps
        if policy.num_passes > 1:
            ref = first if policy.loop_cd_ref == "first" else previous
            hidden = apply_loop_cd_hidden(hidden, ref, policy.loop_cd_omega, policy.loop_cd_rms_match,
                                          hc_count=policy.hc_count)
        for i in range(policy.core_end, policy.num_hidden_layers):
            hidden = self._visit(hidden, i, policy.num_passes, policy, context, cache)
        hidden = self.text_model.hyper_connection_mixer(hidden)
        logits = loss = None
        if return_logits and self.lm_head is not None:
            logits = self.lm_head(slice_logits_to_keep(hidden, logits_to_keep))
        if labels is not None:
            if logits is None:
                raise ValueError("Causal labels require an LM head and return_logits=True")
            if hasattr(self.base_model, "loss_function"):
                loss = self.base_model.loss_function(logits, labels, logits.shape[-1], **context.kwargs)
            else:
                loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].reshape(-1))
        if cache is not None:
            cache.tokens_seen += anchor.shape[1]
        out = LoopedQwen4Output(loss, logits, hidden, cache, tuple(exits) if exits is not None else None)
        return out if return_dict else out.to_tuple()

    @staticmethod
    def _readout_options(kwargs):
        return {k: kwargs.pop(k, v) for k, v in (("labels", None), ("logits_to_keep", 0), ("return_logits", True),
                                                 ("return_core_exits", False), ("return_dict", True))}

    def forward_from_anchors(self, anchors, attention_mask=None, *, position_ids=None, **kwargs):
        policy = self._policy(kwargs)
        cache = self._get_cache(kwargs, policy, default=False)
        readout = self._readout_options(kwargs)
        if isinstance(anchors, PreludeAnchors):
            position_ids = anchors.position_ids if position_ids is None else position_ids
            attention_mask = anchors.attention_mask if attention_mask is None else attention_mask
            anchors = anchors.hidden_states
        if anchors.ndim != 3 or anchors.shape[-1] != policy.hidden_size * policy.hc_count:
            raise ValueError("Expected materialized Prelude anchors [batch, tokens, hc_count * hidden_size]")
        shape_input = anchors[..., :policy.hidden_size]
        _, ctx = self._layer_inputs(shape_input, attention_mask, position_ids, cache, None, kwargs, from_anchors=True)
        with _cache_write(cache):
            return self._run(anchors, ctx, policy, cache, **readout)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        policy = self._policy(kwargs)
        if policy.num_passes == 1 and not policy.pi_enabled:
            if isinstance(kwargs.get("cache", kwargs.get("past_key_values")), LoopedQwen4Cache):
                raise ValueError("Use a fresh native cache for the stock policy")
            if self._anchor_trimmed:
                raise ValueError("Use forward_from_anchors with this anchor-trimmed backbone")
            return self.base_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        if any(kwargs.get(k) is not None for k in ("pixel_values", "pixel_values_videos", "mm_encoder_outputs")):
            raise ValueError("Adapted execution accepts text or precomputed embeddings and text positions")
        cache = self._get_cache(kwargs, policy, default=True)
        readout = self._readout_options(kwargs)
        with _cache_write(cache):
            anchors, ctx = self._prelude(input_ids, attention_mask, kwargs.pop("position_ids", None),
                                         kwargs.pop("inputs_embeds", None), kwargs.pop("ple_input_ids", None), cache, kwargs)
            return self._run(anchors.hidden_states, ctx, policy, cache, **readout)

    def _adapter_tensors(self):
        return {f"{prefix}.{k}": v for prefix, module in (("loop", self.loop), ("pi", self.pi))
                for k, v in module.state_dict().items()}

    def save_adapters(self, out_dir, *, unified=False):
        directory = Path(out_dir)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self._adapter_tensors().items()}
        c = self.loop_config
        manifest = ProfileManifest(base_model=self.base_model_id, base_revision=self.base_revision,
                                   loop_config=asdict(c), renderer_hash=self.renderer_hash,
                                   quantized_checkpoint=self.quantized_checkpoint,
                                   quantized_checkpoint_revision=self.quantized_checkpoint_revision,
                                   **{k: getattr(c, k) for k in _POLICY_FIELDS if k != "carry_suppressed"})
        if unified:
            path = directory / "adapter.safetensors"
            _atomic(path, lambda tmp: save_file(tensors, tmp))
            manifest.adapter_sha256 = manifest.pi_sha256 = _digest(path)
        else:
            for name, field in (("loop", "adapter_sha256"), ("pi", "pi_sha256")):
                path = directory / f"{name}_adapter.safetensors"
                part = {k: v for k, v in tensors.items() if k.startswith(name + ".")}
                _atomic(path, lambda tmp: save_file(part, tmp))
                setattr(manifest, field, _digest(path))
        _atomic(directory / "profile.json", manifest.to_json)
        return manifest

    def load_adapters(self, path):
        source = Path(path)
        directory = source if source.is_dir() else source.parent
        profile = ProfileManifest.from_json(source if source.suffix == ".json" else directory / "profile.json")
        if profile.base_model != self.base_model_id or profile.base_revision != self.base_revision:
            raise ValueError("Adapter base model or revision mismatch")
        config = LoopedQwen4Config(**profile.loop_config)
        geometry = lambda c: {k: v for k, v in asdict(c).items() if k not in _POLICY_FIELDS}
        if geometry(config) != geometry(self.loop_config):
            raise ValueError("Adapter architecture mismatch")
        policy = replace(config, **{k: getattr(profile, k) for k in _POLICY_FIELDS if k != "carry_suppressed"})
        if profile.adapter_sha256 == profile.pi_sha256:
            files = [(directory / "adapter.safetensors", profile.adapter_sha256, ("loop.", "pi."))]
        else:
            files = [(directory / "loop_adapter.safetensors", profile.adapter_sha256, ("loop.",)),
                     (directory / "pi_adapter.safetensors", profile.pi_sha256, ("pi.",))]
        if source.suffix == ".safetensors":
            digest = _digest(source)
            files = [(source, d, prefixes) for _, d, prefixes in files if d == digest]
            if not files:
                raise ValueError("Adapter SHA-256 does not match the manifest")
        target = self._adapter_tensors()
        updates = {}
        for filename, digest, prefixes in files:
            data = filename.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {filename.name}")
            values = load(data)
            expected = {k for k in target if k.startswith(prefixes)}
            if set(values) != expected:
                raise ValueError(f"Adapter tensor names differ in {filename.name}")
            for k, v in values.items():
                if target[k].shape != v.shape or not v.is_floating_point():
                    raise ValueError(f"Invalid adapter tensor {k}")
            updates.update(values)
        with torch.no_grad():
            for k, v in updates.items():
                target[k].copy_(v)
        self.loop_config, self.renderer_hash = policy, profile.renderer_hash
        self._cache_owner = object()
        self._zero_versions.clear()
        return profile

    def export_pi_peft(self, out_dir):
        directory = Path(out_dir)
        c = self.loop_config
        text_path = self._text_path
        if self.base_model_id == BASE_MODEL:
            text_path = "model.language_model"  # official Hub architecture is conditional generation
        prefix = ".".join(x for x in ("base_model.model", text_path, "layers") if x)
        tensors = {}
        for i in c.pi_qsa_layers:
            for site, factors in self.pi.lora[str(i)].items():
                for name in ("A", "B"):
                    key = f"{prefix}.{i}.self_attn.{site}.lora_{name}.weight"
                    tensors[key] = getattr(factors, name).detach().cpu().contiguous()
        peft = dict(peft_type="LORA", task_type="CAUSAL_LM" if self.lm_head is not None else "FEATURE_EXTRACTION",
                    base_model_name_or_path=self.base_model_id, inference_mode=True, r=c.pi_lora_rank,
                    lora_alpha=c.pi_lora_alpha, lora_dropout=0.0, bias="none", target_modules=list(QSA_PROJECTIONS),
                    layers_to_transform=list(c.pi_qsa_layers), layers_pattern="layers")
        if self.base_revision:
            peft["revision"] = self.base_revision
        _atomic(directory / "adapter_model.safetensors", lambda p: save_file(tensors, p, metadata={"format": "pt"}))
        _atomic(directory / "adapter_config.json", lambda p: p.write_text(json.dumps(peft, indent=2) + "\n"))
        return directory
