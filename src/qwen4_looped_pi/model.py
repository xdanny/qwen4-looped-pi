"""Recurrent-depth execution of the stock four-stream Qwen4 text decoder.

Supports both `qwen4_loop_pi_v1` (selector-gated bridges, layer_tap mixers, all-pass Pi)
and `qwen4_loop_pi_v2` (Open-Channel v4.2 / Jason Titus canonical bridges, core_exit or
layer_tap mixers, zero-LoRA Phase A, optional core/coda/router TitusLoRA, `final_pass_only`
Pi QSA LoRA keeping Pass 1 under `torch.no_grad()`, `control_t1`, `anchor_only`,
`force_carry`, `anchor_dropout`, and outlier/span-guarded `LoopCD-Hidden`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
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
    BASE_MODEL,
    BASE_REVISION,
    FP8_MODEL,
    FP8_REVISION,
    GDN_PROJECTIONS,
    MLP_SITES,
    QSA_PROJECTIONS,
    SHARED_EXPERT_SITES,
    TITUS_ROUTER_SITE,
    LoopedQwen4Config,
    ProfileManifest,
)
from .fp8_kernels import fla_chunk_gdn_available, windowed_gdn_forward
from .loop_modules import (
    HCCrossPassMixer,
    HCCrossPassMixerV42,
    HCWorkspaceEntry,
    HCWorkspaceEntryV42,
    HorizonLoRA,
    PiLoRA,
    TitusLoRA,
    apply_loop_cd_hidden,
)


_V1_POLICY_FIELDS = (
    "num_passes",
    "pi_enabled",
    "loop_cd_omega",
    "loop_cd_ref",
    "loop_cd_rms_match",
    "carry_suppressed",
)

_POLICY_FIELDS = (
    "num_passes",
    "pi_enabled",
    "pi_pass_mode",
    "loop_cd_omega",
    "loop_cd_ref",
    "loop_cd_rms_match",
    "loop_cd_rms_mode",
    "loop_cd_outlier_thresh",
    "loop_cd_guard_tool_calls",
    "carry_suppressed",
    "control_t1",
    "anchor_only",
    "anchor_dropout",
    "force_carry",
)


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
    extra_coda_hiddens: dict[int, torch.Tensor] | None = None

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
        eff_passes = 1 if policy.control_t1 else policy.num_passes
        self.passes = tuple(factory(config=config) for _ in range(eff_passes))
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


def _physical_site(site: str) -> str:
    return "mlp.gate" if site == TITUS_ROUTER_SITE else site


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
    def __init__(self, base, pi, loop, p, total, *, slot_override=None, max_trained_passes=None):
        super().__init__()
        self.base, self.pi, self.loop = base, pi, loop
        self.p, self.total = p, total
        self.slot_override = slot_override
        self.max_trained_passes = max_trained_passes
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
            if isinstance(self.loop, TitusLoRA):
                if self.loop.has_pass_gates:
                    delta = self.loop(
                        x,
                        self.p,
                        self.total,
                        slot_override=self.slot_override,
                        max_trained_passes=self.max_trained_passes,
                    )
                else:
                    delta = self.loop(x)
            elif isinstance(self.loop, HorizonLoRA):
                if self.slot_override is not None:
                    # For v1 d=1 control, pass (2, 2) so neither delta_p3 nor delta_rem1 fires.
                    delta = self.loop(x, 2, 2)
                else:
                    delta = self.loop(x, self.p, self.total)
            else:
                delta = self.loop(x)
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


def _geometry_key(config: LoopedQwen4Config) -> dict:
    return {k: v for k, v in asdict(config).items() if k not in _POLICY_FIELDS}


class LoopedQwen4MoeWrapper(nn.Module):
    def __init__(
        self,
        base_model,
        config=None,
        *,
        gradient_checkpointing=True,
        gdn_window_size=None,
        base_model_id=None,
        base_revision=None,
        renderer_hash="",
        cache_factory=DynamicCache,
    ):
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

        self.pi = nn.Module()
        self.pi.lora = nn.ModuleDict()
        self._sites: dict[int, tuple[str, ...]] = {}

        if c.bridge_recipe == "pi_v1_selectors":
            self._init_v1_adapters(text, c, first_device)
        else:
            self._init_v2_adapters(text, c, first_device)

        self.training = base_model.training
        self.loop.train(self.training)
        self.pi.train(self.training)

    def _init_v1_adapters(self, text, c: LoopedQwen4Config, first_device) -> None:
        self.loop.entry = HCWorkspaceEntry(c.hidden_size, c.hc_count, c.entry_rank).to(device=first_device)
        self.loop.mixers = nn.ModuleDict()
        self.loop.core_lora, self.loop.coda_lora = nn.ModuleDict(), nn.ModuleDict()
        for i in range(c.core_start, c.early_coda_end):
            layer = text.layers[i]
            is_qsa = hasattr(layer, "self_attn")
            group_name, names = ("self_attn", QSA_PROJECTIONS) if is_qsa else ("linear_attn", GDN_PROJECTIONS)
            self._sites[i] = tuple(f"{group_name}.{name}" for name in names) + MLP_SITES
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

    def _init_v2_adapters(self, text, c: LoopedQwen4Config, first_device) -> None:
        self.loop.workspace_entry = HCWorkspaceEntryV42(
            c.hidden_size,
            c.hc_count,
            c.entry_rank,
            max_extra_passes=c.max_extra_passes,
            max_trained_passes=c.max_trained_passes,
            per_pass_conditioning=c.per_pass_conditioning,
            s_hat_mode=c.s_hat_mode,
            delta_rms_match=c.delta_rms_match,
            anchor_dropout=c.anchor_dropout,
        ).to(device=first_device)
        self.loop.cross_pass_mixers = nn.ModuleDict()
        self.loop.layers = nn.ModuleDict()

        # Cross-pass mixers on mixer_layers.
        for i in c.mixer_layers:
            layer = text.layers[i]
            if not hasattr(layer, "self_attn") and len(c.mixer_layers) < (c.core_end - c.core_start):
                # Allow Alesha all-core mixers (which include GDN layers), but reject non-QSA if sparse QSA mixers?
                # Note: Alesha v3 places mixers on ALL core layers including GDN, so never reject valid core layers!
                pass
            self.loop.cross_pass_mixers[str(i)] = HCCrossPassMixerV42(
                c.hidden_size,
                c.hc_count,
                c.mixer_rank,
                max_extra_passes=c.max_extra_passes,
                max_trained_passes=c.max_trained_passes,
                per_pass_conditioning=c.per_pass_conditioning,
                delta_rms_match=c.delta_rms_match,
            ).to(device=next(layer.parameters()).device)

        # Optional Core and Coda TitusLoRA layers (0 params in Zero-LoRA Phase A!).
        coda_end = c.core_end + c.coda_lora_layers
        for i in range(c.core_start, coda_end):
            layer = text.layers[i]
            is_core = i < c.core_end
            is_qsa = hasattr(layer, "self_attn")
            base_rank = c.loop_lora_rank if is_core else c.coda_lora_rank
            router_rank = c.gate_lora_rank if is_core else c.coda_gate_lora_rank
            layer_sites: list[tuple[str, int]] = []
            if base_rank > 0:
                group_name, names = ("self_attn", QSA_PROJECTIONS) if is_qsa else ("linear_attn", GDN_PROJECTIONS)
                for name in names:
                    layer_sites.append((f"{group_name}.{name}", base_rank))
                for s in SHARED_EXPERT_SITES:
                    layer_sites.append((s, base_rank))
            if router_rank > 0:
                layer_sites.append((TITUS_ROUTER_SITE, router_rank))
            if layer_sites:
                self._sites[i] = tuple(site for site, _ in layer_sites)
                self.loop.layers[str(i)] = nn.ModuleDict()
                for site, rank in layer_sites:
                    weight = layer.get_submodule(_physical_site(site)).weight
                    out_size, in_size = weight.shape
                    factors = TitusLoRA(
                        in_size,
                        out_size,
                        rank,
                        c.loop_lora_alpha,
                        max_extra_passes=c.max_extra_passes if is_core else 0,
                        max_trained_passes=c.max_trained_passes,
                        per_pass_conditioning=c.per_pass_conditioning if is_core else False,
                    )
                    _insert_module(self.loop.layers[str(i)], site, factors.to(device=weight.device))

        # Optional Pi QSA LoRAs (unchanged canonical keys `pi.lora.{lid}.{q,k,v,o}_proj.{A,B}`).
        if c.pi_lora_rank > 0 and c.pi_qsa_layers:
            for i in c.pi_qsa_layers:
                layer = text.layers[i]
                if not hasattr(layer, "self_attn"):
                    raise ValueError(f"Pi sites must be QSA layers, got layer {i}")
                self.pi.lora[str(i)] = nn.ModuleDict()
                for proj in QSA_PROJECTIONS:
                    weight = layer.get_submodule(f"self_attn.{proj}").weight
                    out_size, in_size = weight.shape
                    self.pi.lora[str(i)][proj] = PiLoRA(
                        in_size, out_size, c.pi_lora_rank, c.pi_lora_alpha
                    ).to(device=weight.device)

    @classmethod
    def from_profile(cls, base_model, path, **kwargs) -> "LoopedQwen4MoeWrapper":
        """Resolve `profile.json` FIRST, construct wrapper with exact geometry, then load weights."""
        source = Path(path)
        profile_path = source if source.suffix == ".json" else (source if source.is_dir() else source.parent) / "profile.json"
        profile = ProfileManifest.from_json(profile_path)
        config = profile.resolved_config()
        kwargs.setdefault("base_model_id", profile.base_model)
        kwargs.setdefault("base_revision", profile.base_revision)
        kwargs.setdefault("renderer_hash", profile.renderer_hash)
        wrapper = cls(base_model, config=config, **kwargs)
        wrapper.load_adapters(path)
        return wrapper

    def bridge_parameters(self) -> tuple[nn.Parameter, ...]:
        if self.loop_config.bridge_recipe == "pi_v1_selectors":
            return (*self.loop.entry.parameters(), *self.loop.mixers.parameters())
        return (*self.loop.workspace_entry.parameters(), *self.loop.cross_pass_mixers.parameters())

    def loop_lora_parameters(self) -> tuple[nn.Parameter, ...]:
        if self.loop_config.bridge_recipe == "pi_v1_selectors":
            return (*self.loop.core_lora.parameters(), *self.loop.coda_lora.parameters())
        return tuple(self.loop.layers.parameters())

    def pi_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(self.pi.parameters())

    @torch.no_grad()
    def gate_diagnostics(self) -> dict[str, float]:
        """Return live inter-pass gate openness (`|tanh(g_state)|`, `|g_mix|`, `|gamma|`) and LoRA RMS."""
        c = self.loop_config
        if c.bridge_recipe == "pi_v1_selectors":
            tgs = self.loop.entry.g_state_0.float().tanh().abs()
            tgm = self.loop.entry.g_mix_0.float().tanh().abs()
            gammas = [m.g_carry_0.float().tanh().abs().mean() for m in self.loop.mixers.values()]
            b_tensors = [
                p.float() for n, p in self.loop.named_parameters() if n.endswith(".B")
            ]
        else:
            we = self.loop.workspace_entry
            tgs = we.g_state_base.float().tanh().abs()
            tgm = we.g_mix_base.float().tanh().abs() if c.delta_rms_match else we.g_mix_base.float().abs()
            gammas = [
                (m.gamma.float().tanh().abs() if c.delta_rms_match else m.gamma.float().abs()).mean()
                for m in self.loop.cross_pass_mixers.values()
            ]
            b_tensors = [
                p.float() for n, p in self.loop.layers.named_parameters() if n.endswith(".lora_b")
            ]
        g_mean = float((sum(gammas) / len(gammas)).item()) if gammas else 0.0
        lb_rms = (
            float((sum(b.square().mean().sqrt() for b in b_tensors) / len(b_tensors)).item())
            if b_tensors
            else 0.0
        )
        return {
            "mean_abs_tanh_g_state_base": float(tgs.mean().item()),
            "max_abs_tanh_g_state_base": float(tgs.max().item()),
            "mean_abs_g_mix_base": float(tgm.mean().item()),
            "mean_abs_gamma": g_mean,
            "mean_lora_b_rms": lb_rms,
        }

    def build_v42_param_groups(
        self,
        *,
        base_lr: float = 1.5e-4,
        g_state_mult: float = 16.0,
        pi_lr: float = 0.0,
        loop_lora_lr: float | None = None,
        weight_decay: float = 0.01,
        bridge_lr_scale: float = 1.0,
        freeze_bridge: bool = False,
        freeze_pi: bool = True,
        freeze_loop_lora: bool = True,
    ) -> tuple[list[dict], dict[str, list[nn.Parameter]]]:
        """Build decoupled v4.2-Pi AdamW parameter groups & separate per-group clip lists.

        Follows `neon_v42_pi_design.md` Table 2.4:
          - `g_state_base`: `g_state_mult * base_lr` (`wd=0`)
          - `g_mix_base`: `1 * base_lr` (`wd=0`)
          - `mixer_gamma`: `(base_lr / sqrt(N_mixers))` (`wd=0`)
          - `pass_rem_dk_norm`: `0.4 * base_lr` (`wd=0`)
          - `bridge_2d`: `entry_a/b, mix_a/b` at `1 * base_lr` (`wd=weight_decay`)
          - `loop_lora`: optional loop layer LoRAs (`wd=weight_decay`)
          - `pi_qsa_lora`: Pi QSA LoRAs (`wd=weight_decay`)
        Returns `(optimizer_param_groups, clip_groups_dict)`.
        """
        eff_base = float(base_lr) * float(bridge_lr_scale)
        eff_loop_lora_lr = float(base_lr if loop_lora_lr is None else loop_lora_lr)

        state_gates: list[nn.Parameter] = []
        gmix_gates: list[nn.Parameter] = []
        gamma_gates: list[nn.Parameter] = []
        slow_gates: list[nn.Parameter] = []
        bridge_2d: list[nn.Parameter] = []
        loop_lora: list[nn.Parameter] = []
        pi_params: list[nn.Parameter] = []

        slow_suffixes = (
            "g_state_pass",
            "g_state_rem",
            "g_mix_pass",
            "g_mix_rem",
            "gamma_pass",
            "gamma_rem",
            "delta_kappa",
            "dkappa_pass",
            "dkappa_rem",
            "pass_delta",
            "rem_delta",
            ".weight",
            "_p3",
            "_rem1",
            "norm_a",
            "norm_s",
            ".norm",
        )
        matrix_suffixes = ("entry_a", "entry_b", "mix_a", "mix_b", ".A", ".B", ".C")

        if not freeze_bridge and eff_base > 0.0:
            bridge_modules = (
                [("entry", self.loop.entry), ("mixers", self.loop.mixers)]
                if self.loop_config.bridge_recipe == "pi_v1_selectors"
                else [("workspace_entry", self.loop.workspace_entry), ("cross_pass_mixers", self.loop.cross_pass_mixers)]
            )
            for prefix, mod in bridge_modules:
                for name, param in mod.named_parameters():
                    full = f"{prefix}.{name}"
                    param.requires_grad_(True)
                    if full.endswith(("g_state_base", "g_state_0")):
                        state_gates.append(param)
                    elif full.endswith(("g_mix_base", "g_mix_0")):
                        gmix_gates.append(param)
                    elif full.endswith((".gamma", "g_carry_0")):
                        gamma_gates.append(param)
                    elif full.endswith(matrix_suffixes):
                        bridge_2d.append(param)
                    elif full.endswith(slow_suffixes) or "scale" in full:
                        slow_gates.append(param)
                    else:
                        slow_gates.append(param)
        else:
            for p in self.bridge_parameters():
                p.requires_grad_(False)

        if not freeze_loop_lora and eff_loop_lora_lr > 0.0:
            for p in self.loop_lora_parameters():
                p.requires_grad_(True)
                loop_lora.append(p)
        else:
            for p in self.loop_lora_parameters():
                p.requires_grad_(False)

        if not freeze_pi and float(pi_lr) > 0.0:
            for p in self.pi_parameters():
                p.requires_grad_(True)
                pi_params.append(p)
        else:
            for p in self.pi_parameters():
                p.requires_grad_(False)

        n_mixers = max(1, len(gamma_gates))
        gamma_lr = eff_base / math.sqrt(float(n_mixers))
        slow_lr = 0.4 * eff_base

        groups: list[dict] = []
        if state_gates:
            lr_val = eff_base * float(g_state_mult)
            groups.append(
                {"params": state_gates, "lr": lr_val, "base_lr": lr_val, "weight_decay": 0.0, "group_name": "g_state_base"}
            )
        if gmix_gates:
            groups.append(
                {"params": gmix_gates, "lr": eff_base, "base_lr": eff_base, "weight_decay": 0.0, "group_name": "g_mix_base"}
            )
        if gamma_gates:
            groups.append(
                {"params": gamma_gates, "lr": gamma_lr, "base_lr": gamma_lr, "weight_decay": 0.0, "group_name": "mixer_gamma"}
            )
        if slow_gates:
            groups.append(
                {"params": slow_gates, "lr": slow_lr, "base_lr": slow_lr, "weight_decay": 0.0, "group_name": "pass_rem_dk_norm"}
            )
        if bridge_2d:
            groups.append(
                {
                    "params": bridge_2d,
                    "lr": eff_base,
                    "base_lr": eff_base,
                    "weight_decay": float(weight_decay),
                    "group_name": "bridge_2d",
                }
            )
        if loop_lora:
            groups.append(
                {
                    "params": loop_lora,
                    "lr": eff_loop_lora_lr,
                    "base_lr": eff_loop_lora_lr,
                    "weight_decay": float(weight_decay),
                    "group_name": "loop_lora",
                }
            )
        if pi_params:
            groups.append(
                {
                    "params": pi_params,
                    "lr": float(pi_lr),
                    "base_lr": float(pi_lr),
                    "weight_decay": float(weight_decay),
                    "group_name": "pi_qsa_lora",
                }
            )

        clip_groups: dict[str, list[nn.Parameter]] = {}
        gate_1d = state_gates + gmix_gates + gamma_gates + slow_gates
        if gate_1d:
            clip_groups["gates_1d"] = gate_1d
        if bridge_2d:
            clip_groups["bridge_2d"] = bridge_2d
        if loop_lora:
            clip_groups["loop_lora"] = loop_lora
        if pi_params:
            clip_groups["pi_qsa_lora"] = pi_params
        return groups, clip_groups

    def _versions(self, policy):
        groups = ([self.loop] if (policy.num_passes > 1 or policy.control_t1) else []) + (
            [self.pi] if policy.pi_enabled else []
        )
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
            use_cache = cache is not None or (
                default and not self.training and getattr(self.text_model.config, "use_cache", True)
            )
        if cache is not None and (
            not isinstance(cache, LoopedQwen4Cache)
            or not cache.valid
            or cache.policy != policy
            or cache.owner is not self._cache_owner
            or not use_cache
            or cache.versions != self._versions(policy)
        ):
            raise ValueError("Cache belongs to a different policy or wrapper. Prefill a fresh cache")
        if use_cache and self.training and torch.is_grad_enabled():
            raise ValueError("Disable inference caching for gradient training")
        if use_cache and cache is None:
            cache = LoopedQwen4Cache(
                self.text_model.config, policy, self._cache_owner, self._versions(policy), self.cache_factory
            )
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
            h = self._decoder(h, i, 1, 1, False, "all_passes", False, context, native, False)
        return PreludeAnchors(h, mask, positions), context

    def extract_prelude_anchors(
        self,
        input_ids=None,
        attention_mask=None,
        *,
        position_ids=None,
        inputs_embeds=None,
        ple_input_ids=None,
        **kwargs,
    ):
        anchors, _ = self._prelude(input_ids, attention_mask, position_ids, inputs_embeds, ple_input_ids, None, kwargs)
        return anchors

    @staticmethod
    def _call(layer, x, context, native_cache):
        return layer(
            x,
            position_embeddings=context.rope,
            attention_mask=context.indexed_mask,
            conv_mask=context.conv_mask,
            cache=native_cache,
            ple_input_ids=context.ple_ids,
            **context.kwargs,
        )

    def _eval_zero(self, adapter):
        if self.training or torch.is_grad_enabled():
            return False
        b = adapter.B
        if b.is_inference():
            return not bool(torch.count_nonzero(b))
        key = (id(b), b._version)
        if self._zero_versions.get(adapter, (None,))[0] != key:
            self._zero_versions[adapter] = (key, not bool(torch.count_nonzero(b)))
        return self._zero_versions[adapter][1]

    def _pi_active_on_layer(self, i: int, p: int, total: int, pi_enabled: bool, pi_pass_mode: str) -> bool:
        if not pi_enabled or str(i) not in self.pi.lora:
            return False
        if i >= self.loop_config.core_end:
            return True
        if pi_pass_mode == "all_passes":
            return True
        return p == total

    def _loop_lora_active_on_layer(self, i: int, p: int, total: int, control_t1: bool) -> bool:
        c = self.loop_config
        if c.bridge_recipe == "pi_v1_selectors":
            if c.core_start <= i < c.core_end:
                return p > 1 or control_t1
            if c.core_end <= i < c.early_coda_end:
                return total > 1 or control_t1
            return False
        if str(i) not in self.loop.layers:
            return False
        if c.core_start <= i < c.core_end:
            return p > 1 or control_t1
        if c.core_end <= i < c.core_end + c.coda_lora_layers:
            return total > 1 or control_t1
        return False

    def _decoder(self, x, i, p, total, pi_enabled, pi_pass_mode, control_t1, context, native_cache, scan):
        physical = self.text_model.layers[i]
        layer = physical
        c = self.loop_config
        loop_active = self._loop_lora_active_on_layer(i, p, total, control_t1)
        pi_active = self._pi_active_on_layer(i, p, total, pi_enabled, pi_pass_mode)
        if loop_active or pi_active:
            changes = {}
            slot_override = (0, 0) if (control_t1 and c.core_start <= i < c.core_end) else None
            if c.bridge_recipe == "pi_v1_selectors":
                bank = self.loop.core_lora if i < c.core_end else self.loop.coda_lora
                for site in self._sites[i]:
                    loop = bank[str(i)].get_submodule(site) if loop_active else None
                    pi = (
                        self.pi.lora[str(i)][site.split(".")[-1]]
                        if pi_active and site.startswith("self_attn.")
                        else None
                    )
                    if pi is not None and self._eval_zero(pi):
                        pi = None
                    if loop is not None or pi is not None:
                        changes[site] = _AdaptedProjection(
                            layer.get_submodule(site),
                            pi,
                            loop,
                            p,
                            total,
                            slot_override=slot_override,
                            max_trained_passes=c.max_trained_passes,
                        )
            else:
                # v2: loop.layers may be empty (Zero-LoRA Phase A!) while Pi QSA is active, or both may exist.
                loop_map: dict[str, nn.Module] = {}
                if loop_active:
                    layer_bank = self.loop.layers[str(i)]
                    for site in self._sites[i]:
                        mod = layer_bank.get_submodule(site)
                        if not self._eval_zero(mod):
                            loop_map[_physical_site(site)] = mod
                pi_map: dict[str, nn.Module] = {}
                if pi_active:
                    for proj, mod in self.pi.lora[str(i)].items():
                        if not self._eval_zero(mod):
                            pi_map[f"self_attn.{proj}"] = mod
                for phys_site in loop_map.keys() | pi_map.keys():
                    changes[phys_site] = _AdaptedProjection(
                        layer.get_submodule(phys_site),
                        pi_map.get(phys_site),
                        loop_map.get(phys_site),
                        p,
                        total,
                        slot_override=slot_override,
                        max_trained_passes=c.max_trained_passes,
                    )
            if changes:
                layer = _view(layer, changes)
        if scan and hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "head_k_dim"):
            layer = _view(layer, {"linear_attn": _WindowedGDN(layer.linear_attn, self.gdn_window_size)})
        if getattr(layer, "gradient_checkpointing", False):
            # Only our visit-level checkpoint sees the adapter dependencies.
            if layer is physical:
                layer = _view(physical, {})
            layer.gradient_checkpointing = False
        return self._call(layer, x, context, native_cache)

    def _visit(self, x, i, p, total, policy, ctx, cache):
        c = self.loop_config
        loop_active = self._loop_lora_active_on_layer(i, p, total, policy.control_t1)
        pi_active = self._pi_active_on_layer(i, p, total, policy.pi_enabled, policy.pi_pass_mode)
        trained = loop_active or pi_active
        differentiable = cache is None and torch.is_grad_enabled() and (trained or x.requires_grad)
        native = None if cache is None else cache.passes[p - 1 if c.core_start <= i < c.core_end else 0]
        args = (x, i, p, total, policy.pi_enabled, policy.pi_pass_mode, policy.control_t1, ctx, native, differentiable)
        if differentiable and self.gradient_checkpointing:
            return checkpoint(self._decoder, *args, use_reentrant=False)
        return self._decoder(*args)

    @torch.no_grad()
    def _run_coda_no_grad(self, core_exit, context, policy, *, pi_enabled: bool = False, apply_coda_lora: bool = False):
        """Run Coda (`core_end..num_hidden_layers`) + `hyper_connection_mixer` on a detached core exit."""
        hidden = core_exit.detach()
        total = 2 if apply_coda_lora else 1
        for i in range(policy.core_end, policy.num_hidden_layers):
            hidden = self._decoder(
                hidden, i, total, total, pi_enabled, "all_passes", False, context, None, False
            )
        return self.text_model.hyper_connection_mixer(hidden).detach()

    @torch.no_grad()
    def run_coda_from_exit(
        self,
        core_exit: torch.Tensor,
        attention_mask=None,
        *,
        position_ids=None,
        pi_enabled: bool = False,
        apply_coda_lora: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Public zero-checkpoint helper: project a detached core exit (`s_1` or `s_2`) through Coda."""
        policy = self._policy(kwargs)
        shape_input = core_exit[..., : policy.hidden_size]
        _, ctx = self._layer_inputs(shape_input, attention_mask, position_ids, None, None, kwargs, from_anchors=True)
        return self._run_coda_no_grad(core_exit, ctx, policy, pi_enabled=pi_enabled, apply_coda_lora=apply_coda_lora)

    def _run(
        self,
        anchor,
        context,
        policy,
        cache,
        *,
        labels,
        logits_to_keep,
        return_logits,
        return_core_exits,
        return_coda_from_exits,
        coda_exit_pi_enabled,
        loop_cd_active_mask,
        return_dict,
    ):
        total = 1 if policy.control_t1 else policy.num_passes
        hidden = anchor
        first = previous = None
        previous_taps = {}
        exits = [] if (return_core_exits or return_coda_from_exits) else None
        ckpt_bridge = cache is None and torch.is_grad_enabled() and self.gradient_checkpointing
        is_v1_bridge = policy.bridge_recipe == "pi_v1_selectors"
        is_core_exit = policy.mixer_source == "core_exit"
        anchor_only = policy.anchor_only or policy.carry_suppressed
        # Keep Pass 1 completely under torch.no_grad() when T >= 2 and no Pass-1 trainable adapters are active!
        pass1_no_grad = (
            total > 1
            and not policy.control_t1
            and not (policy.pi_enabled and policy.pi_pass_mode == "all_passes")
        )

        for p in range(1, total + 1):
            if p > 1:
                if is_v1_bridge:
                    if ckpt_bridge:
                        hidden = checkpoint(
                            self.loop.entry, anchor, previous, p, total, policy.carry_suppressed,
                            use_reentrant=False,
                        )
                    else:
                        hidden = self.loop.entry(anchor, previous, p, total, policy.carry_suppressed)
                else:
                    we = self.loop.workspace_entry
                    we_has_grad = (
                        ckpt_bridge
                        and not anchor_only
                        and (
                            anchor.requires_grad
                            or previous.requires_grad
                            or any(prm.requires_grad for prm in we.parameters())
                        )
                    )
                    if we_has_grad:
                        hidden = checkpoint(
                            lambda a_in, s_in, _p=p, _t=total: we(
                                a_in,
                                s_in,
                                _p,
                                _t,
                                anchor_only=anchor_only,
                                force_carry=policy.force_carry,
                                anchor_dropout=policy.anchor_dropout,
                                max_trained_passes=policy.max_trained_passes,
                            ),
                            anchor,
                            previous,
                            use_reentrant=False,
                        )
                    else:
                        hidden = we(
                            anchor,
                            previous,
                            p,
                            total,
                            anchor_only=anchor_only,
                            force_carry=policy.force_carry,
                            anchor_dropout=policy.anchor_dropout,
                            max_trained_passes=policy.max_trained_passes,
                        )

            taps = {} if not is_core_exit else None
            pass_ctx = torch.no_grad() if (p == 1 and pass1_no_grad) else contextmanager(lambda: (yield))()
            with pass_ctx:
                for i in range(policy.core_start, policy.core_end):
                    if i in policy.mixer_layers:
                        if not is_core_exit and p < total:
                            taps[i] = hidden
                        if p > 1:
                            m_prev = previous if is_core_exit else previous_taps[i]
                            if is_v1_bridge:
                                mixer = self.loop.mixers[str(i)]
                                if ckpt_bridge:
                                    hidden = checkpoint(
                                        mixer, hidden, m_prev, p, total, policy.carry_suppressed,
                                        use_reentrant=False,
                                    )
                                else:
                                    hidden = mixer(hidden, m_prev, p, total, policy.carry_suppressed)
                            else:
                                mixer = self.loop.cross_pass_mixers[str(i)]
                                mix_has_grad = (
                                    ckpt_bridge
                                    and not anchor_only
                                    and (
                                        hidden.requires_grad
                                        or m_prev.requires_grad
                                        or any(prm.requires_grad for prm in mixer.parameters())
                                    )
                                )
                                if mix_has_grad:
                                    hidden = checkpoint(
                                        lambda x_in, m_in, _mm=mixer, _p=p, _t=total: _mm(
                                            x_in,
                                            m_in,
                                            _p,
                                            _t,
                                            anchor_only=anchor_only,
                                            max_trained_passes=policy.max_trained_passes,
                                        ),
                                        hidden,
                                        m_prev,
                                        use_reentrant=False,
                                    )
                                else:
                                    hidden = mixer(
                                        hidden,
                                        m_prev,
                                        p,
                                        total,
                                        anchor_only=anchor_only,
                                        max_trained_passes=policy.max_trained_passes,
                                    )
                    hidden = self._visit(hidden, i, p, total, policy, context, cache)
            if p == 1:
                first = hidden
            if exits is not None:
                exits.append(hidden)
            if p < total:
                previous = hidden
                if not is_core_exit:
                    previous_taps = taps

        extra_coda = None
        if return_coda_from_exits and exits is not None:
            extra_coda = {}
            for pass_num in return_coda_from_exits:
                idx = int(pass_num) - 1
                if 0 <= idx < len(exits):
                    # Pass 1 free-Coda baseline uses pure frozen stock Coda (pi_enabled=False unless requested);
                    # Pass >= 2 free-Coda baseline optionally applies Pi Coda L31 if coda_exit_pi_enabled is True.
                    use_pi = bool(coda_exit_pi_enabled) if pass_num >= 2 else False
                    extra_coda[int(pass_num)] = self._run_coda_no_grad(
                        exits[idx], context, policy, pi_enabled=use_pi, apply_coda_lora=False
                    )

        if total > 1 and not policy.control_t1:
            ref = first if policy.loop_cd_ref == "first" else previous
            hidden = apply_loop_cd_hidden(
                hidden,
                ref,
                policy.loop_cd_omega,
                policy.loop_cd_rms_match,
                hc_count=policy.hc_count,
                has_stream_axis=False,
                rms_mode=policy.loop_cd_rms_mode,
                outlier_rms_thresh=policy.loop_cd_outlier_thresh,
                active_mask=loop_cd_active_mask,
            )

        for i in range(policy.core_end, policy.num_hidden_layers):
            hidden = self._visit(hidden, i, total, total, policy, context, cache)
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
        out = LoopedQwen4Output(
            loss,
            logits,
            hidden,
            cache,
            tuple(exits) if return_core_exits and exits is not None else None,
            extra_coda,
        )
        return out if return_dict else out.to_tuple()

    @staticmethod
    def _readout_options(kwargs):
        return {
            k: kwargs.pop(k, v)
            for k, v in (
                ("labels", None),
                ("logits_to_keep", 0),
                ("return_logits", True),
                ("return_core_exits", False),
                ("return_coda_from_exits", ()),
                ("coda_exit_pi_enabled", False),
                ("loop_cd_active_mask", None),
                ("return_dict", True),
            )
        }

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
        shape_input = anchors[..., : policy.hidden_size]
        _, ctx = self._layer_inputs(shape_input, attention_mask, position_ids, cache, None, kwargs, from_anchors=True)
        with _cache_write(cache):
            return self._run(anchors, ctx, policy, cache, **readout)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        policy = self._policy(kwargs)
        if policy.num_passes == 1 and not policy.pi_enabled and not policy.control_t1:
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
            anchors, ctx = self._prelude(
                input_ids,
                attention_mask,
                kwargs.pop("position_ids", None),
                kwargs.pop("inputs_embeds", None),
                kwargs.pop("ple_input_ids", None),
                cache,
                kwargs,
            )
            return self._run(anchors.hidden_states, ctx, policy, cache, **readout)

    def _adapter_tensors(self):
        return {
            f"{prefix}.{k}": v
            for prefix, module in (("loop", self.loop), ("pi", self.pi))
            for k, v in module.state_dict().items()
        }

    def save_adapters(self, out_dir, *, unified=False, include_pi=None, source_provenance=None):
        directory = Path(out_dir)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self._adapter_tensors().items()}
        c = self.loop_config
        loop_part = {k: v for k, v in tensors.items() if k.startswith("loop.")}
        pi_part = {k: v for k, v in tensors.items() if k.startswith("pi.")}
        if include_pi is None:
            save_pi = bool(pi_part) if not c.is_v2 else bool(pi_part and (c.pi_enabled or unified))
        else:
            save_pi = bool(include_pi and pi_part)

        manifest = ProfileManifest.from_config(
            c,
            base_model=self.base_model_id,
            base_revision=self.base_revision,
            renderer_hash=self.renderer_hash,
            quantized_checkpoint=self.quantized_checkpoint,
            quantized_checkpoint_revision=self.quantized_checkpoint_revision,
            source_provenance=source_provenance if c.is_v2 else None,
        )
        if unified:
            bundle = {**loop_part, **(pi_part if save_pi else {})}
            path = directory / "adapter.safetensors"
            _atomic(path, lambda tmp: save_file(bundle, tmp))
            digest = _digest(path)
            manifest.adapter_sha256 = digest
            manifest.pi_sha256 = digest if save_pi else ""
        else:
            loop_path = directory / "loop_adapter.safetensors"
            _atomic(loop_path, lambda tmp: save_file(loop_part, tmp))
            manifest.adapter_sha256 = _digest(loop_path)
            if save_pi:
                pi_path = directory / "pi_adapter.safetensors"
                _atomic(pi_path, lambda tmp: save_file(pi_part, tmp))
                manifest.pi_sha256 = _digest(pi_path)
            else:
                manifest.pi_sha256 = ""
        _atomic(directory / "profile.json", manifest.to_json)
        return manifest

    def load_adapters(self, path):
        source = Path(path)
        directory = source if source.is_dir() else source.parent
        profile = ProfileManifest.from_json(source if source.suffix == ".json" else directory / "profile.json")
        if profile.base_model != self.base_model_id or profile.base_revision != self.base_revision:
            raise ValueError("Adapter base model or revision mismatch")
        config = profile.resolved_config()
        if _geometry_key(config) != _geometry_key(self.loop_config):
            raise ValueError("Adapter architecture mismatch")

        if profile.adapter_sha256 and profile.adapter_sha256 == profile.pi_sha256:
            files = [(directory / "adapter.safetensors", profile.adapter_sha256, ("loop.", "pi."))]
        elif config.is_v2 and not profile.pi_sha256:
            if config.pi_enabled:
                raise ValueError("pi_enabled=True requires pi_sha256 in profile manifest")
            candidate = directory / "loop_adapter.safetensors"
            if not candidate.exists() and (directory / "adapter.safetensors").exists():
                candidate = directory / "adapter.safetensors"
            files = [(candidate, profile.adapter_sha256, ("loop.",))]
        else:
            files = [
                (directory / "loop_adapter.safetensors", profile.adapter_sha256, ("loop.",)),
                (directory / "pi_adapter.safetensors", profile.pi_sha256, ("pi.",)),
            ]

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
                if not torch.isfinite(v).all():
                    raise ValueError(f"Nonfinite adapter tensor {k}")
            updates.update(values)

        with torch.no_grad():
            for k, v in updates.items():
                target[k].copy_(v)
        self.loop_config, self.renderer_hash = config, profile.renderer_hash
        self._cache_owner = object()
        self._zero_versions.clear()
        return profile

    def export_pi_peft(self, out_dir):
        directory = Path(out_dir)
        c = self.loop_config
        if not self.pi.lora:
            raise ValueError("Cannot export Pi PEFT adapter when pi_lora_rank == 0")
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
        peft = dict(
            peft_type="LORA",
            task_type="CAUSAL_LM" if self.lm_head is not None else "FEATURE_EXTRACTION",
            base_model_name_or_path=self.base_model_id,
            inference_mode=True,
            r=c.pi_lora_rank,
            lora_alpha=c.pi_lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=list(QSA_PROJECTIONS),
            layers_to_transform=list(c.pi_qsa_layers),
            layers_pattern="layers",
        )
        if self.base_revision:
            peft["revision"] = self.base_revision
        _atomic(directory / "adapter_model.safetensors", lambda p: save_file(tensors, p, metadata={"format": "pt"}))
        _atomic(directory / "adapter_config.json", lambda p: p.write_text(json.dumps(peft, indent=2) + "\n"))
        return directory
