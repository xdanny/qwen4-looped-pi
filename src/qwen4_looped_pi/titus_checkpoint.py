"""Lossless validator and importer for Jason Titus canonical and Alesha v3 Qwen4 checkpoints.

Converts `looped-qwen4-exp-v1` (canonical) or `alesha-v3` (`version: 3`) safetensors plus
companion JSON metadata into native `qwen4_loop_pi_v2` (`loop_adapter.safetensors` +
`profile.json`) completely on CPU without allocating a 35B backbone.

References Jason Titus's `loopedqwen-next` (MIT License, see `LICENSES/Jason-Titus-MIT.txt`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .config import (
    BASE_MODEL,
    BASE_REVISION,
    GDN_PROJECTIONS,
    QSA_PROJECTIONS,
    SCHEMA_VERSION_V2,
    SHARED_EXPERT_SITES,
    TITUS_ROUTER_SITE,
    LoopedQwen4Config,
    ProfileManifest,
)


TITUS_35B_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
TITUS_35B_REVISION = "7b08957d6bf36562a825e3c248285c37f6c361b6"


def _file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        writer(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def is_alesha_v3_state_dict(tensors: dict[str, torch.Tensor]) -> bool:
    """Detect `alesha-pro` / `version: 3` safetensors key layout (`core_steps.*` / `coda.*`)."""
    return any(k.startswith("core_steps.") or k.startswith("coda.") for k in tensors)


def _normalize_cd_ref(raw_ref: Any) -> str:
    if not isinstance(raw_ref, str):
        raise ValueError(f"Unsupported loop_cd_ref {raw_ref!r}")
    if raw_ref == "prev":
        return "previous"
    if raw_ref in ("first", "previous"):
        return raw_ref
    raise ValueError(f"Unsupported loop_cd_ref {raw_ref!r}")


def _require_bool(val: Any, field: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"Field {field!r} must be a boolean, got {val!r}")
    return val


def _require_int(val: Any, field: str) -> int:
    if type(val) is not int:
        raise ValueError(f"Field {field!r} must be an integer, got {val!r}")
    return val


def _require_finite(val: Any, field: str) -> float:
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        raise ValueError(f"Field {field!r} must be a finite number, got {val!r}")
    return float(val)


def convert_alesha_to_canonical(
    raw_tensors: dict[str, torch.Tensor],
    *,
    core_start: int,
    core_end: int,
    hc_count: int,
    hidden_size: int,
    router_proj_subkey: str = TITUS_ROUTER_SITE,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Convert Alesha v3 (`core_steps.*`, `coda.*`, 1-centered norms, flat `[W]` gates)
    into canonical Titus keys (0-centered `[hc, D]` norms, `[hc, D]` / `[N, hc, D]` gates,
    and canonical `layers.{lid}.mlp.gate.lora_proj.*` router keys).
    """
    out: dict[str, torch.Tensor] = {}
    bridges: dict[str, torch.Tensor] = {}
    hc = int(hc_count)
    hd = int(hidden_size)
    width = hc * hd

    for k, t in raw_tensors.items():
        if k.startswith("dflash_bridges."):
            bridges[k] = t.detach().cpu().contiguous()
            continue

        if not t.is_floating_point():
            raise ValueError(f"Non-floating tensor {k!r} with dtype {t.dtype}")
        tf = t.detach().cpu().float()

        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = tf.contiguous()
            continue

        if k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            if tf.numel() != width:
                raise ValueError(f"Unexpected element count for {k!r}: {tf.numel()} != {width}")
            out[k] = (tf.reshape(hc, hd) - 1.0).contiguous()
            continue

        if k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            if tf.numel() != width:
                raise ValueError(f"Unexpected element count for {k!r}: {tf.numel()} != {width}")
            out[k] = tf.reshape(hc, hd).contiguous()
            continue

        if k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            if tf.numel() % width != 0 or tf.ndim not in (2, 3):
                raise ValueError(f"Unexpected shape for {k!r}: {tuple(tf.shape)}")
            out[k] = tf.reshape(tf.shape[0], hc, hd).contiguous()
            continue

        if k.startswith("core_steps."):
            parts = k.split(".")
            if len(parts) < 4:
                raise ValueError(f"Malformed Alesha core key {k!r}")
            step_idx = int(parts[1])
            lid = int(core_start) + step_idx
            if not (core_start <= lid < core_end):
                raise ValueError(f"Alesha key {k!r} maps to layer {lid} outside core [{core_start}, {core_end})")
            kind = parts[2]
            rest = ".".join(parts[3:])
            if kind == "mixer":
                pfx = f"cross_pass_mixers.{lid}."
                if rest == "norm.weight":
                    if tf.numel() != width:
                        raise ValueError(f"Unexpected element count for {k!r}: {tf.numel()} != {width}")
                    out[pfx + rest] = (tf.reshape(hc, hd) - 1.0).contiguous()
                elif rest in ("mix_a", "mix_b"):
                    out[pfx + rest] = tf.contiguous()
                elif rest in ("gamma", "delta_kappa"):
                    if tf.numel() != width:
                        raise ValueError(f"Unexpected element count for {k!r}: {tf.numel()} != {width}")
                    out[pfx + rest] = tf.reshape(hc, hd).contiguous()
                elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                    if tf.numel() % width != 0 or tf.ndim not in (2, 3):
                        raise ValueError(f"Unexpected shape for {k!r}: {tuple(tf.shape)}")
                    out[pfx + rest] = tf.reshape(tf.shape[0], hc, hd).contiguous()
                else:
                    raise ValueError(f"Unrecognized Alesha mixer key {k!r}")
            elif kind == "layer":
                if rest.startswith("mlp.gate.") and not rest.startswith(f"{router_proj_subkey}."):
                    leaf = rest[len("mlp.gate.") :]
                    out[f"layers.{lid}.{router_proj_subkey}.{leaf}"] = tf.contiguous()
                else:
                    out[f"layers.{lid}.{rest}"] = tf.contiguous()
            else:
                raise ValueError(f"Unrecognized Alesha core section {kind!r} in {k!r}")
            continue

        if k.startswith("coda."):
            parts = k.split(".")
            if len(parts) < 3:
                raise ValueError(f"Malformed Alesha coda key {k!r}")
            coda_idx = int(parts[1])
            lid = int(core_end) + coda_idx
            rest = ".".join(parts[2:])
            if rest.startswith("mlp.gate.") and not rest.startswith(f"{router_proj_subkey}."):
                leaf = rest[len("mlp.gate.") :]
                out[f"layers.{lid}.{router_proj_subkey}.{leaf}"] = tf.contiguous()
            else:
                out[f"layers.{lid}.{rest}"] = tf.contiguous()
            continue

        raise ValueError(f"Unrecognized Alesha tensor key {k!r}")

    return out, bridges


def convert_canonical_to_alesha(
    canonical_tensors: dict[str, torch.Tensor],
    *,
    core_start: int,
    core_end: int,
    router_proj_subkey: str = TITUS_ROUTER_SITE,
    dflash_bridges: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Exact inverse of `convert_alesha_to_canonical` (strips optional leading `loop.` prefix)."""
    out: dict[str, torch.Tensor] = {}
    for raw_k, t in canonical_tensors.items():
        k = raw_k[len("loop.") :] if raw_k.startswith("loop.") else raw_k
        tf = t.detach().cpu().float().contiguous()
        if k in ("workspace_entry.entry_a", "workspace_entry.entry_b"):
            out[k] = tf
        elif k in ("workspace_entry.norm_a.weight", "workspace_entry.norm_s.weight"):
            out[k] = (tf.reshape(-1) + 1.0).contiguous()
        elif k in ("workspace_entry.g_state_base", "workspace_entry.g_mix_base"):
            out[k] = tf.reshape(-1).contiguous()
        elif k in (
            "workspace_entry.g_state_pass",
            "workspace_entry.g_state_rem",
            "workspace_entry.g_mix_pass",
            "workspace_entry.g_mix_rem",
        ):
            out[k] = tf.reshape(tf.shape[0], -1).contiguous()
        elif k.startswith("cross_pass_mixers."):
            parts = k.split(".")
            lid = int(parts[1])
            step_idx = lid - int(core_start)
            rest = ".".join(parts[2:])
            pfx = f"core_steps.{step_idx}.mixer."
            if rest == "norm.weight":
                out[pfx + rest] = (tf.reshape(-1) + 1.0).contiguous()
            elif rest in ("gamma", "delta_kappa"):
                out[pfx + rest] = tf.reshape(-1).contiguous()
            elif rest in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                out[pfx + rest] = tf.reshape(tf.shape[0], -1).contiguous()
            else:
                out[pfx + rest] = tf
        elif k.startswith("layers."):
            parts = k.split(".")
            lid = int(parts[1])
            rest = ".".join(parts[2:])
            if rest.startswith(f"{router_proj_subkey}."):
                leaf = rest[len(f"{router_proj_subkey}.") :]
                rest_v3 = f"mlp.gate.{leaf}"
            else:
                rest_v3 = rest
            if int(core_start) <= lid < int(core_end):
                out[f"core_steps.{lid - int(core_start)}.layer.{rest_v3}"] = tf
            else:
                out[f"coda.{lid - int(core_end)}.{rest_v3}"] = tf
        else:
            raise ValueError(f"Unrecognized canonical Titus key {raw_k!r}")

    if dflash_bridges:
        for bk, bt in dflash_bridges.items():
            out[bk] = bt.detach().cpu().contiguous()
    return out


def _layer_site_dims(config: LoopedQwen4Config, text_config=None) -> tuple[set[int], dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    c = config
    d = c.hidden_size
    if text_config is None:
        qsa_layers = {i for i in range(c.num_hidden_layers) if (i + 1) % 4 == 0}
        q, kv, k, v, v_heads, experts, shared = 2 * d, d // 4, d, 2 * d, 32, 256, d // 4
    else:
        t = text_config
        qsa_layers = {i for i, kind in enumerate(t.layer_types) if kind != "linear_attention"}
        q = t.num_attention_heads * t.head_dim
        kv = t.num_key_value_heads * t.head_dim
        k = t.linear_num_key_heads * t.linear_key_head_dim
        v_heads = t.linear_num_value_heads
        v = v_heads * t.linear_value_head_dim
        experts, shared = t.num_experts, t.shared_expert_intermediate_size

    qsa_map = {
        "self_attn.q_proj": (2 * q, d),
        "self_attn.k_proj": (kv, d),
        "self_attn.v_proj": (kv, d),
        "self_attn.o_proj": (d, q),
        "mlp.shared_expert.gate_proj": (shared, d),
        "mlp.shared_expert.up_proj": (shared, d),
        "mlp.shared_expert.down_proj": (d, shared),
        TITUS_ROUTER_SITE: (experts, d),
    }
    gdn_map = {
        "linear_attn.in_proj_qkv": (2 * k + v, d),
        "linear_attn.in_proj_z": (v, d),
        "linear_attn.in_proj_a": (v_heads, d),
        "linear_attn.in_proj_b": (v_heads, d),
        "linear_attn.out_proj": (d, v),
        "mlp.shared_expert.gate_proj": (shared, d),
        "mlp.shared_expert.up_proj": (shared, d),
        "mlp.shared_expert.down_proj": (d, shared),
        TITUS_ROUTER_SITE: (experts, d),
    }
    return qsa_layers, qsa_map, gdn_map


def expected_v2_loop_shapes(
    config: LoopedQwen4Config,
    *,
    prefixed: bool = False,
    text_config=None,
) -> dict[str, tuple[int, ...]]:
    """Compute exact expected tensor shapes for a `qwen4_loop_pi_v2` (Titus) loop checkpoint."""
    if config.bridge_recipe != "titus":
        raise ValueError(f"Expected bridge_recipe='titus', got {config.bridge_recipe!r}")
    c = config
    pfx = "loop." if prefixed else ""
    hc, hd = c.hc_count, c.hidden_size
    width = hc * hd
    eff_entry_r = min(c.entry_rank, width)
    eff_mix_r = min(c.mixer_rank, width)
    extra = c.max_extra_passes if c.per_pass_conditioning else 0

    shapes: dict[str, tuple[int, ...]] = {
        f"{pfx}workspace_entry.norm_s.weight": (hc, hd),
        f"{pfx}workspace_entry.norm_a.weight": (hc, hd),
        f"{pfx}workspace_entry.entry_a": (eff_entry_r, 2 * width),
        f"{pfx}workspace_entry.entry_b": (width, eff_entry_r),
        f"{pfx}workspace_entry.g_state_base": (hc, hd),
        f"{pfx}workspace_entry.g_mix_base": (hc, hd),
    }
    if extra > 0:
        for name in ("g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"):
            shapes[f"{pfx}workspace_entry.{name}"] = (extra, hc, hd)

    for lid in c.mixer_layers:
        mp = f"{pfx}cross_pass_mixers.{lid}."
        shapes[f"{mp}norm.weight"] = (hc, hd)
        shapes[f"{mp}mix_a"] = (eff_mix_r, width)
        shapes[f"{mp}mix_b"] = (width, eff_mix_r)
        shapes[f"{mp}gamma"] = (hc, hd)
        shapes[f"{mp}delta_kappa"] = (hc, hd)
        if extra > 0:
            for name in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
                shapes[f"{mp}{name}"] = (extra, hc, hd)

    qsa_layers, qsa_map, gdn_map = _layer_site_dims(c, text_config=text_config)
    coda_end = c.core_end + c.coda_lora_layers
    for lid in range(c.core_start, coda_end):
        is_core = lid < c.core_end
        site_map = qsa_map if lid in qsa_layers else gdn_map
        base_rank = c.loop_lora_rank if is_core else c.coda_lora_rank
        router_rank = c.gate_lora_rank if is_core else c.coda_gate_lora_rank
        for site, (out_dim, in_dim) in site_map.items():
            rank = router_rank if site == TITUS_ROUTER_SITE else base_rank
            if rank <= 0:
                continue
            eff_r = min(rank, out_dim, in_dim)
            kp = f"{pfx}layers.{lid}.{site}."
            shapes[f"{kp}lora_a"] = (eff_r, in_dim)
            shapes[f"{kp}lora_b"] = (out_dim, eff_r)
            if is_core and extra > 0:
                shapes[f"{kp}pass_delta"] = (extra, eff_r)
                shapes[f"{kp}rem_delta"] = (extra, eff_r)
    return shapes


def validate_v2_loop_tensors(
    tensors: dict[str, torch.Tensor],
    config: LoopedQwen4Config,
    *,
    prefixed: bool = False,
    text_config=None,
) -> dict[str, int]:
    """Strictly validate tensor names, shapes, floating-point dtypes, paired A/B, and finiteness."""
    expected = expected_v2_loop_shapes(config, prefixed=prefixed, text_config=text_config)
    missing = sorted(set(expected) - set(tensors))
    unexpected = sorted(set(tensors) - set(expected))
    if missing:
        raise ValueError(f"Missing expected v2 adapter tensors ({len(missing)}): {missing[:5]}")
    if unexpected:
        raise ValueError(f"Unexpected v2 adapter tensors ({len(unexpected)}): {unexpected[:5]}")

    zero_b = 0
    nonzero_b = 0
    total_params = 0
    for key, exp_shape in expected.items():
        t = tensors[key]
        if not t.is_floating_point():
            raise ValueError(f"Invalid adapter tensor {key!r}: non-floating dtype {t.dtype}")
        if tuple(t.shape) != exp_shape:
            raise ValueError(
                f"Invalid adapter tensor {key!r}: shape {tuple(t.shape)} != expected {exp_shape}"
            )
        if not torch.isfinite(t).all():
            raise ValueError(f"Nonfinite values in adapter tensor {key!r}")
        total_params += t.numel()
        if key.endswith(".lora_b"):
            if bool(torch.count_nonzero(t)):
                nonzero_b += 1
            else:
                zero_b += 1
    return {
        "num_tensors": len(expected),
        "num_parameters": total_params,
        "zero_lora_b_sites": zero_b,
        "nonzero_lora_b_sites": nonzero_b,
    }


def resolve_titus_config(
    raw_tensors: dict[str, torch.Tensor],
    meta: dict[str, Any] | None = None,
    *,
    num_hidden_layers: int = 40,
    default_core_start: int = 12,
    default_core_end: int = 28,
    default_hc_count: int = 4,
    default_hidden_size: int = 2048,
    num_passes_override: int | None = None,
) -> tuple[LoopedQwen4Config, str]:
    """Parse companion JSON + tensor shapes into a validated `LoopedQwen4Config` (v2) and format tag.

    Crucial upstream rule: in Titus canonical / Alesha interchange, an ABSENT `delta_rms_match`
    means `False`. Explicit `True` or `False` is honored regardless of file version.
    """
    meta = dict(meta or {})
    lc_raw = meta.get("loop_config")
    if lc_raw is not None and not isinstance(lc_raw, dict):
        raise ValueError("Companion JSON 'loop_config' must be an object")
    lc = dict(lc_raw) if isinstance(lc_raw, dict) else dict(meta)

    alesha = is_alesha_v3_state_dict(raw_tensors) or meta.get("version") == 3 or lc.get("version") == 3
    source_format = "alesha-v3" if alesha else str(meta.get("format") or "looped-qwen4-exp-v1")

    # Infer geometry directly from tensor shapes first, then cross-check against companion JSON.
    if "workspace_entry.norm_s.weight" not in raw_tensors:
        raise ValueError("Missing required 'workspace_entry.norm_s.weight' tensor")
    nsw = raw_tensors["workspace_entry.norm_s.weight"]
    if nsw.ndim == 2:
        inferred_hc, inferred_hd = int(nsw.shape[0]), int(nsw.shape[1])
    elif nsw.ndim == 1:
        inferred_hc = _require_int(lc.get("hc_count", default_hc_count), "hc_count")
        if inferred_hc <= 0 or nsw.numel() % inferred_hc != 0:
            raise ValueError(f"Unsupported hc_count={inferred_hc} for norm_s.weight length {nsw.numel()}")
        inferred_hd = int(nsw.numel() // inferred_hc)
    else:
        raise ValueError(f"Unsupported workspace_entry.norm_s.weight shape {tuple(nsw.shape)}")

    hc_count = _require_int(lc.get("hc_count", inferred_hc), "hc_count")
    hidden_size = _require_int(lc.get("hidden_size", inferred_hd), "hidden_size")
    if hc_count != inferred_hc:
        raise ValueError(f"Conflicting hc_count: JSON={hc_count} vs tensor={inferred_hc}")
    if hidden_size != inferred_hd:
        raise ValueError(f"Conflicting hidden_size: JSON={hidden_size} vs tensor={inferred_hd}")

    if "workspace_entry.entry_a" not in raw_tensors:
        raise ValueError("Missing required 'workspace_entry.entry_a' tensor")
    inferred_entry_rank = int(raw_tensors["workspace_entry.entry_a"].shape[0])
    entry_rank = _require_int(lc.get("entry_rank", inferred_entry_rank), "entry_rank")
    if entry_rank != inferred_entry_rank:
        raise ValueError(f"Conflicting entry_rank: JSON={entry_rank} vs tensor={inferred_entry_rank}")

    if alesha:
        core_step_ids = sorted({int(k.split(".")[1]) for k in raw_tensors if k.startswith("core_steps.")})
        coda_step_ids = sorted({int(k.split(".")[1]) for k in raw_tensors if k.startswith("coda.")})
        mixer_step_ids = sorted(
            {int(k.split(".")[1]) for k in raw_tensors if k.startswith("core_steps.") and ".mixer." in k}
        )
        core_start = _require_int(lc.get("core_start", default_core_start), "core_start")
        inferred_core_end = core_start + (max(core_step_ids) + 1 if core_step_ids else (default_core_end - default_core_start))
        core_end = _require_int(lc.get("core_end", inferred_core_end), "core_end")
        inferred_mixer_layers = tuple(core_start + s for s in mixer_step_ids)
        inferred_coda_layers = (max(coda_step_ids) + 1) if coda_step_ids else 0
        mix_a_sample = next(
            (v for k, v in raw_tensors.items() if k.startswith("core_steps.") and k.endswith(".mixer.mix_a")),
            None,
        )
        core_lora_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("core_steps.") and ".layer." in k and k.endswith(".lora_a") and ".mlp.gate." not in k
            ),
            None,
        )
        coda_lora_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("coda.") and k.endswith(".lora_a") and ".mlp.gate." not in k
            ),
            None,
        )
        core_gate_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("core_steps.") and ".layer.mlp.gate." in k and k.endswith(".lora_a")
            ),
            None,
        )
        coda_gate_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("coda.") and ".mlp.gate." in k and k.endswith(".lora_a")
            ),
            None,
        )
    else:
        mixer_ids = sorted({int(k.split(".")[1]) for k in raw_tensors if k.startswith("cross_pass_mixers.")})
        layer_ids = sorted({int(k.split(".")[1]) for k in raw_tensors if k.startswith("layers.")})
        core_layer_ids = sorted(
            {int(k.split(".")[1]) for k in raw_tensors if k.startswith("layers.") and k.endswith(".pass_delta")}
        )
        core_start = _require_int(
            lc.get("core_start", min(core_layer_ids) if core_layer_ids else default_core_start),
            "core_start",
        )
        core_end = _require_int(
            lc.get("core_end", (max(core_layer_ids) + 1) if core_layer_ids else default_core_end),
            "core_end",
        )
        inferred_mixer_layers = tuple(mixer_ids)
        coda_ids = [lid for lid in layer_ids if lid >= core_end]
        inferred_coda_layers = (max(coda_ids) - core_end + 1) if coda_ids else 0
        mix_a_sample = next(
            (v for k, v in raw_tensors.items() if k.startswith("cross_pass_mixers.") and k.endswith(".mix_a")),
            None,
        )
        core_lora_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("layers.")
                and core_start <= int(k.split(".")[1]) < core_end
                and k.endswith(".lora_a")
                and ".mlp.gate." not in k
            ),
            None,
        )
        coda_lora_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("layers.")
                and int(k.split(".")[1]) >= core_end
                and k.endswith(".lora_a")
                and ".mlp.gate." not in k
            ),
            None,
        )
        core_gate_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("layers.")
                and core_start <= int(k.split(".")[1]) < core_end
                and ".mlp.gate." in k
                and k.endswith(".lora_a")
            ),
            None,
        )
        coda_gate_sample = next(
            (
                v
                for k, v in raw_tensors.items()
                if k.startswith("layers.")
                and int(k.split(".")[1]) >= core_end
                and ".mlp.gate." in k
                and k.endswith(".lora_a")
            ),
            None,
        )

    if mix_a_sample is None:
        raise ValueError("Missing cross-pass mixer weights (mix_a)")
    inferred_mixer_rank = int(mix_a_sample.shape[0])
    mixer_rank = _require_int(lc.get("mixer_rank", inferred_mixer_rank), "mixer_rank")
    if mixer_rank != inferred_mixer_rank:
        raise ValueError(f"Conflicting mixer_rank: JSON={mixer_rank} vs tensor={inferred_mixer_rank}")

    if "mixer_layers" in lc:
        json_mixers = tuple(_require_int(x, "mixer_layers") for x in lc["mixer_layers"])
        if inferred_mixer_layers and json_mixers != inferred_mixer_layers:
            raise ValueError(f"Conflicting mixer_layers: JSON={json_mixers} vs tensors={inferred_mixer_layers}")
        mixer_layers = json_mixers
    else:
        mixer_layers = inferred_mixer_layers

    has_pass_tables = "workspace_entry.g_state_pass" in raw_tensors
    per_pass_conditioning = _require_bool(
        lc.get("per_pass_conditioning", has_pass_tables), "per_pass_conditioning"
    )
    if per_pass_conditioning != has_pass_tables:
        raise ValueError(
            f"Conflicting per_pass_conditioning: JSON={per_pass_conditioning} vs pass tables present={has_pass_tables}"
        )
    inferred_extra = int(raw_tensors["workspace_entry.g_state_pass"].shape[0]) if has_pass_tables else 0
    max_passes = _require_int(
        lc.get("max_passes", (inferred_extra + 1) if has_pass_tables else 8), "max_passes"
    )
    max_extra_passes = _require_int(lc.get("max_extra_passes", inferred_extra), "max_extra_passes")
    if has_pass_tables and max_extra_passes != inferred_extra:
        raise ValueError(
            f"Conflicting max_extra_passes: JSON={max_extra_passes} vs tensor rows={inferred_extra}"
        )
    if "max_trained_passes" in lc:
        max_trained_passes = _require_int(lc["max_trained_passes"], "max_trained_passes")
    elif "T_max" in meta:
        max_trained_passes = _require_int(meta["T_max"], "T_max")
    elif "T_max" in lc:
        max_trained_passes = _require_int(lc["T_max"], "T_max")
    else:
        max_trained_passes = 3

    inferred_core_rank = int(core_lora_sample.shape[0]) if core_lora_sample is not None else 0
    inferred_coda_rank = int(coda_lora_sample.shape[0]) if coda_lora_sample is not None else 0
    inferred_gate_rank = int(core_gate_sample.shape[0]) if core_gate_sample is not None else 0
    inferred_coda_gate_rank = int(coda_gate_sample.shape[0]) if coda_gate_sample is not None else 0

    loop_lora_rank = _require_int(lc.get("lora_rank", lc.get("loop_lora_rank", inferred_core_rank)), "lora_rank")
    if loop_lora_rank != inferred_core_rank:
        raise ValueError(f"Conflicting lora_rank: JSON={loop_lora_rank} vs tensor={inferred_core_rank}")

    coda_lora_rank = _require_int(lc.get("coda_lora_rank", inferred_coda_rank), "coda_lora_rank")
    if coda_lora_rank != inferred_coda_rank and inferred_coda_layers > 0:
        raise ValueError(f"Conflicting coda_lora_rank: JSON={coda_lora_rank} vs tensor={inferred_coda_rank}")
    if inferred_coda_layers == 0 and coda_lora_sample is None:
        coda_lora_rank = 0

    coda_lora_layers = _require_int(lc.get("coda_lora_layers", inferred_coda_layers), "coda_lora_layers")
    if coda_lora_layers != inferred_coda_layers and (inferred_coda_rank > 0 or inferred_coda_gate_rank > 0):
        raise ValueError(
            f"Conflicting coda_lora_layers: JSON={coda_lora_layers} vs tensors={inferred_coda_layers}"
        )

    if "gate_lora_rank" in lc:
        gate_lora_rank = _require_int(lc["gate_lora_rank"], "gate_lora_rank")
    elif "router_lora_rank" in lc:
        gate_lora_rank = _require_int(lc["router_lora_rank"], "router_lora_rank")
    else:
        gate_lora_rank = inferred_gate_rank
    if gate_lora_rank != inferred_gate_rank:
        raise ValueError(f"Conflicting gate_lora_rank: JSON={gate_lora_rank} vs tensor={inferred_gate_rank}")

    if "coda_gate_lora_rank" in lc:
        coda_gate_lora_rank = _require_int(lc["coda_gate_lora_rank"], "coda_gate_lora_rank")
    elif "coda_router_lora_rank" in lc:
        coda_gate_lora_rank = _require_int(lc["coda_router_lora_rank"], "coda_router_lora_rank")
    else:
        coda_gate_lora_rank = inferred_coda_gate_rank
    if coda_gate_lora_rank != inferred_coda_gate_rank:
        raise ValueError(
            f"Conflicting coda_gate_lora_rank: JSON={coda_gate_lora_rank} vs tensor={inferred_coda_gate_rank}"
        )

    loop_lora_alpha = _require_finite(lc.get("lora_alpha", lc.get("loop_lora_alpha", 32.0)), "lora_alpha")

    # Schema-specific defaults for absent fields (CRITICAL: absent delta_rms_match == False!)
    delta_rms_match = _require_bool(lc.get("delta_rms_match", False), "delta_rms_match")
    default_s_hat = "mul_ref_rms" if alesha else "rms_match"
    default_mixer_src = "core_exit" if alesha else "layer_tap"
    default_cd_rms_mode = "global" if alesha else "per_stream"
    default_cd_ref = "previous" if alesha else "first"

    s_hat_mode = str(lc.get("s_hat_mode", default_s_hat))
    mixer_source = str(lc.get("mixer_source", default_mixer_src))
    loop_cd_rms_mode = str(lc.get("loop_cd_rms_mode", default_cd_rms_mode))
    loop_cd_ref = _normalize_cd_ref(lc.get("loop_cd_ref", default_cd_ref))
    loop_cd_omega = _require_finite(lc.get("loop_cd_omega", 0.0), "loop_cd_omega")
    loop_cd_rms_match = _require_bool(lc.get("loop_cd_rms_match", True), "loop_cd_rms_match")
    anchor_dropout = _require_finite(lc.get("anchor_dropout", 0.0), "anchor_dropout")
    resolved_num_layers = _require_int(lc.get("num_hidden_layers", num_hidden_layers), "num_hidden_layers")
    num_passes = _require_int(
        num_passes_override if num_passes_override is not None else lc.get("num_passes", 3),
        "num_passes",
    )

    config = LoopedQwen4Config(
        schema_version=SCHEMA_VERSION_V2,
        bridge_recipe="titus",
        hidden_size=hidden_size,
        hc_count=hc_count,
        num_hidden_layers=resolved_num_layers,
        core_start=core_start,
        core_end=core_end,
        early_coda_end=core_end + coda_lora_layers,
        tap_layers=None,
        mixer_layers=mixer_layers,
        mixer_source=mixer_source,
        s_hat_mode=s_hat_mode,
        delta_rms_match=delta_rms_match,
        per_pass_conditioning=per_pass_conditioning,
        entry_rank=entry_rank,
        mixer_rank=mixer_rank,
        max_passes=max_passes,
        max_trained_passes=max_trained_passes,
        max_extra_passes=max_extra_passes,
        loop_lora_rank=loop_lora_rank,
        loop_lora_alpha=loop_lora_alpha,
        coda_lora_rank=coda_lora_rank,
        coda_lora_layers=coda_lora_layers,
        gate_lora_rank=gate_lora_rank,
        coda_gate_lora_rank=coda_gate_lora_rank,
        pi_qsa_layers=(),
        pi_lora_rank=0,
        pi_lora_alpha=0.0,
        pi_enabled=False,
        pi_pass_mode="final_pass_only",
        num_passes=num_passes,
        control_t1=False,
        anchor_only=False,
        anchor_dropout=anchor_dropout,
        force_carry=False,
        carry_suppressed=False,
        loop_cd_omega=loop_cd_omega,
        loop_cd_ref=loop_cd_ref,
        loop_cd_rms_match=loop_cd_rms_match,
        loop_cd_rms_mode=loop_cd_rms_mode,
        loop_cd_outlier_thresh=0.0,
        loop_cd_guard_tool_calls=False,
    )
    return config, source_format


def import_titus_checkpoint(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    meta_path: str | Path | None = None,
    base_model: str = BASE_MODEL,
    base_revision: str = BASE_REVISION,
    source_repo: str = "",
    source_revision: str = "",
    renderer_hash: str = "",
    num_hidden_layers: int = 40,
    num_passes: int | None = None,
    verify_sha256: bool = True,
    text_config=None,
) -> dict[str, Any]:
    """Validate and losslessly import a Titus canonical or Alesha checkpoint into `qwen4_loop_pi_v2`.

    Does NOT allocate any backbone weights. Writes `loop_adapter.safetensors` and `profile.json`
    atomically into `out_dir`.
    """
    src = Path(input_path)
    if src.is_dir():
        for name in ("ckpt_best.safetensors", "ckpt_final.safetensors"):
            cand = src / name
            if cand.is_file():
                src = cand
                break
        else:
            sfs = sorted(src.glob("*.safetensors"))
            if len(sfs) != 1:
                raise ValueError(f"Expected one .safetensors file in {src}, found {len(sfs)}")
            src = sfs[0]
    if not src.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {src}")

    companion = Path(meta_path) if meta_path is not None else src.with_suffix(".json")
    meta: dict[str, Any] = {}
    if companion.is_file():
        meta = json.loads(companion.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Companion JSON {companion} must be a JSON object")

    source_sha = _file_sha256(src)
    if verify_sha256 and "sha256" in meta:
        expected_sha = str(meta["sha256"])
        if source_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {src.name}: expected {expected_sha}, got {source_sha}"
            )

    with safe_open(str(src), framework="pt", device="cpu") as sf:
        file_metadata = dict(sf.metadata() or {})
    raw_tensors = load_file(str(src), device="cpu")

    config, source_format = resolve_titus_config(
        raw_tensors,
        meta,
        num_hidden_layers=num_hidden_layers,
        num_passes_override=num_passes,
    )

    dflash_bridges: dict[str, torch.Tensor] = {}
    if is_alesha_v3_state_dict(raw_tensors):
        canonical, dflash_bridges = convert_alesha_to_canonical(
            raw_tensors,
            core_start=config.core_start,
            core_end=config.core_end,
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
        )
    else:
        canonical = {}
        for k, v in raw_tensors.items():
            if k.startswith("dflash_bridges."):
                dflash_bridges[k] = v.detach().cpu().contiguous()
            else:
                canonical[k] = v.detach().cpu().contiguous()

    validation_stats = validate_v2_loop_tensors(canonical, config, prefixed=False, text_config=text_config)
    prefixed_tensors = {f"loop.{k}": v.contiguous() for k, v in canonical.items()}

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    loop_file = out_path / "loop_adapter.safetensors"
    _atomic_write(
        loop_file,
        lambda tmp: save_file(
            prefixed_tensors,
            str(tmp),
            metadata={"schema_version": SCHEMA_VERSION_V2, "source_format": source_format},
        ),
    )
    converted_sha = _file_sha256(loop_file)

    provenance = {
        "source_file": src.name,
        "source_format": source_format,
        "source_file_metadata": file_metadata,
        "source_sha256": source_sha,
        "converted_sha256": converted_sha,
        "source_repo": source_repo,
        "source_revision": source_revision,
        "step": meta.get("step"),
        "has_dflash_bridges": bool(dflash_bridges),
        "dflash_bridge_keys": sorted(dflash_bridges.keys()),
        **validation_stats,
    }
    manifest = ProfileManifest.from_config(
        config,
        base_model=base_model,
        base_revision=base_revision,
        adapter_sha256=converted_sha,
        pi_sha256="",
        renderer_hash=renderer_hash,
        source_provenance=provenance,
    )
    _atomic_write(out_path / "profile.json", manifest.to_json)

    return {
        "out_dir": str(out_path),
        "loop_adapter": str(loop_file),
        "profile": str(out_path / "profile.json"),
        "schema_version": SCHEMA_VERSION_V2,
        "source_format": source_format,
        "source_sha256": source_sha,
        "converted_sha256": converted_sha,
        "config": config.to_manifest_dict(),
        **validation_stats,
    }
