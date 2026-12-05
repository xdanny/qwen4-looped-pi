"""Architecture and on-disk policy identity for the Qwen4 text adapter."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


SCHEMA_VERSION = "qwen4_loop_pi_v1"
SCHEMA_VERSION_V1 = "qwen4_loop_pi_v1"
SCHEMA_VERSION_V2 = "qwen4_loop_pi_v2"
SUPPORTED_SCHEMAS = (SCHEMA_VERSION_V1, SCHEMA_VERSION_V2)

BASE_MODEL = "Qwen/Qwen4-35B-A3B"
BASE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
FP8_MODEL = BASE_MODEL + "-FP8"
FP8_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"

# Loop site names are the dotted paths on the physical HF decoder layer.
# Pi site names are relative to that layer's self_attn module.
QSA_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
GDN_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
SHARED_EXPERT_SITES = tuple(
    f"mlp.shared_expert.{projection}_proj" for projection in ("gate", "up", "down")
)
MLP_SITES = ("mlp.gate",) + SHARED_EXPERT_SITES
TITUS_ROUTER_SITE = "mlp.gate.lora_proj"

_V1_CONFIG_FIELDS = (
    "hidden_size",
    "hc_count",
    "num_hidden_layers",
    "core_start",
    "core_end",
    "early_coda_end",
    "tap_layers",
    "pi_qsa_layers",
    "entry_rank",
    "mixer_rank",
    "loop_lora_rank",
    "loop_lora_alpha",
    "pi_lora_rank",
    "pi_lora_alpha",
    "num_passes",
    "pi_enabled",
    "loop_cd_omega",
    "loop_cd_ref",
    "loop_cd_rms_match",
    "carry_suppressed",
)

_V1_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "base_model",
        "base_revision",
        "num_passes",
        "pi_enabled",
        "loop_cd_omega",
        "loop_cd_ref",
        "loop_cd_rms_match",
        "loop_config",
        "adapter_sha256",
        "pi_sha256",
        "renderer_hash",
        "quantized_checkpoint",
        "quantized_checkpoint_revision",
    }
)

_V2_SHARED_FIELDS = (
    "schema_version",
    "bridge_recipe",
    "num_passes",
    "pi_enabled",
    "pi_pass_mode",
    "control_t1",
    "anchor_only",
    "force_carry",
    "carry_suppressed",
    "mixer_source",
    "s_hat_mode",
    "delta_rms_match",
    "per_pass_conditioning",
    "max_passes",
    "max_trained_passes",
    "max_extra_passes",
    "loop_cd_omega",
    "loop_cd_ref",
    "loop_cd_rms_match",
    "loop_cd_rms_mode",
    "loop_cd_outlier_thresh",
    "loop_cd_guard_tool_calls",
)


def _is_int(value) -> bool:
    return type(value) is int


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _default_v1_loop_config() -> dict:
    return LoopedQwen4Config().to_manifest_dict()


@dataclass(frozen=True)
class LoopedQwen4Config:
    hidden_size: int = 2048
    hc_count: int = 4
    num_hidden_layers: int = 40
    core_start: int = 12
    core_end: int = 28
    early_coda_end: int | None = None
    tap_layers: tuple[int, ...] | None = None
    pi_qsa_layers: tuple[int, ...] = (15, 19, 23, 27, 31)
    entry_rank: int = 128
    mixer_rank: int = 64
    loop_lora_rank: int = 16
    loop_lora_alpha: float = 32.0
    pi_lora_rank: int = 32
    pi_lora_alpha: float = 64.0
    num_passes: int = 2
    pi_enabled: bool = True
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    carry_suppressed: bool = False
    # v2 (`qwen4_loop_pi_v2`) architecture & runtime policy fields
    schema_version: str = SCHEMA_VERSION_V1
    bridge_recipe: str = "pi_v1_selectors"
    mixer_layers: tuple[int, ...] | None = None
    mixer_source: str = "layer_tap"
    s_hat_mode: str = "rms_match"
    delta_rms_match: bool = True
    per_pass_conditioning: bool = True
    max_passes: int = 8
    max_trained_passes: int = 3
    max_extra_passes: int = 3
    coda_lora_rank: int | None = None
    coda_lora_layers: int | None = None
    gate_lora_rank: int | None = None
    coda_gate_lora_rank: int | None = None
    pi_pass_mode: str = "all_passes"
    control_t1: bool = False
    anchor_only: bool = False
    anchor_dropout: float = 0.0
    force_carry: bool = False
    loop_cd_rms_mode: str = "per_stream"
    loop_cd_outlier_thresh: float = 0.0
    loop_cd_guard_tool_calls: bool = False

    def __post_init__(self):
        if self.schema_version not in SUPPORTED_SCHEMAS:
            raise ValueError(f"Unsupported adapter schema {self.schema_version!r}")
        is_v1 = self.schema_version == SCHEMA_VERSION_V1

        if self.bridge_recipe not in ("pi_v1_selectors", "titus"):
            raise ValueError(f"Unsupported bridge_recipe {self.bridge_recipe!r}")
        if is_v1 and self.bridge_recipe != "pi_v1_selectors":
            raise ValueError("qwen4_loop_pi_v1 requires bridge_recipe='pi_v1_selectors'")

        # Sync tap_layers and mixer_layers while validating agreement if both are passed.
        if self.tap_layers is None and self.mixer_layers is None:
            resolved_mixers = (15, 19, 23, 27)
        elif self.tap_layers is None:
            resolved_mixers = tuple(self.mixer_layers)
        elif self.mixer_layers is None:
            resolved_mixers = tuple(self.tap_layers)
        else:
            taps = tuple(self.tap_layers)
            mixers = tuple(self.mixer_layers)
            if taps != mixers:
                raise ValueError(f"tap_layers {taps} and mixer_layers {mixers} disagree")
            resolved_mixers = mixers
        if any(not _is_int(i) for i in resolved_mixers):
            raise ValueError("mixer_layers / tap_layers must contain integers")
        object.__setattr__(self, "tap_layers", resolved_mixers)
        object.__setattr__(self, "mixer_layers", resolved_mixers)

        pi_layers = tuple(self.pi_qsa_layers)
        if any(not _is_int(i) for i in pi_layers):
            raise ValueError("pi_qsa_layers must contain integers")
        object.__setattr__(self, "pi_qsa_layers", pi_layers)

        # Resolve Coda LoRA span / early_coda_end consistently across v1 and v2.
        if is_v1:
            early_coda = 32 if self.early_coda_end is None else self.early_coda_end
            coda_layers = (early_coda - self.core_end) if self.coda_lora_layers is None else self.coda_lora_layers
            if early_coda != self.core_end + coda_layers:
                raise ValueError("early_coda_end must equal core_end + coda_lora_layers")
            coda_rank = self.loop_lora_rank if self.coda_lora_rank is None else self.coda_lora_rank
            gate_rank = self.loop_lora_rank if self.gate_lora_rank is None else self.gate_lora_rank
            coda_gate_rank = (
                self.loop_lora_rank if self.coda_gate_lora_rank is None else self.coda_gate_lora_rank
            )
        else:
            if self.early_coda_end is None and self.coda_lora_layers is None:
                coda_layers = 0
                early_coda = self.core_end
            elif self.coda_lora_layers is None:
                early_coda = self.early_coda_end
                coda_layers = early_coda - self.core_end
            elif self.early_coda_end is None:
                coda_layers = self.coda_lora_layers
                early_coda = self.core_end + coda_layers
            else:
                early_coda = self.early_coda_end
                coda_layers = self.coda_lora_layers
                if early_coda != self.core_end + coda_layers:
                    raise ValueError(
                        f"early_coda_end ({early_coda}) must equal core_end + coda_lora_layers "
                        f"({self.core_end + coda_layers})"
                    )
            coda_rank = 0 if self.coda_lora_rank is None else self.coda_lora_rank
            gate_rank = 0 if self.gate_lora_rank is None else self.gate_lora_rank
            coda_gate_rank = 0 if self.coda_gate_lora_rank is None else self.coda_gate_lora_rank

        object.__setattr__(self, "early_coda_end", early_coda)
        object.__setattr__(self, "coda_lora_layers", coda_layers)
        object.__setattr__(self, "coda_lora_rank", coda_rank)
        object.__setattr__(self, "gate_lora_rank", gate_rank)
        object.__setattr__(self, "coda_gate_lora_rank", coda_gate_rank)

        # Validate integer geometry & ranks.
        int_fields = (
            self.hidden_size,
            self.hc_count,
            self.num_hidden_layers,
            self.core_start,
            self.core_end,
            self.early_coda_end,
            self.entry_rank,
            self.mixer_rank,
            self.loop_lora_rank,
            self.coda_lora_rank,
            self.coda_lora_layers,
            self.gate_lora_rank,
            self.coda_gate_lora_rank,
            self.pi_lora_rank,
            self.max_passes,
            self.max_trained_passes,
            self.max_extra_passes,
        )
        if any(not _is_int(v) for v in int_fields):
            raise ValueError("Geometry, horizon, and rank fields must be integers")
        if not 0 <= self.core_start < self.core_end <= self.early_coda_end <= self.num_hidden_layers:
            raise ValueError("Invalid Prelude, Core or Coda boundaries")
        if min(self.hidden_size, self.hc_count, self.entry_rank, self.mixer_rank) <= 0:
            raise ValueError("Dimensions and bridge ranks must be positive")
        if is_v1:
            if min(self.loop_lora_rank, self.pi_lora_rank) <= 0:
                raise ValueError("Dimensions and ranks must be positive")
        else:
            if min(
                self.loop_lora_rank,
                self.coda_lora_rank,
                self.coda_lora_layers,
                self.gate_lora_rank,
                self.coda_gate_lora_rank,
                self.pi_lora_rank,
            ) < 0:
                raise ValueError("LoRA ranks and coda_lora_layers must be non-negative")
            if self.pi_enabled and self.pi_lora_rank <= 0:
                raise ValueError("pi_enabled=True requires positive pi_lora_rank")

        # Layer list range checks.
        if len(set(resolved_mixers)) != len(resolved_mixers) or any(
            i not in range(self.core_start, self.core_end) for i in resolved_mixers
        ):
            raise ValueError("Invalid or duplicate layer in tap_layers / mixer_layers")
        pi_upper = self.early_coda_end if is_v1 else self.num_hidden_layers
        if len(set(pi_layers)) != len(pi_layers) or any(i not in range(self.core_start, pi_upper) for i in pi_layers):
            raise ValueError("Invalid or duplicate layer in pi_qsa_layers")

        # Horizon checks.
        if self.max_passes < 2 or self.max_trained_passes < 2 or self.max_extra_passes < 0:
            raise ValueError("Invalid max_passes, max_trained_passes, or max_extra_passes")
        if not is_v1 and self.per_pass_conditioning and self.max_extra_passes < 1:
            raise ValueError("per_pass_conditioning=True requires max_extra_passes >= 1")
        if not _is_int(self.num_passes):
            raise ValueError("num_passes must be an integer")
        if is_v1:
            if self.num_passes not in (1, 2, 3):
                raise ValueError("num_passes must be 1, 2 or 3")
        elif not 1 <= self.num_passes <= self.max_passes:
            raise ValueError(f"num_passes must be in [1, {self.max_passes}], got {self.num_passes}")

        # Booleans.
        bool_values = (
            self.pi_enabled,
            self.carry_suppressed,
            self.loop_cd_rms_match,
            self.delta_rms_match,
            self.per_pass_conditioning,
            self.control_t1,
            self.anchor_only,
            self.force_carry,
            self.loop_cd_guard_tool_calls,
        )
        if any(type(x) is not bool for x in bool_values):
            raise ValueError("Pi, carry suppression, control, ablation and RMS flags require booleans")

        # Enums & finite scalars.
        if self.mixer_source not in ("layer_tap", "core_exit"):
            raise ValueError(f"Unsupported mixer_source {self.mixer_source!r}")
        if self.s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"Unsupported s_hat_mode {self.s_hat_mode!r}")
        if self.pi_pass_mode not in ("all_passes", "final_pass_only"):
            raise ValueError(f"Unsupported pi_pass_mode {self.pi_pass_mode!r}")
        if self.loop_cd_ref not in ("first", "previous") or not _is_number(self.loop_cd_omega):
            raise ValueError("LoopCD needs a finite omega and a first or previous reference")
        if self.loop_cd_rms_mode not in ("per_stream", "global"):
            raise ValueError(f"Unsupported loop_cd_rms_mode {self.loop_cd_rms_mode!r}")
        if not _is_number(self.loop_cd_outlier_thresh) or float(self.loop_cd_outlier_thresh) < 0.0:
            raise ValueError("loop_cd_outlier_thresh must be a finite non-negative number")
        if not _is_number(self.anchor_dropout) or not (0.0 <= float(self.anchor_dropout) < 1.0):
            raise ValueError("anchor_dropout must be in [0.0, 1.0)")
        if not _is_number(self.loop_lora_alpha) or float(self.loop_lora_alpha) < 0.0:
            raise ValueError("loop_lora_alpha must be a finite non-negative number")
        if not _is_number(self.pi_lora_alpha) or float(self.pi_lora_alpha) < 0.0:
            raise ValueError("pi_lora_alpha must be a finite non-negative number")

    @property
    def is_v2(self) -> bool:
        return self.schema_version == SCHEMA_VERSION_V2

    @property
    def has_loop_loras(self) -> bool:
        if not self.is_v2:
            return True
        return bool(
            self.loop_lora_rank > 0
            or self.gate_lora_rank > 0
            or (self.coda_lora_layers > 0 and (self.coda_lora_rank > 0 or self.coda_gate_lora_rank > 0))
        )

    def pass_slots(self, pass_idx: int, num_passes: int | None = None) -> tuple[int, int]:
        """Return clamped `(j, k)` slot indices for 1-based extra pass `p in 2..T`."""
        total = self.num_passes if num_passes is None else int(num_passes)
        if not (2 <= pass_idx <= total):
            raise ValueError(f"Extra pass index {pass_idx} invalid for num_passes={total}")
        if self.max_extra_passes <= 0:
            return 0, 0
        cap = min(self.max_extra_passes - 1, max(self.max_trained_passes - 2, 0))
        return min(pass_idx - 2, cap), min(total - pass_idx, cap)

    def to_manifest_dict(self) -> dict:
        full = asdict(self)
        if self.schema_version == SCHEMA_VERSION_V1:
            return {k: full[k] for k in _V1_CONFIG_FIELDS}
        return full

    @classmethod
    def v42(cls, **overrides) -> "LoopedQwen4Config":
        """Canonical Open-Channel v4.2-Pi (`qwen4_loop_pi_v2`) Zero-LoRA Phase A default config."""
        defaults = dict(
            schema_version=SCHEMA_VERSION_V2,
            bridge_recipe="titus",
            hidden_size=2048,
            hc_count=4,
            num_hidden_layers=40,
            core_start=12,
            core_end=28,
            early_coda_end=None,
            tap_layers=None,
            mixer_layers=(15, 19, 23, 27),
            pi_qsa_layers=(15, 19, 23, 27, 31),
            entry_rank=128,
            mixer_rank=128,
            mixer_source="core_exit",
            s_hat_mode="mul_ref_rms",
            delta_rms_match=True,
            per_pass_conditioning=True,
            max_passes=8,
            max_trained_passes=3,
            max_extra_passes=3,
            loop_lora_rank=0,
            loop_lora_alpha=32.0,
            coda_lora_rank=0,
            coda_lora_layers=0,
            gate_lora_rank=0,
            coda_gate_lora_rank=0,
            pi_lora_rank=32,
            pi_lora_alpha=64.0,
            pi_pass_mode="final_pass_only",
            num_passes=3,
            pi_enabled=False,
            control_t1=False,
            anchor_only=False,
            anchor_dropout=0.0,
            force_carry=False,
            carry_suppressed=False,
            loop_cd_omega=0.0,
            loop_cd_ref="first",
            loop_cd_rms_match=True,
            loop_cd_rms_mode="per_stream",
            loop_cd_outlier_thresh=0.0,
            loop_cd_guard_tool_calls=False,
        )
        # If caller explicitly overrides tap_layers without mixer_layers, avoid conflict.
        if "tap_layers" in overrides and "mixer_layers" not in overrides:
            defaults["mixer_layers"] = None
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def for_recipe(cls, recipe: str, **overrides) -> "LoopedQwen4Config":
        key = str(recipe).strip().lower()
        if key in ("v1", "qwen4_loop_pi_v1"):
            return cls(**overrides)
        if key in ("v4.2", "v42", "v2", "qwen4_loop_pi_v2"):
            return cls.v42(**overrides)
        raise ValueError(f"Unsupported loop recipe {recipe!r}; expected 'v1' or 'v4.2'")


_CONFIG_FIELD_NAMES = frozenset(f.name for f in fields(LoopedQwen4Config))


@dataclass
class ProfileManifest:
    schema_version: str = SCHEMA_VERSION
    base_model: str = BASE_MODEL
    base_revision: str = BASE_REVISION
    num_passes: int = 2
    pi_enabled: bool = True
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    loop_config: dict = field(default_factory=_default_v1_loop_config)
    adapter_sha256: str = ""
    pi_sha256: str = ""
    renderer_hash: str = ""
    quantized_checkpoint: str | None = None
    quantized_checkpoint_revision: str | None = None
    # Optional v2 (`qwen4_loop_pi_v2`) top-level resolved policy & provenance fields
    bridge_recipe: str | None = None
    pi_pass_mode: str | None = None
    control_t1: bool | None = None
    anchor_only: bool | None = None
    force_carry: bool | None = None
    carry_suppressed: bool | None = None
    mixer_source: str | None = None
    s_hat_mode: str | None = None
    delta_rms_match: bool | None = None
    per_pass_conditioning: bool | None = None
    max_passes: int | None = None
    max_trained_passes: int | None = None
    max_extra_passes: int | None = None
    loop_cd_rms_mode: str | None = None
    loop_cd_outlier_thresh: float | None = None
    loop_cd_guard_tool_calls: bool | None = None
    source_provenance: dict | None = None

    def __post_init__(self):
        if self.schema_version not in SUPPORTED_SCHEMAS:
            raise ValueError(f"Unsupported adapter schema {self.schema_version!r}")
        if not isinstance(self.loop_config, dict):
            raise ValueError("loop_config must be a mapping")
        if self.schema_version == SCHEMA_VERSION_V1:
            v2_only = [
                f.name
                for f in fields(self)
                if f.name not in _V1_MANIFEST_FIELDS and getattr(self, f.name) is not None
            ]
            if v2_only:
                raise ValueError(f"qwen4_loop_pi_v1 manifest does not accept v2 fields: {sorted(v2_only)}")
            unknown_cfg = set(self.loop_config) - set(_V1_CONFIG_FIELDS)
            if unknown_cfg:
                raise ValueError(f"Unknown qwen4_loop_pi_v1 loop_config fields: {sorted(unknown_cfg)}")
            if not _is_int(self.num_passes) or self.num_passes not in (1, 2, 3):
                raise ValueError("num_passes must be 1, 2 or 3")
            if any(type(x) is not bool for x in (self.pi_enabled, self.loop_cd_rms_match)):
                raise ValueError("Manifest flags must be booleans")
            if self.loop_cd_ref not in ("first", "previous") or not _is_number(self.loop_cd_omega):
                raise ValueError("Invalid LoopCD reference or omega")
            # JSON arrays become tuples in the architecture object, including on first construction.
            self.loop_config = LoopedQwen4Config(**self.loop_config).to_manifest_dict()
            return

        # v2 (`qwen4_loop_pi_v2`): validate unknown fields and top-level vs nested agreement.
        unknown_cfg = set(self.loop_config) - _CONFIG_FIELD_NAMES
        if unknown_cfg:
            raise ValueError(f"Unknown qwen4_loop_pi_v2 loop_config fields: {sorted(unknown_cfg)}")
        merged = dict(self.loop_config)
        for key in _V2_SHARED_FIELDS:
            top_val = getattr(self, key)
            if top_val is None:
                continue
            if key in merged and merged[key] is not None:
                nested_val = merged[key]
                # Compare bool strictly (in Python True == 1).
                if type(top_val) is bool or type(nested_val) is bool:
                    same = type(top_val) is type(nested_val) and top_val == nested_val
                else:
                    same = top_val == nested_val
                if not same:
                    raise ValueError(
                        f"Conflicting top-level ({top_val!r}) and loop_config ({nested_val!r}) value for {key!r}"
                    )
            merged[key] = top_val
        merged["schema_version"] = SCHEMA_VERSION_V2
        if "bridge_recipe" not in merged or merged["bridge_recipe"] is None:
            merged["bridge_recipe"] = "titus"
        cfg = LoopedQwen4Config(**merged)
        self.loop_config = cfg.to_manifest_dict()
        for key in _V2_SHARED_FIELDS:
            if key == "schema_version":
                continue
            setattr(self, key, getattr(cfg, key))

    def resolved_config(self) -> LoopedQwen4Config:
        if self.schema_version == SCHEMA_VERSION_V1:
            merged = {
                **self.loop_config,
                "num_passes": self.num_passes,
                "pi_enabled": self.pi_enabled,
                "loop_cd_omega": self.loop_cd_omega,
                "loop_cd_ref": self.loop_cd_ref,
                "loop_cd_rms_match": self.loop_cd_rms_match,
            }
            return LoopedQwen4Config(**merged)
        return LoopedQwen4Config(**self.loop_config)

    @classmethod
    def from_config(
        cls,
        config: LoopedQwen4Config,
        *,
        base_model: str = BASE_MODEL,
        base_revision: str = BASE_REVISION,
        adapter_sha256: str = "",
        pi_sha256: str = "",
        renderer_hash: str = "",
        quantized_checkpoint: str | None = None,
        quantized_checkpoint_revision: str | None = None,
        source_provenance: dict | None = None,
    ) -> "ProfileManifest":
        kwargs = dict(
            schema_version=config.schema_version,
            base_model=base_model,
            base_revision=base_revision,
            num_passes=config.num_passes,
            pi_enabled=config.pi_enabled,
            loop_cd_omega=config.loop_cd_omega,
            loop_cd_ref=config.loop_cd_ref,
            loop_cd_rms_match=config.loop_cd_rms_match,
            loop_config=config.to_manifest_dict(),
            adapter_sha256=adapter_sha256,
            pi_sha256=pi_sha256,
            renderer_hash=renderer_hash,
            quantized_checkpoint=quantized_checkpoint,
            quantized_checkpoint_revision=quantized_checkpoint_revision,
        )
        if config.is_v2:
            for key in _V2_SHARED_FIELDS:
                if key not in kwargs:
                    kwargs[key] = getattr(config, key)
            kwargs["source_provenance"] = source_provenance
        return cls(**kwargs)

    def to_json(self, path: str | Path | None = None) -> str:
        raw = asdict(self)
        if self.schema_version == SCHEMA_VERSION_V1:
            data = {k: raw[k] for k in _V1_MANIFEST_FIELDS if raw[k] is not None}
        else:
            data = {k: v for k, v in raw.items() if v is not None}
        content = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if path is not None:
            Path(path).write_text(content, encoding="utf-8")
        return content

    @classmethod
    def from_json(cls, source: str | Path) -> "ProfileManifest":
        if isinstance(source, Path) or not source.lstrip().startswith("{"):
            source = Path(source).read_text(encoding="utf-8")
        raw = json.loads(source)
        if not isinstance(raw, dict):
            raise ValueError("Profile manifest JSON must be an object")
        schema = raw.get("schema_version")
        if schema == SCHEMA_VERSION_V1:
            unknown = set(raw) - _V1_MANIFEST_FIELDS
            if unknown:
                raise ValueError(f"Unknown qwen4_loop_pi_v1 manifest fields: {sorted(unknown)}")
        elif schema == SCHEMA_VERSION_V2:
            valid = {f.name for f in fields(cls)}
            unknown = set(raw) - valid
            if unknown:
                raise ValueError(f"Unknown qwen4_loop_pi_v2 manifest fields: {sorted(unknown)}")
        else:
            raise ValueError(f"Unsupported adapter schema {schema!r}")
        return cls(**raw)
