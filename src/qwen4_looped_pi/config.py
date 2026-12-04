"""Architecture and on-disk policy identity for the Qwen4 text adapter."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


SCHEMA_VERSION = "qwen4_loop_pi_v1"
BASE_MODEL = "Qwen/Qwen4-35B-A3B"
BASE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
FP8_MODEL = BASE_MODEL + "-FP8"
FP8_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"

# Loop site names are the dotted paths on the physical HF decoder layer.
# Pi site names are relative to that layer's self_attn module.
QSA_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
GDN_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
MLP_SITES = ("mlp.gate",) + tuple(
    f"mlp.shared_expert.{projection}_proj" for projection in ("gate", "up", "down")
)


@dataclass(frozen=True)
class LoopedQwen4Config:
    hidden_size: int = 2048
    hc_count: int = 4
    num_hidden_layers: int = 40
    core_start: int = 12
    core_end: int = 28
    early_coda_end: int = 32
    tap_layers: tuple[int, ...] = (15, 19, 23, 27)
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

    def __post_init__(self):
        if not 0 <= self.core_start < self.core_end <= self.early_coda_end <= self.num_hidden_layers:
            raise ValueError("Invalid Prelude, Core or Coda boundaries")
        if min(self.hidden_size, self.hc_count, self.entry_rank, self.mixer_rank,
               self.loop_lora_rank, self.pi_lora_rank) <= 0:
            raise ValueError("Dimensions and ranks must be positive")
        for name, end in (("tap_layers", self.core_end), ("pi_qsa_layers", self.early_coda_end)):
            layers = tuple(getattr(self, name))
            if len(set(layers)) != len(layers) or any(i not in range(self.core_start, end) for i in layers):
                raise ValueError(f"Invalid or duplicate layer in {name}")
            object.__setattr__(self, name, layers)
        if type(self.num_passes) is not int or self.num_passes not in (1, 2, 3):
            raise ValueError("num_passes must be 1, 2 or 3")
        if any(type(x) is not bool for x in (self.pi_enabled, self.carry_suppressed, self.loop_cd_rms_match)):
            raise ValueError("Pi, carry suppression and RMS matching require booleans")
        if self.loop_cd_ref not in ("first", "previous") or not math.isfinite(self.loop_cd_omega):
            raise ValueError("LoopCD needs a finite omega and a first or previous reference")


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
    loop_config: dict = field(default_factory=lambda: asdict(LoopedQwen4Config()))
    adapter_sha256: str = ""
    pi_sha256: str = ""
    renderer_hash: str = ""
    quantized_checkpoint: str | None = None
    quantized_checkpoint_revision: str | None = None

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported adapter schema {self.schema_version!r}")
        # JSON arrays become tuples in the architecture object, including on first construction.
        self.loop_config = asdict(LoopedQwen4Config(**self.loop_config))

    def to_json(self, path: str | Path | None = None) -> str:
        data = {k: v for k, v in asdict(self).items() if v is not None}
        content = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if path is not None:
            Path(path).write_text(content, encoding="utf-8")
        return content

    @classmethod
    def from_json(cls, source: str | Path) -> "ProfileManifest":
        if isinstance(source, Path) or not source.lstrip().startswith("{"):
            source = Path(source).read_text(encoding="utf-8")
        return cls(**json.loads(source))
