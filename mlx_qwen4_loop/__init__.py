"""Portable metadata for MLX serving. Importing the package needs only Python."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

FORMAT = "qwen4_loop_pi_mlx_v1"
SCHEMA = "qwen4_loop_pi_v1"
TAPS = (15, 19, 23, 27)
POLICY_FIELDS = ("T", "pi_enabled", "loop_cd_omega", "loop_cd_ref", "loop_cd_rms_match",
                 "carry_suppressed", "source_sha256", "profile_sha256")
BASES = {
    "mlx-community/Qwen4-35B-A3B-4bit-text": "a273992c21ffb7ce7fdfd67c360a6497d5bb364f",
    "mlx-community/Qwen4-35B-A3B-6bit-text": "fecea25b27ab18ee40217e20f1e5277ec10cf472",
    "mlx-community/Qwen4-35B-A3B-8bit": "b53e4e4ca4baad8b669c019e3d84f5235bbc3f91",
    "Qwen/Qwen4-35B-A3B": "849378c8db0d4537b7c6731738147378729d8920",
    "mlx-community/Qwen4-35B-A3B-4bit": "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
    "mlx-community/Qwen4-35B-A3B-6bit": "019909c5435af1b764de1d342cfd710d1e90fbcb",
    "unsloth/Qwen4-35B-A3B-MLX-4bit": "a24adf00bacd9ff46c46471bc98c6985fca48b9d",
    "mlx-community/Qwen4-35B-A3B-oQ4e-mtp": "1818a053e7a73515b84be7661dd628c4db7e375f",
    "mlx-community/Qwen4-35B-A3B-oQ6e-mtp": "4d0d781bd280aa98bddad170406e1837d10f01ce",
    "mlx-community/Qwen4-35B-A3B-oQ8e-mtp": "29cb24835d3c523ee1a1ebc70e29a33d450f61c0",
}
MAC_PRESETS = {
    "unsloth-dynamic": "unsloth/Qwen4-35B-A3B-MLX-4bit",
    "32gb": "mlx-community/Qwen4-35B-A3B-4bit-text",
    "48gb": "mlx-community/Qwen4-35B-A3B-6bit-text",
    "64gb": "mlx-community/Qwen4-35B-A3B-8bit",
    "128gb": "Qwen/Qwen4-35B-A3B",
}


def sidecar_metadata(directory):
    root = Path(directory)
    meta = json.loads((root / "loop_adapter_mlx.json").read_text())
    if meta["format"] != FORMAT or meta["schema_version"] != SCHEMA:
        raise ValueError("Unsupported MLX adapter schema")
    if type(meta["T"]) is not int or meta["T"] not in (1, 2, 3):
        raise ValueError("Invalid pass count in sidecar")
    for flag in ("pi_enabled", "loop_cd_rms_match", "carry_suppressed"):
        if type(meta[flag]) is not bool:
            raise ValueError(f"Invalid sidecar flag {flag}")
    if not math.isfinite(meta["loop_cd_omega"]) or meta["loop_cd_ref"] not in ("first", "previous"):
        raise ValueError("Invalid LoopCD settings in sidecar")
    with (root / "loop_adapter_mlx.safetensors").open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
        if meta["sha256"] != actual:
            raise ValueError("MLX sidecar SHA-256 mismatch")
        f.seek(0)
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(f.read(size))["__metadata__"]
    if header["format"] != FORMAT or json.loads(header["policy"]) != {k: meta[k] for k in POLICY_FIELDS}:
        raise ValueError("MLX tensor file and JSON describe different policies")
    return meta
