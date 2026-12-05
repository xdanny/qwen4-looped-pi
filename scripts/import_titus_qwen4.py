#!/usr/bin/env python3
"""Losslessly import a Jason Titus canonical or Alesha v3 checkpoint into `qwen4_loop_pi_v2`.

Runs completely on CPU (0 CU) without allocating the 35B base model.

Example:
    python scripts/import_titus_qwen4.py \
        --input /path/to/ckpt_best.safetensors \
        --out-dir checkpoints/titus_step40_v2 \
        --source-repo sliderforthewin/Looped-Qwen4-35B-A3B \
        --source-revision 7b08957d6bf36562a825e3c248285c37f6c361b6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen4_looped_pi.config import BASE_MODEL, BASE_REVISION
from qwen4_looped_pi.titus_checkpoint import (
    TITUS_35B_REPO,
    TITUS_35B_REVISION,
    import_titus_checkpoint,
)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, type=Path, help="Input Titus canonical or Alesha .safetensors (or dir)")
    p.add_argument("--meta", type=Path, default=None, help="Optional explicit companion .json metadata file")
    p.add_argument("--out-dir", required=True, type=Path, help="Output qwen4_loop_pi_v2 directory")
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--base-revision", default=BASE_REVISION)
    p.add_argument("--source-repo", default=TITUS_35B_REPO)
    p.add_argument("--source-revision", default=TITUS_35B_REVISION)
    p.add_argument("--renderer-hash", default="")
    p.add_argument("--num-hidden-layers", type=int, default=40)
    p.add_argument("--num-passes", type=int, default=None, help="Optional serving depth override (default: manifest)")
    p.add_argument("--no-verify-sha256", action="store_true", help="Skip companion JSON sha256 check")
    args = p.parse_args(argv)

    summary = import_titus_checkpoint(
        args.input,
        args.out_dir,
        meta_path=args.meta,
        base_model=args.base_model,
        base_revision=args.base_revision,
        source_repo=args.source_repo,
        source_revision=args.source_revision,
        renderer_hash=args.renderer_hash,
        num_hidden_layers=args.num_hidden_layers,
        num_passes=args.num_passes,
        verify_sha256=not args.no_verify_sha256,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
