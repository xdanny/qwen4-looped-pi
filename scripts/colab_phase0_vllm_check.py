import os
import pathlib
import subprocess
import time
import torch
import vllm

t0 = time.time()
vp = pathlib.Path(vllm.__file__).parent
print("vllm/models/qwen4_exp tree:", sorted(str(x.relative_to(vp)) for x in (vp / "models/qwen4_exp").rglob("*.py")), flush=True)

# Check if vllm.third_party.flash_linear_attention works on SM80
from vllm.third_party.flash_linear_attention.ops import fused_gdn_decode_post_conv_mtp, fused_gdn_prefill_post_conv
print("FLA GDN ops imported OK!", flush=True)

# Check how vllm/models/qwen4_exp/nvidia/model.py calls HC and GDN
for sub in ["models/qwen4_exp/nvidia/model.py", "models/qwen4_exp/nvidia/gdn.py", "models/qwen4_exp/nvidia/qsa.py", "models/qwen4_exp/common/hc.py"]:
    fp = vp / sub
    if fp.exists():
        txt = fp.read_text()
        hits = [f"L{i}: {l.strip()}" for i, l in enumerate(txt.splitlines(), 1) if any(k in l for k in ["hc_down", "hc_up", "fused_gdn", "qwen4_moe", "Qwen4Moe", "engram", "num_v_heads", "2560", "2048"])]
        print(f"\n=== {sub} ({len(txt.splitlines())} lines) ===", flush=True)
        for h in hits[:15]:
            print(" ", h, flush=True)

# Also install flash-linear-attention or check PyTorch Qwen4Moe FP8 load time & VRAM (text-only, Engram on CPU!)
import json
from safetensors import safe_open
MODEL_DIR = "/content/models/Qwen4-35B-A3B-FP8"
idx = json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))
wm = idx["weight_map"]
gpu_bytes = 0
engram_bytes = 0
other_bytes = 0
shards = sorted(set(wm.values()))
for sh in shards:
    with safe_open(f"{MODEL_DIR}/{sh}", framework="pt", device="cpu") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            n = 1
            for d in sl.get_shape():
                n *= d
            dt = str(sl.get_dtype())
            b = 1 if ("F8" in dt or "I8" in dt or "U8" in dt) else (2 if "16" in dt else (8 if "64" in dt else 4))
            nb = n * b
            if k.startswith(("model.visual.", "mtp.")):
                other_bytes += nb
            elif ".ngram_embedding." in k:
                engram_bytes += nb
            else:
                gpu_bytes += nb
print(f"\n[{time.time()-t0:.1f}s] Verified on-disk FP8 bytes: text_gpu={gpu_bytes/(1024**3):.2f} GiB, engram_cpu={engram_bytes/(1024**3):.2f} GiB, vision+mtp={other_bytes/(1024**3):.2f} GiB", flush=True)
