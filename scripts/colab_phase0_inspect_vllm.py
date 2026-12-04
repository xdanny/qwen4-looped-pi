import glob
import os
import pathlib
import subprocess
import time
import torch
import vllm

t0 = time.time()
vp = pathlib.Path(vllm.__file__).parent
print("vLLM version:", vllm.__version__, "path:", vp, flush=True)
q4_files = sorted(str(x.relative_to(vp)) for x in vp.rglob("*qwen4*"))
print("vLLM qwen4 files:", q4_files, flush=True)
gdn_files = sorted(str(x.relative_to(vp)) for x in vp.rglob("*gdn*"))[:15]
print("vLLM gdn files:", gdn_files, flush=True)

# Check if vllm has fused_moe Marlin FP8 support on SM80
try:
    from vllm.model_executor.layers.fused_moe import FusedMoE
    print("FusedMoE available:", FusedMoE, flush=True)
except Exception as e:
    print("FusedMoE import err:", e, flush=True)

# Check fla / causal_conv1d availability
for mod in ["fla", "causal_conv1d", "vllm.model_executor.layers.mamba.ops.causal_conv1d", "vllm.model_executor.layers.fla.ops"]:
    try:
        __import__(mod)
        print(f"  OK: {mod}", flush=True)
    except Exception as e:
        print(f"  NO: {mod} ({e})", flush=True)

# Inspect vllm qwen4_exp model file header to see what kernels it calls
for rel in q4_files:
    if rel.endswith("model.py") or rel.endswith("qwen4_exp.py"):
        fp = vp / rel
        lines = fp.read_text().splitlines()
        print(f"\n--- {rel} ({len(lines)} lines) ---", flush=True)
        for i, l in enumerate(lines[:60], 1):
            if any(k in l for k in ["import", "class ", "hc_", "gdn", "qsa", "engram", "ple"]):
                print(f"  L{i}: {l}", flush=True)

# Check GPU memory right now
print(f"\n[{time.time()-t0:.1f}s] GPU free/total:", [x / (1024**3) for x in torch.cuda.mem_get_info()], flush=True)
