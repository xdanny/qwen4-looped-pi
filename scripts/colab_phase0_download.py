import os
import subprocess
import sys
import time

t0 = time.time()
def run(cmd):
    print(f"\n>>> [{time.time()-t0:.1f}s] {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    lines = []
    for line in p.stdout:
        lines.append(line)
        if len(lines) <= 40 or line.startswith(("Installed", "Prepared", "Downloading", "ERROR", "vllm", "torch", "transformers", "qwen4")):
            sys.stdout.write(line)
            sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        print("".join(lines[-30:]), flush=True)
        print(f"!!! EXIT {rc}", flush=True)
    return rc

run("python3 -c 'import torch, transformers; from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration; print(\"torch:\", torch.__version__, \"transformers:\", transformers.__version__)'")
rc_vllm = run("python3 -c 'import vllm; print(\"vllm:\", vllm.__version__); from vllm.model_executor.models.registry import ModelRegistry; print(\"qwen4 archs:\", [m for m in ModelRegistry.get_supported_archs() if \"qwen4\" in m.lower()])'")
if rc_vllm != 0:
    run("uv pip install --system --pre vllm --extra-index-url https://wheels.vllm.ai/nightly/cu130 --index-strategy unsafe-best-match")
    run("python3 -c 'import vllm; print(\"vllm:\", vllm.__version__); from vllm.model_executor.models.registry import ModelRegistry; print(\"qwen4 archs:\", [m for m in ModelRegistry.get_supported_archs() if \"qwen4\" in m.lower()])'")

# Download pinned Qwen/Qwen4-35B-A3B-FP8 (excluding vision/mtp not needed? Keep full config + safetensors for clean vLLM/HF load)
print(f"\n>>> [{time.time()-t0:.1f}s] Downloading Qwen/Qwen4-35B-A3B-FP8 @ 4d35041fcd017a5608bd83bb65388757919d029c ...", flush=True)
from huggingface_hub import snapshot_download
local_dir = snapshot_download(
    repo_id="Qwen/Qwen4-35B-A3B-FP8",
    revision="4d35041fcd017a5608bd83bb65388757919d029c",
    local_dir="/content/models/Qwen4-35B-A3B-FP8",
    max_workers=8,
)
print(f">>> [{time.time()-t0:.1f}s] Downloaded to {local_dir}", flush=True)
run("du -sh /content/models/Qwen4-35B-A3B-FP8 && df -h /content")
