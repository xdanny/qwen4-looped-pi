import os
import subprocess
import time

t0 = time.time()
def sh(cmd):
    print(f"\n>>> [{time.time()-t0:.1f}s] {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, text=True)
    if p.returncode != 0:
        print(f"!!! EXIT {p.returncode} for: {cmd}", flush=True)
    return p.returncode

# 1. Install uv + upgrade transformers to >=5.26.0 (qwen4_moe support) + tiktoken + hf_transfer + peft
sh("pip install -q uv")
sh("uv pip install --system --upgrade 'transformers>=5.26.0' tiktoken hf_transfer huggingface_hub accelerate peft safetensors pyyaml pytest")
sh("python3 -c 'import transformers; from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration; print(\"transformers:\", transformers.__version__, Qwen4MoeForConditionalGeneration)'")

# 2. Check vLLM nightly cu130 availability & whether Qwen4Moe is in it or needs PR #71659
sh("uv pip install --system --pre vllm --extra-index-url https://wheels.vllm.ai/nightly/cu130 --index-strategy unsafe-best-match 2>&1 | tail -n 30")
sh("python3 -c 'import vllm; print(\"vllm:\", vllm.__version__); from vllm.model_executor.models.registry import ModelRegistry; print(\"qwen4 in registry:\", [m for m in ModelRegistry.get_supported_archs() if \"Qwen4\" in m or \"qwen4\" in m.lower()])'")
