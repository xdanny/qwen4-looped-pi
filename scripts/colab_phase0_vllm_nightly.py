import pathlib
import shutil
import subprocess
import sys
import time

t0 = time.time()
def sh(cmd):
    print(f"\n>>> [{time.time()-t0:.1f}s] {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, text=True).returncode

# 1. Install latest vLLM nightly cu130 wheel (matches Dec 4 main!)
sh("uv pip install --system --upgrade --prerelease=allow --extra-index-url https://wheels.vllm.ai/nightly/cu130 --index-strategy unsafe-best-match 'vllm>0.34.0'")
sh("python3 -c 'import vllm; print(\"Installed vLLM nightly:\", vllm.__version__)'")

# 2. Overlay ALL Python files from /content/vllm-qwen4/vllm (keeping compiled .so binaries from nightly!)
import importlib, vllm
importlib.reload(vllm)
vp = pathlib.Path(vllm.__file__).parent
repo = pathlib.Path("/content/vllm-qwen4/vllm")
copied = 0
for src in repo.rglob("*.py"):
    rel = src.relative_to(repo)
    dst = vp / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied += 1
print(f">>> [{time.time()-t0:.1f}s] Synced {copied} Python files from gau-nernst/vllm@qwen4-moe into {vp}", flush=True)

# 3. Smoke-test Qwen4-35B-A3B-FP8 in vLLM on A100-80GB!
code = """
import time, torch
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(
    model="/content/models/Qwen4-35B-A3B-FP8",
    trust_remote_code=True,
    language_model_only=True,
    tensor_parallel_size=1,
    max_model_len=4096,
    max_num_seqs=2,
    kv_cache_dtype="bfloat16",
    attention_config={"indexer_kv_dtype": "bf16"},
    enforce_eager=True,
    gpu_memory_utilization=0.90,
)
print(f"LOADED in {time.time()-t0:.1f}s!", flush=True)
t1 = time.time()
outs = llm.generate(["Write a 3-line Python function add(a, b) returning a+b."], SamplingParams(temperature=0.0, max_tokens=64))
dt = time.time() - t1
toks = len(outs[0].outputs[0].token_ids)
print(f"GENERATED {toks} toks in {dt:.2f}s ({toks/dt:.1f} tok/s): {outs[0].outputs[0].text!r}", flush=True)
"""
p = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("SMOKE RC:", p.returncode, flush=True)
print(p.stdout[-5000:], flush=True)
