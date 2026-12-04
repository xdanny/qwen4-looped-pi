import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
import re

t0 = time.time()
def sh(cmd):
    print(f">>> [{time.time()-t0:.1f}s] {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, text=True).returncode

# 1. Check exact latest wheel on wheels.vllm.ai/nightly/cu130/vllm/
try:
    html = urllib.request.urlopen("https://wheels.vllm.ai/nightly/cu130/vllm/", timeout=20).read().decode()
    whls = re.findall(r'href="([^"]+\.whl)"', html)
    print(f"Found {len(whls)} cu130 nightly wheels; last 5:", whls[-5:], flush=True)
    py313_whls = [w for w in whls if "cp38-abi3" in w or "cp313" in w or "py3-none" in w]
    if py313_whls:
        latest = py313_whls[-1]
        if not latest.startswith("http"):
            latest = "https://wheels.vllm.ai/nightly/cu130/vllm/" + latest.lstrip("./")
        print("Installing latest nightly wheel:", latest, flush=True)
        sh(f"uv pip install --system --no-deps --force-reinstall '{latest}'")
except Exception as e:
    print("Wheel index check err:", e, flush=True)

# 2. Sync ALL .py files from /content/vllm-qwen4/vllm into installed vllm (keeping compiled .so!)
import vllm
vp = pathlib.Path(vllm.__file__).parent
repo = pathlib.Path("/content/vllm-qwen4/vllm")
copied = 0
for src in repo.rglob("*.py"):
    rel = src.relative_to(repo)
    dst = vp / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied += 1
print(f">>> [{time.time()-t0:.1f}s] Synced ALL {copied} .py files from gau-nernst/vllm@qwen4-moe into {vp}", flush=True)

# 3. Run vLLM smoke test on Qwen4-35B-A3B-FP8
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
print(f"LOADED in {time.time()-t0:.1f}s! alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)
t1 = time.time()
outs = llm.generate(["Write a 3-line Python function add(a, b) returning a+b."], SamplingParams(temperature=0.0, max_tokens=64))
dt = time.time() - t1
toks = len(outs[0].outputs[0].token_ids)
print(f"GENERATED {toks} toks in {dt:.2f}s ({toks/dt:.1f} tok/s): {outs[0].outputs[0].text!r}", flush=True)
"""
p = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("SMOKE RC:", p.returncode, flush=True)
print(p.stdout[-5000:], flush=True)
