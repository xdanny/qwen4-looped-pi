import os
import pathlib
import shutil
import subprocess
import sys
import time
import vllm

t0 = time.time()
REPO = pathlib.Path("/content/vllm-qwen4/vllm")
VP = pathlib.Path(vllm.__file__).parent
BACKUP = pathlib.Path("/content/vllm_034_backup")

# 1. Check what custom ops hc.py and qwen_gdn_linear_attn.py call
for rel in ["models/qwen4_exp/nvidia/ops/hc.py", "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"]:
    txt = (REPO / rel).read_text()
    hits = [f"L{i}: {l.strip()}" for i, l in enumerate(txt.splitlines(), 1) if "ops." in l or "_C" in l or "hc_down" in l or "hc_up" in l or "fused_gdn" in l]
    print(f"=== {rel} custom-op refs ===", flush=True)
    for h in hits[:20]:
        print(" ", h, flush=True)

# 2. Backup & overlay pure-Python files changed in PR #71659 (preserving all .so binaries!)
# Exact list of modified/added Python files under vllm/ in PR #71659:
PR_PY_FILES = [
    "vllm/_aiter_ops.py",
    "vllm/_custom_ops.py",
    "vllm/config/engram.py",
    "vllm/config/model.py",
    "vllm/config/vllm.py",
    "vllm/distributed/parallel_state.py",
    "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py",
    "vllm/model_executor/layers/mamba/checkpoint.py",
    "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
    "vllm/model_executor/layers/mamba/ops/causal_conv1d.py",
    "vllm/model_executor/layers/mamba/ops/gather_initial_states.py",
    "vllm/model_executor/models/config.py",
    "vllm/model_executor/models/qwen3_next.py",
    "vllm/model_executor/models/registry.py",
    "vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py",
    "vllm/model_executor/warmup/qwen_triton_warmup.py",
    "vllm/models/qwen4_exp/nvidia/hyperconnection.py",
    "vllm/models/qwen4_exp/nvidia/model.py",
    "vllm/models/qwen4_exp/nvidia/mtp.py",
    "vllm/models/qwen4_exp/nvidia/ops/hc.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_fp8.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py",
    "vllm/models/qwen4_exp/nvidia/qsa.py",
    "vllm/models/qwen4_exp/nvidia/qsa_hisparse.py",
    "vllm/models/qwen4_exp/nvidia/qsa_indexer.py",
    "vllm/parser/engine/registered_adapters.py",
    "vllm/parser/qwen4.py",
    "vllm/reasoning/__init__.py",
    "vllm/reasoning/qwen4_engine_reasoning_parser.py",
    "vllm/renderers/chat_utils/chat_message.py",
]

# Also check if there are any other renderers/parser files in /content/vllm-qwen4/vllm/renderers
for p in (REPO / "renderers").rglob("*qwen4*"):
    rel = "vllm/" + str(p.relative_to(REPO))
    if rel not in PR_PY_FILES:
        PR_PY_FILES.append(rel)

copied = 0
for rel in PR_PY_FILES:
    sub = rel[len("vllm/"):]
    src = REPO / sub
    dst = VP / sub
    if not src.exists():
        print("  SKIP missing:", rel, flush=True)
        continue
    if dst.exists() and not (BACKUP / sub).exists():
        (BACKUP / sub).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, BACKUP / sub)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied += 1

print(f"\n>>> [{time.time()-t0:.1f}s] Overlaid {copied} Python files from gau-nernst/vllm@qwen4-moe", flush=True)

# 3. Smoke-test importing Qwen4Moe in fresh subprocess
rc = subprocess.run([
    sys.executable, "-c",
    """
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
print(f"LOADED in {time.time()-t0:.1f}s! GPU mem alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)
t1 = time.time()
outs = llm.generate(["Write a 3-line Python function add(a, b) returning a+b."], SamplingParams(temperature=0.0, max_tokens=64))
dt = time.time() - t1
toks = len(outs[0].outputs[0].token_ids)
print(f"GENERATED {toks} toks in {dt:.2f}s ({toks/dt:.1f} tok/s): {outs[0].outputs[0].text!r}", flush=True)
"""
], text=True)
print("vLLM smoke exit code:", rc.returncode, flush=True)
