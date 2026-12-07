import gc
import os
import subprocess
import sys
import time
import torch

t0 = time.time()
def sh(cmd):
    print(f"\n>>> [{time.time()-t0:.1f}s] {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, text=True).returncode

# 1. Install transformers v5.26.0 (for qwen4_moe) + cloudflared
sh("uv pip install --system --no-deps 'transformers @ git+https://github.com/huggingface/transformers@v5.26.0'")
sh("python3 -c 'import transformers; from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration, Qwen4MoeConfig; print(\"transformers:\", transformers.__version__)'")

# 2. Check cloudflared
if sh("which cloudflared") != 0:
    sh("curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared && cloudflared --version")

# 3. Inspect vLLM installed qwen4 files + check nightly wheels / precompiled options
sh("python3 -c 'import vllm, pathlib; p=pathlib.Path(vllm.__file__).parent; print(\"vllm dir:\", p); print(\"qwen4 files:\", [str(x.relative_to(p)) for x in p.rglob(\"*qwen4*\")])'")

# 4. Check Qwen4-35B-A3B-FP8 config & tokenizer loading
MODEL_DIR = "/content/models/Qwen4-35B-A3B-FP8"
from transformers import AutoConfig, AutoTokenizer
cfg = AutoConfig.from_pretrained(MODEL_DIR, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
print(f"\n>>> [{time.time()-t0:.1f}s] Config model_type={cfg.model_type}, layers={cfg.text_config.num_hidden_layers}, hidden={cfg.text_config.hidden_size}, ple={cfg.text_config.ple_layer_ids}", flush=True)
print("Tokenizer class:", type(tok), "vocab:", len(tok), flush=True)

# Test native Qwen4 chat template with tools + reasoning_effort=off vs high
msgs = [{"role": "user", "content": "Say hello in 5 words."}]
for eff in ["off", "high"]:
    try:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=eff)
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, reasoning_effort=eff)
        print(f"  effort={eff}: len={len(ids)} repr={rendered[:180]!r}", flush=True)
    except Exception as e:
        print(f"  effort={eff} ERR: {e}", flush=True)

# 5. Check FP8 checkpoint tensor keys & quant config
import json
qcfg = json.load(open(f"{MODEL_DIR}/config.json")).get("quantization_config")
print("quantization_config:", qcfg, flush=True)
idx = json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))
sample_keys = [k for k in idx["weight_map"] if "layers.12." in k][:25]
print("Layer 12 sample keys:", sample_keys, flush=True)
