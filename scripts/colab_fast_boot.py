#!/usr/bin/env python3
"""Fast ~4-minute idempotent bootstrap for a fresh Colab GPU VM (G4 / H100 / A100-80GB).

Installs:
- uv, transformers@v5.26.0 (qwen4_moe), tiktoken, peft, safetensors, huggingface_hub
- vllm cu130 nightly + gau-nernst/vllm@qwen4-moe Python overlay
- cloudflared
- Downloads pinned Qwen/Qwen4-35B-A3B-FP8 (4d35041fcd017a5608bd83bb65388757919d029c)
- Installs our local qwen4-looped-pi & vllm-qwen4-loop packages (from /content/repo_bundle.tar.gz if uploaded)
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

t0 = time.time()


def sh(cmd: str, check: bool = True) -> int:
    print(f">>> [{time.time()-t0:.1f}s] {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, text=True).returncode
    if check and rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {cmd}")
    return rc


# 1. Core packages
sh("pip install -q uv")
sh(
    "uv pip install --system --upgrade tiktoken huggingface_hub accelerate peft safetensors pyyaml pytest "
    "'transformers @ git+https://github.com/huggingface/transformers@v5.26.0'"
)

# 2. vLLM cu130 nightly + gau-nernst/vllm@qwen4-moe Python overlay
if sh("python3 -c 'import vllm'", check=False) != 0:
    sh("uv pip install --system --pre vllm --extra-index-url https://wheels.vllm.ai/nightly/cu130 --index-strategy unsafe-best-match")

try:
    html = urllib.request.urlopen("https://wheels.vllm.ai/nightly/cu130/vllm/", timeout=20).read().decode()
    whls = [w for w in re.findall(r'href="([^"]+\.whl)"', html) if "x86_64" in w]
    if whls:
        latest = whls[-1]
        if not latest.startswith("http"):
            latest = "https://wheels.vllm.ai/nightly/cu130/vllm/" + latest.lstrip("./")
        sh(f"uv pip install --system --no-deps --force-reinstall '{latest}'")
except Exception as exc:
    print("Nightly wheel check note:", exc, flush=True)

vllm_repo = pathlib.Path("/content/vllm-qwen4")
if not vllm_repo.exists():
    sh("git clone --depth 1 --branch qwen4-moe https://github.com/gau-nernst/vllm.git /content/vllm-qwen4")

import vllm
vp = pathlib.Path(vllm.__file__).parent
copied = 0
for src in (vllm_repo / "vllm").rglob("*.py"):
    dst = vp / src.relative_to(vllm_repo / "vllm")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied += 1
print(f">>> [{time.time()-t0:.1f}s] Synced {copied} qwen4-moe Python files into {vp}", flush=True)
# Re-pin transformers@v5.26.0 after vLLM install (vLLM wheel pins older transformers)
sh("uv pip install --system --no-deps --force-reinstall 'transformers @ git+https://github.com/huggingface/transformers@v5.26.0'")

# 3. cloudflared
if sh("which cloudflared", check=False) != 0:
    sh("curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")

# 4. Install uploaded repo bundle if present
bundle = pathlib.Path("/content/repo_bundle.tar.gz")
if bundle.exists():
    repo_dst = pathlib.Path("/content/qwen4_looped_pi")
    if repo_dst.exists():
        shutil.rmtree(repo_dst)
    repo_dst.mkdir(parents=True, exist_ok=True)
    sh(f"tar -xzf {bundle} -C {repo_dst}")
    sh(f"uv pip install --system --no-deps -e {repo_dst} -e {repo_dst}/vllm_qwen4_loop")
    sh("python3 -c 'import qwen4_looped_pi, vllm_qwen4_loop; print(\"Installed packages OK\")'")

# 5. Download pinned Qwen/Qwen4-35B-A3B-FP8
model_dir = pathlib.Path("/content/models/Qwen4-35B-A3B-FP8")
if not (model_dir / "model.safetensors.index.json").exists():
    print(f">>> [{time.time()-t0:.1f}s] Downloading Qwen/Qwen4-35B-A3B-FP8 ...", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        revision="4d35041fcd017a5608bd83bb65388757919d029c",
        local_dir=str(model_dir),
        max_workers=8,
    )

sh("nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader && df -h /content")
print(f">>> [{time.time()-t0:.1f}s] FAST BOOT COMPLETE!", flush=True)
