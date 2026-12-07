import os
import shutil
import subprocess
import sys
import time
import pathlib
import vllm

t0 = time.time()
def sh(cmd):
    print(f"\n>>> [{time.time()-t0:.1f}s] {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, text=True).returncode

REPO = pathlib.Path("/content/vllm-qwen4")
if not REPO.exists():
    sh("git clone --depth 1 --branch qwen4-moe https://github.com/gau-nernst/vllm.git /content/vllm-qwen4")

# Check what C++ custom ops in qwen4_moe PR actually get called vs PyTorch fallbacks
hc_py = (REPO / "vllm/models/qwen4_exp/nvidia/ops/hc.py").read_text()
print("=== hc.py (first 90 lines) ===", flush=True)
print("\n".join(hc_py.splitlines()[:90]), flush=True)

# Check if _custom_ops changed in PR
ops_diff = subprocess.check_output(
    "git -C /content/vllm-qwen4 show HEAD -- vllm/_custom_ops.py", shell=True, text=True
)
print("\n=== _custom_ops.py diff ===", flush=True)
print(ops_diff[:2000], flush=True)

# Check if qwen4_moe works when overlaying Python files from /content/vllm-qwen4/vllm onto site-packages/vllm
# (backup first so we never corrupt the base install)
vp = pathlib.Path(vllm.__file__).parent
backup = pathlib.Path("/content/vllm_orig_py_backup")
if not backup.exists():
    print(f"\n>>> [{time.time()-t0:.1f}s] Backing up original vllm Python files...", flush=True)
    # Copy only files we'll touch from PR diff
    changed_py = subprocess.check_output(
        "git -C /content/vllm-qwen4 diff --name-only HEAD~1 HEAD -- 'vllm/*.py' 'vllm/**/*.py' 2>/dev/null || "
        "find /content/vllm-qwen4/vllm/models/qwen4_exp /content/vllm-qwen4/vllm/parser /content/vllm-qwen4/vllm/reasoning /content/vllm-qwen4/vllm/renderers -name '*.py'",
        shell=True, text=True
    ).splitlines()
    print(f"Found {len(changed_py)} python files in qwen4-moe branch", flush=True)
