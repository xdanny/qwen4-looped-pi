import os
import platform
import shutil
import subprocess
import sys

def run(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=30)
        return out.strip()
    except Exception as e:
        return f"ERR: {e}"

print("=== HARDWARE & DRIVER ===")
print("Host:", platform.node(), platform.platform())
print("Python:", sys.version.split()[0])
print("CPU cores:", os.cpu_count())
print("nvidia-smi:\n" + run("nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap --format=csv"))
print("nvidia-smi CUDA header:\n" + run("nvidia-smi | head -n 4"))
print("nvcc:", run("which nvcc && nvcc --version | tail -n 2"))
print("=== RAM & DISK ===")
print(run("free -h"))
print(run("df -h / /content /tmp"))
print("cgroup mem:", run("cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null"))
print("ulimit -l:", run("bash -c 'ulimit -l'"))
print("=== INSTALLED PACKAGES ===")
for pkg in ["torch", "transformers", "triton", "vllm", "peft", "trl", "fla", "flash_attn", "safetensors", "uv"]:
    print(f"  {pkg}:", run(f"python3 -c 'import {pkg}; print(getattr({pkg}, \"__version__\", \"ok\"))'"))
print("torch cuda:", run("python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability() if torch.cuda.is_available() else None)'"))
print("docker/podman/bwrap:", run("which docker podman bwrap 2>&1 || true"))
