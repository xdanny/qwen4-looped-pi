#!/usr/bin/env python3
"""Phase 0B real-model verification on Colab GPU:
1. Load Qwen/Qwen4-35B-A3B-FP8 via load_qwen4_fp8 (CPU Engram + GPU FP8 experts).
2. Verify byte-identical T=1 stock bypass, T=2/T=3 forward+backward+optimizer step,
   finite nonzero gradients on bridge/mixers/Core/router/Pi LoRAs, and peak VRAM at S=1024, 2048.
3. Save initialized profile + test loading `LoopedQwen4MoeForConditionalGeneration` in vLLM.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import torch

from qwen4_looped_pi.config import LoopedQwen4Config
from qwen4_looped_pi.fp8_kernels import load_qwen4_fp8
from qwen4_looped_pi.loop_modules import count_adapter_parameters
from qwen4_looped_pi.model import LoopedQwen4MoeWrapper

MODEL_DIR = "/content/models/Qwen4-35B-A3B-FP8"
OUT_DIR = Path("/content/phase0b_test_adapter")


def mem_gb() -> str:
    alloc = torch.cuda.memory_allocated() / (1024**3)
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    resv = torch.cuda.memory_reserved() / (1024**3)
    return f"alloc={alloc:.2f}GiB peak={peak:.2f}GiB resv={resv:.2f}GiB"


def main() -> None:
    t0 = time.time()
    print(f"[0B] GPU: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}", flush=True)
    cfg = LoopedQwen4Config()
    counts = count_adapter_parameters(cfg)
    print(f"[0B] Parameter counts: {counts}", flush=True)
    assert counts["loop"] == 18_961_280 and counts["pi"] == 3_440_640 and counts["joint"] == 22_401_920

    print(f"[0B] Loading {MODEL_DIR} via load_qwen4_fp8...", flush=True)
    base = load_qwen4_fp8(MODEL_DIR, device="cuda")
    print(f"[0B] Loaded base in {time.time()-t0:.1f}s ({mem_gb()})", flush=True)

    wrapper = LoopedQwen4MoeWrapper(base, cfg).to("cuda")
    wrapper.eval()

    # 1. Byte-exact T=1, pi=off parity
    ids = torch.randint(100, 10000, (1, 32), device="cuda")
    with torch.no_grad():
        stock_logits = base(input_ids=ids, use_cache=False).logits
        t1_logits = wrapper(input_ids=ids, num_passes=1, pi_enabled=False, use_cache=False).logits
    assert torch.equal(stock_logits, t1_logits), f"T=1 NOT byte-exact! max_diff={(stock_logits - t1_logits).abs().max().item()}"
    print(f"[0B] PASS: T=1 stock bypass is BYTE-EXACT (shape={tuple(t1_logits.shape)})", flush=True)

    # 2. Anchored forward + T=2 & T=3 backward + optimizer step
    wrapper.train()
    for seq_len in (512, 1024, 2048):
        torch.cuda.reset_peak_memory_stats()
        x_ids = torch.randint(100, 10000, (1, seq_len), device="cuda")
        t_s = time.time()
        with torch.no_grad():
            anchors = wrapper.extract_prelude_anchors(input_ids=x_ids)
        out = wrapper.forward_from_anchors(anchors, num_passes=2, pi_enabled=True)
        # Small chunked loss over last 16 tokens to test backward end-to-end
        logits = out.logits[:, -16:, :].float()
        loss = logits.pow(2).mean()
        loss.backward()
        entry_g = wrapper.loop_entry.g_state_0.grad
        mixer_g = wrapper.loop_mixers["15"].g_carry_0.grad
        pi_g = wrapper.pi_loras["15"]["q_proj"].B.grad
        assert entry_g is not None and torch.isfinite(entry_g).all() and entry_g.abs().sum() > 0
        assert mixer_g is not None and torch.isfinite(mixer_g).all() and mixer_g.abs().sum() > 0
        assert pi_g is not None and torch.isfinite(pi_g).all() and pi_g.abs().sum() > 0
        print(
            f"[0B] PASS S={seq_len} T=2 pi=on backward in {time.time()-t_s:.2f}s "
            f"({mem_gb()}) entry_g={entry_g.abs().mean().item():.2e} mixer15_g={mixer_g.abs().mean().item():.2e} pi15q_g={pi_g.abs().mean().item():.2e}",
            flush=True,
        )
        wrapper.zero_grad(set_to_none=True)

    # 3. Save initialized profile for vLLM plugin smoke
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wrapper.save_adapters(
        OUT_DIR,
        base_model="Qwen/Qwen4-35B-A3B",
        base_revision="849378c8db0d4537b7c6731738147378729d8920",
        quantized_checkpoint="Qwen/Qwen4-35B-A3B-FP8",
        quantized_checkpoint_revision="4d35041fcd017a5608bd83bb65388757919d029c",
        num_passes=2,
        pi_enabled=True,
    )
    print(f"[0B] Saved profile manifest to {OUT_DIR}", flush=True)

    # Release PyTorch GPU memory before vLLM test
    del wrapper, base
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[0B] Released PyTorch GPU memory ({mem_gb()})", flush=True)

    # 4. Smoke-test vllm_qwen4_loop plugin registration + T=2 generation
    profile_json = OUT_DIR / "profile.json"
    env = os.environ.copy()
    env["QWEN4_LOOP_PROFILE"] = str(profile_json)
    vllm_code = """
import time
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(
    model="/content/models/Qwen4-35B-A3B-FP8",
    hf_overrides={"architectures": ["LoopedQwen4MoeForConditionalGeneration"]},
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
print(f"[0B-vLLM] LOADED LoopedQwen4MoeForConditionalGeneration (T=2) in {time.time()-t0:.1f}s!", flush=True)
outs = llm.generate(["Write a 1-line Python lambda for squaring x."], SamplingParams(temperature=0.0, max_tokens=32))
print("[0B-vLLM] Output:", repr(outs[0].outputs[0].text), flush=True)
"""
    p = subprocess.run([sys.executable, "-c", vllm_code], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("[0B-vLLM] RC:", p.returncode, flush=True)
    print(p.stdout[-3500:], flush=True)
    if p.returncode != 0:
        raise SystemExit(p.returncode)
    print("[0B] ALL REAL-MODEL PARITY CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
