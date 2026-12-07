# Qwen4-35B-A3B Looped + Pi (`qwen4-looped-pi`)

Open-Channel v4.2-Pi Looped Transformer adapter (`16.25M` trainable parameters) + `T=3` Depth-Contrastive GSPO RLVR training stack + vLLM plugin + Apple Silicon MLX & `beamivalice/sushi` Cooler Pack runtime for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and `@earendil-works/pi-coding-agent`.

- **Weights & Sidecars (Hugging Face):** [`xdannys9/Qwen4-35B-A3B-looped-pi-adapted`](https://huggingface.co/xdannys9/Qwen4-35B-A3B-looped-pi-adapted)
- **Full Chronological Engineering & Learning Log:** [`docs/LEARNING_LOG.md`](docs/LEARNING_LOG.md)
- **Apple Silicon Mac + `pi` + `sushi` Guide:** [`mlx_qwen4_loop/README.md`](mlx_qwen4_loop/README.md)

> **MIT Attribution:** The Open-Channel v4.2 between-pass bridge architecture (`core_exit`, `r=128`, `delta_rms_match`, `rms_match`, zero Core/Coda loop LoRAs, smooth per-pass conditioning) builds directly on Jason Titus's MIT-licensed [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) / [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (license preserved in [`LICENSES/Jason-Titus-MIT.txt`](LICENSES/Jason-Titus-MIT.txt)).

---

## Key Results (Honest Paired Evaluations, `effort=off`, `seed=42`)

### 7-Arm Controlled Causal Ablation (`external_dev_24`, 24 real multi-language repos)

![7-Arm Causal Ablation](docs/charts/ext24_causal_ablation.png)

| Arm | Virtual Layers | Cross-Pass Carry | Pi QSA LoRA | Solved | Solve % | Mean Turns | Mean Tokens |
|---|---:|:---:|:---:|---:|---:|---:|---:|
| Stock `Qwen4` (`T=1`) | 40 | No | No | `10/24` | `41.7%` | `45.2` | `5,991` |
| Pi-only (`P0`, `T=1`, loop OFF) | 40 | No | Yes | `10/24` | `41.7%` | `45.4` | `6,599` |
| Pre-RL Loop-only (`Stage 1A`, `T=4`) | 88 | Yes | No | `8/24` | `33.3%` | `48.1` | `6,205` |
| Causality control (`anchor_only`, `T=4`) | 88 | **Blocked** | Yes | `10/24` | `41.7%` | `49.7` | `6,845` |
| Joint RLVR + Pi (`T=3`) | 72 | Yes | Yes | `7/24` | `29.2%` | `48.8` | `6,079` |
| **Joint RLVR + Pi (`LP_u01_t4`, `T=4`)** | **88** | **Yes** | **Yes** | **`12/24`** | **`50.0%`** | **`42.0`** | **`5,778`** |
| Joint RLVR + Pi (`T=5`) | 104 | Yes | Yes | `10/24` | `41.7%` | `45.9` | `6,160` |

### Untouched Holdout Gate & Full Paired `DeepSWE-113`

![RLVR Stability and Paired Benchmarks](docs/charts/rlvr_and_benchmarks_summary.png)

| Split | Matched Valid `N` | Stock `Qwen4` (`T=1`) | Frozen `LP_u01_t4` (`T=4`) | Delta | 95% Repo-Cluster Bootstrap CI | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `external_dev_24` *(selection)* | `24/24` | `10/24` (`41.67%`) | **`12/24` (`50.00%`)** | `+8.33 pp` | `[-16.67, +29.17]` pp | `0.7266` |
| `external_gate_16` *(untouched)* | `16/16` | `6/16` (`37.50%`) | **`6/16` (`37.50%`)** | `+0.00 pp` | `[-25.00, +25.00]` pp | `1.0000` |
| External-40 Combined | `40/40` | `16/40` (`40.00%`) | **`18/40` (`45.00%`)** | `+5.00 pp` | `[-12.50, +22.50]` pp | `0.7744` |
| **`DeepSWE-113` *(final exam)*** | **`107/113`** | **`3/107` (`2.80%`)** | **`3/107` (`2.80%`)** | **`+0.00 pp`** | **`[-4.63, +4.55]` pp** | **`1.0000`** |

See [`docs/LEARNING_LOG.md`](docs/LEARNING_LOG.md) for the complete story — including the v1 sealed-gate diagnosis, Stage 1B SFT overfitting catch, fixing the `exp(20)` KL gradient spike during RLVR, why zero-shot `T=4` outperformed every single control on `external_dev_24`, and why greenfield DeepSWE-113 at `effort=off` saturates near `2.8%`.

---

## Repository Layout

- `src/qwen4_looped_pi/`: Open-Channel v4.2-Pi PyTorch wrapper, `DetachedProgressiveHeadLoss`, Stage 1A/1B SFT, `T=3` Depth-Contrastive GSPO RLVR (`training_rlvr.py`), Pi DeepSWE harness (`pi_pier_agent.py`), and paired statistics runner.
- `vllm_qwen4_loop/`: Custom vLLM plugin (`LoopedQwen4MoeForConditionalGeneration`, `LoopedWorkerExtension`, pointer-invariant hot-reload, `FULL_DECODE_ONLY` CUDA graphs, Engram CPU offload, tool-call-guarded `LoopCD-Hidden`).
- `mlx_qwen4_loop/`: Apple Silicon MLX sidecar exporter, OpenAI-compatible Pi server (`serve_mlx.py` with `--preset unsloth-dynamic`, `94.4%` prefix reuse, tool-guarded `LoopCD-Hidden`), and `beamivalice/sushi` Cooler Pack exporter (`export_sushi.py`).
- `scripts/`: End-to-end Colab fast-boot, Stage 1A/1B training, alternating RLVR orchestrator (`run_rlvr_iterations.py`), evaluation drivers (`run_profile_eval.py`, `run_split_eval.py`), and release packager (`export_release_artifacts.py`).
- `docs/`: Full chronological [`LEARNING_LOG.md`](docs/LEARNING_LOG.md) and publication charts (`docs/charts/`).
- `logs/colab/`: Archived raw Colab training and vLLM boot logs.
- `research/`: Design blueprints and Harness Hub / RLVR forensics reports.

## Quickstart

### Apple Silicon Mac (`uv` + MLX + Unsloth Dynamic + `pi`)

Requires macOS 14.0+, `uv`, and Git. Run from the repository root:

```bash
git clone https://github.com/xdanny/qwen4-looped-pi.git
cd qwen4-looped-pi

# 1. Create a pinned Python 3.12 MLX environment
uv venv .venv-mlx --python 3.12
uv pip install --python .venv-mlx/bin/python \
  'mlx==0.32.5' 'safetensors>=0.8.0' ml-dtypes huggingface-hub tiktoken \
  'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca'

# 2. Download the winning 30 MB T=4 (88-layer) MLX sidecar
.venv-mlx/bin/hf download xdannys9/Qwen4-35B-A3B-looped-pi-adapted \
  --include "mlx/default_t4/*" --local-dir ./weights

# 3. Serve locally on 32-48 GB+ Apple Silicon Macs (Unsloth Dynamic v3.1)
.venv-mlx/bin/python -m mlx_qwen4_loop.serve_mlx \
  --preset unsloth-dynamic \
  --sidecar ./weights/mlx/default_t4 \
  --port 8080 --metrics
```

In a second terminal, print the matching `~/.pi/agent/models.json` provider config for `@earendil-works/pi-coding-agent@1.8.0`:

```bash
.venv-mlx/bin/python -m mlx_qwen4_loop.serve_mlx --print-pi-config
```

Switch `--sidecar` to `./weights/mlx/default_t3` or `./weights/mlx/default_t2` (downloading `--include "mlx/default_t3/*"` or `"mlx/default_t2/*"`) for lower latency, or see [`mlx_qwen4_loop/README.md`](mlx_qwen4_loop/README.md) for `beamivalice/sushi` Cooler Packs (`sushi/default_t2`, `sushi/default_t3`) and 64/128 GB Mac presets.

### NVIDIA GPU (`uv` + `vllm_qwen4_loop`)

```bash
uv pip install --no-deps -e . -e ./vllm_qwen4_loop
hf download xdannys9/Qwen4-35B-A3B-looped-pi-adapted \
  --include "adapter.safetensors" --include "profile_t4.json" --local-dir ./weights

QWEN4_LOOP_PROFILE=./weights/profile_t4.json \
  vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --tokenizer-mode qwen4 \
  --hf-overrides '{"architectures":["LoopedQwen4MoeForConditionalGeneration"]}' \
  --worker-extension-cls vllm_qwen4_loop.worker_ext.LoopedWorkerExtension \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

## Running Tests

```bash
PYTHONPATH=src:. uv run pytest -q
```
