# Run Qwen4 Looped + Pi on Apple Silicon

On a 32–48 GB Apple Silicon Mac, use `--preset unsloth-dynamic` with the Looped + Pi sidecar exported for two or three passes. Pi connects to the server at `http://127.0.0.1:8080/v1`. The same sidecar works with each supported base and sets the loop depth, Pi weights and LoopCD-Hidden settings. You can change reasoning effort per request.

## 1. Export a trained checkpoint

Run these commands from the repository root on the machine that has the training checkpoint. The exporter uses CPU PyTorch and safetensors. Set `profile` to the actual profile produced by training.

```bash
python -m pip install torch safetensors numpy
profile=/path/to/checkpoint/profile.json
python -m mlx_qwen4_loop.export_mlx \
  --profile "$profile" --num-passes 2 --pi-enabled \
  --out-dir qwen4-pi-t2
```

The exporter reads either the sibling files `loop_adapter.safetensors` and `pi_adapter.safetensors`, or the unified `adapter.safetensors`. It checks the source digests in the profile. Copy the complete `qwen4-pi-t2` directory to the Mac. It contains `loop_adapter_mlx.safetensors` and `loop_adapter_mlx.json`. The server verifies the tensor file against the SHA-256 digest in the JSON file.

Omit policy flags to keep the training profile's settings. Set a guidance strength with `--loop-cd-omega 0.15`, or use `--loop-cd-omega 0` to disable it. Use `--loop-cd-ref previous` for the preceding Core exit and `--no-loop-cd-rms-match` to disable per-stream RMS matching. Use `--num-passes 3` for three passes, `--no-pi-enabled` for the loop-only policy, or `--num-passes 1 --no-pi-enabled` for the stock control. Export each policy into its own directory. For Pi alone, this command also writes a standard MLX-LM adapter targeting Q/K/V/O at physical layers 15, 19, 23, 27 and 31.

```bash
python -m mlx_qwen4_loop.export_mlx \
  --profile "$profile" --pi-only --out-dir qwen4-pi-t1
```

## 2. Install the Mac runtime

On an Apple Silicon Mac with Python 3.12 and Git, open a terminal in this repository. The commands below run the serving module directly from the checkout. The pinned MLX-LM revision provides the QSA and Gated DeltaNet layers and their cache implementations. [MLX-LM source](https://github.com/ml-explore/mlx-lm/tree/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/qwen4_exp)

```bash
python3.12 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install 'mlx==0.32.5' 'safetensors>=0.8.0' ml-dtypes huggingface-hub tiktoken \
  'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca'
```

## 3. Start the server

Set `--sidecar` to the exported directory on the Mac. The first launch downloads the pinned shards containing text weights and the official tokenizer. Later launches reuse the Hugging Face cache.

```bash
python -m mlx_qwen4_loop.serve_mlx \
  --preset unsloth-dynamic --sidecar /path/to/qwen4-pi-t2 --metrics
```

Unsloth Dynamic v3.1 keeps the token embeddings, output head, Gated DeltaNet (GDN) and QSA projections, and shared experts at 8 bits. The routed experts use 4-bit gate and up projections and 5-bit down projections. That mix keeps the decoder at 20.94 GiB while preserving 8-bit precision at the attention and shared-expert sites the adapters update. MLX multiplies the packed weights directly. The server uses the exported BF16 LoRA factors to compute each delta in FP32 and adds it to the projection output. [Unsloth quantization config](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/blob/a24adf00bacd9ff46c46471bc98c6985fca48b9d/config.json)

| Mac memory | Preset | Equivalent `--base-model` | Text decoder weights | Mapped Engram | Pack on disk |
|---|---|---|---:|---:|---:|
| 32–48 GB (recommended) | `unsloth-dynamic` | `unsloth/Qwen4-35B-A3B-MLX-4bit` | 20.94 GiB | 10.73 GiB | 32.50 GiB |
| 32 or 36 GB | `32gb` | `mlx-community/Qwen4-35B-A3B-4bit-text` | 18.39 GiB | 10.73 GiB | 29.11 GiB |
| 48 GB | `48gb` | `mlx-community/Qwen4-35B-A3B-6bit-text` | 26.54 GiB | 15.50 GiB | 42.04 GiB |
| 64 GB | `64gb` | `mlx-community/Qwen4-35B-A3B-8bit` | 34.67 GiB | 20.27 GiB | 55.77 GiB |
| 128 GB | `128gb` | `Qwen/Qwen4-35B-A3B` (BF16) | 65.26 GiB | 38.15 GiB | 105.84 GiB |

Omitting both `--preset` and `--base-model` selects `32gb`. The table gives tensor sizes from the pinned checkpoints. The Unsloth text server downloads 31.67 GiB of weights, including Engram. Its full pack also contains a separate vision shard. Actual peak memory depends on the sidecar, cache, scratch buffers and resident Engram pages. Check the peak on your Mac at your target context length. On a smaller Mac, `--context 8192 --max-tokens 2048` also limits how large a conversation Pi can send. [Checkpoint measurements and sources](../research/astra_mlx_optimization.md)

The default `--engram mmap` gathers the requested rows from the SSD-backed table. macOS can retain hot pages. With `--engram ram`, the server copies the entire table into host memory at startup. Pass `--base-model` for a local indexed checkpoint, a pinned ID from the table, the mlx-community 4/6-bit multimodal packs or the oQ4e/oQ6e/oQ8e MTP packs. The existing `--model mlx-community/Qwen4-35B-A3B-oQ4e-mtp` command also works. Serving uses the text decoder. For offline use, add `--tokenizer-dir` with the official `tiktoken.model`, `encoding_qwen4.py` and `tokenizer_config.json`. [Pinned tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md)

In another terminal, check the model name and request a streamed response.

```bash
curl -sS http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-loop-pi","messages":[{"role":"user","content":"Print hello in Python."}],"stream":true,"reasoning_effort":"off","max_tokens":128}'
```

## 4. Connect Pi

Install Pi 1.8.0 with Node 22.19 or newer. From the repository root, print the provider block matching the server. If you changed `--port`, `--model-id`, `--context` or `--max-tokens`, pass the same options to `--print-pi-config`.

```bash
npm install -g @earendil-works/pi-coding-agent@1.8.0
.venv-mlx/bin/python -m mlx_qwen4_loop.serve_mlx --print-pi-config
```

For a new `~/.pi/agent/models.json`, the default server uses this configuration.

```json
{
  "providers": {
    "qwen4-mlx": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{
        "id": "qwen4-loop-pi",
        "name": "Qwen4 Looped + Pi",
        "reasoning": true,
        "input": ["text"],
        "thinkingLevelMap": {"off":"off","minimal":null,"low":"low","medium":null,"high":"high","xhigh":"xhigh","max":null},
        "cost": {"input":0,"output":0,"cacheRead":0,"cacheWrite":0},
        "contextWindow": 32768,
        "maxTokens": 8192,
        "compat": {
          "thinkingFormat": "qwen",
          "supportsReasoningEffort": true,
          "supportsDeveloperRole": false,
          "supportsStore": false,
          "supportsUsageInStreaming": true,
          "requiresReasoningContentOnAssistantMessages": true
        }
      }]
    }
  }
}
```

To merge the generated provider into an existing file, run the following in the same terminal.

```bash
.venv-mlx/bin/python -m mlx_qwen4_loop.serve_mlx --print-pi-config > /tmp/qwen4-pi-models.json
.venv-mlx/bin/python - <<'PY'
import json
import os
import tempfile
from pathlib import Path

path = Path.home() / ".pi" / "agent" / "models.json"
path.parent.mkdir(parents=True, exist_ok=True)
config = json.loads(path.read_text()) if path.exists() else {}
provider = json.loads(Path("/tmp/qwen4-pi-models.json").read_text())
config.setdefault("providers", {}).update(provider["providers"])
with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
    json.dump(config, out, indent=2)
    out.write("\n")
os.replace(out.name, path)
PY
pi --model qwen4-mlx/qwen4-loop-pi --thinking low
```

Pi uses its `openai-completions` provider. Select `off`, `low`, `high` or `xhigh` with `/thinking`. Reasoning arrives in `reasoning_content`. Completed native tool calls arrive as OpenAI `tool_calls` with IDs that Pi can return on the next turn. To check the round trip in your project, ask Pi to use its read tool on a file and quote its first line.

## 5. Measure a cold and warm turn

Run the following command with the same preset and sidecar you serve. It generates 32 greedy tokens for each of three trials using a fixed conversation, then checks the raw first-token logits byte for byte and compares all greedy tokens on the two follow-ups. Use `--benchmark-tokens` to change the output length.

```bash
python -m mlx_qwen4_loop.serve_mlx --preset unsloth-dynamic \
  --sidecar /path/to/qwen4-pi-t2 --benchmark
```

The benchmark prints the selected configuration, a JSON line per trial and the parity result. Each trial reports newly processed prompt tokens per second, decode tokens per second after the first token, time to first token, cached tokens and the fraction of requests with a prefix hit. `peak_metal_gib` measures peak active MLX memory on Metal. `peak_process_rss_gib` includes resident CPU pages. Both are process high-water marks and can overlap. Use `--metrics` to log the same fields while serving Pi. Streaming clients requesting usage also get `usage.prompt_tokens_details.cached_tokens`.

The server decodes one request at a time and retains one input prefix through its last complete message. Reuse requires every token in that prefix to match. A tool-schema edit or an earlier history edit that changes the prefix starts a cold prefill. Replayed assistant output after the saved boundary is processed again. Use `--no-prefix-cache` to measure independent requests and `--no-fuse-projections` to compare separate projections.
