# Run v4.2-Pi on an Apple Silicon Mac

On a 32–48 GB Mac, use **Option A** with `--preset unsloth-dynamic` to run the joint Looped + Pi adapter. Pi connects at `http://127.0.0.1:8080/v1`. The same native adapter works with the 64 GB and 128 GB MLX presets. **Option B** runs the adapter on a Qwen4 Cooler Pack with sushi’s native Zig/Metal engine.

T=2 runs the 16-layer Core twice. T=3 runs it three times. Both v4.2-Pi adapters apply Pi to Q/K/V/O on the final visit to Core layers 15, 19, 23 and 27 and once at Coda layer 31. Choose the sidecar for the depth and runtime you want.

## Export the sidecars

If you already have the release, skip to your runtime. To reproduce the CPU export, run these commands from the repository root on the machine holding the checkpoint. Set `profile` to a later checkpoint to serve its learned Pi weights.

```bash
python -m pip install torch safetensors numpy
profile=checkpoints/rlvr_v42/init_lp_0000/profile.json
for depth in 2 3; do
  python -m mlx_qwen4_loop.export_mlx \
    --profile "$profile" --num-passes "$depth" --pi-enabled --strip-zero-loras \
    --out-dir "release/mlx/default_t$depth"
done
python -m mlx_qwen4_loop.export_sushi --profile "$profile" --out-dir release
```

Both exporters accept the unified `adapter.safetensors` or the sibling files `loop_adapter.safetensors` and `pi_adapter.safetensors` and check the profile’s source digests. Copy the chosen directories to the same paths under `release/` on the Mac. Each contains `loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors`. The native server verifies the SHA-256 in the manifest.

The `init_lp_0000` joint checkpoint contains 46 loop bridge tensors and 40 Pi tensors. All 20 Pi B matrices are zero at initialization. Both exporters omit the inactive pairs in the commands above. The exported T=2 sidecars each have 26 tensors and the T=3 sidecars each have 36. A checkpoint with 20 nonzero Pi pairs adds 40 tensors at either depth with this bridge. [Measured file sizes](../research/astra_mlx_optimization.md#dry-run-with-the-v42-pi-checkpoint)

For native MLX, omit policy flags to preserve the profile, or export each variation to its own directory. `--loop-cd-omega 0.15` sets the guidance strength and `--loop-cd-omega 0` disables it. `--loop-cd-ref previous` selects the preceding Core exit. `--no-loop-cd-rms-match` disables RMS matching. Use `--no-pi-enabled` for a loop-only policy or `--num-passes 1 --no-pi-enabled` for the stock control with this profile. For Pi alone, this command also writes a standard MLX-LM adapter.

```bash
python -m mlx_qwen4_loop.export_mlx \
  --profile "$profile" --pi-only --out-dir qwen4-pi-t1
```

## Option A with MLX and Unsloth Dynamic v3.1

### Install the Mac runtime with `uv`

On an Apple Silicon Mac with macOS 14.0 or later, `uv`, and Git, open a terminal in the repository root. The commands below install the pinned MLX/MLX-LM stack (which provides QSA and Gated DeltaNet layers and their cache implementations) and download the released `T=4` sidecar from Hugging Face. [MLX 0.32.5 wheels](https://pypi.org/project/mlx/0.32.5/#files) · [MLX-LM source](https://github.com/ml-explore/mlx-lm/tree/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/models/qwen4_exp)

```bash
uv venv .venv-mlx --python 3.12
uv pip install --python .venv-mlx/bin/python \
  'mlx==0.32.5' 'safetensors>=0.8.0' ml-dtypes huggingface-hub tiktoken \
  'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca'

# Download the winning 30 MB T=4 (88-layer) sidecar (or swap default_t4 for default_t3 / default_t2)
.venv-mlx/bin/hf download xdannys9/Qwen4-35B-A3B-looped-pi-adapted \
  --include "mlx/default_t4/*" --local-dir ./weights
```

### Start the server

From the repository root on the Mac, start the four-pass (`T=4`) server (or set `--sidecar` to `./weights/mlx/default_t3` or `./weights/mlx/default_t2` for 3 or 2 passes). The sidecar fixes the loop depth, Pi weights, and guidance settings. You can change reasoning effort per request. The first launch downloads the pinned text shards and the official tokenizer; later launches reuse the Hugging Face cache.

```bash
.venv-mlx/bin/python -m mlx_qwen4_loop.serve_mlx \
  --preset unsloth-dynamic --sidecar ./weights/mlx/default_t4 --port 8080 --metrics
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

### Connect Pi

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

### Measure a cold and warm turn

Run the following command with the same preset and sidecar you serve. It generates 32 greedy tokens for each of three trials using a fixed conversation, then checks the raw first-token logits byte for byte and compares all greedy tokens on the two follow-ups. Use `--benchmark-tokens` to change the output length.

```bash
python -m mlx_qwen4_loop.serve_mlx --preset unsloth-dynamic \
  --sidecar release/mlx/default_t3 --benchmark
```

The benchmark prints the selected configuration, a JSON line per trial and the parity result. Each trial reports newly processed prompt tokens per second, decode tokens per second after the first token, time to first token, cached tokens and the fraction of requests with a prefix hit. `peak_metal_gib` measures peak active MLX memory on Metal. `peak_process_rss_gib` includes resident CPU pages. Both are process high-water marks and can overlap. Use `--metrics` to log the same fields while serving Pi. Streaming clients requesting usage also get `usage.prompt_tokens_details.cached_tokens`.

The server decodes one request at a time and retains one input prefix through its last complete message. Reuse requires every token in that prefix to match. A tool-schema edit or an earlier history edit that changes the prefix starts a cold prefill. Replayed assistant output after the saved boundary is processed again. Use `--no-prefix-cache` to measure independent requests and `--no-fuse-projections` to compare separate projections.

In the Linux CPU test, Pi 1.8.0 read a file in a scripted tool call and reused **810 of 858 follow-up tokens (94.4%)**. On a reduced mixed-precision decoder, warm and cold replay produced byte-identical continuation logits at T=2 and T=3. The percentage depends on the conversation. Use the benchmark above to measure throughput and peak memory on your Mac.

With a nonzero guidance strength and a v2 profile that sets `loop_cd_guard_tool_calls` to `true`, MLX switches guidance off when it consumes the reserved `<tool_call>` token. Guidance resumes when it consumes `</tool_call>`. Planning and prose use the configured strength. The server restores this state when it reuses a prompt prefix. With `loop_cd_rms_mode="per_stream"`, RMS matching operates on each of the four hidden streams. A positive `loop_cd_outlier_thresh` preserves values whose magnitude exceeds that multiple of the stream RMS and excludes them from matching. The initialization profile disables the guard and sets omega and the threshold to zero.

## Option B with sushi Cooler Packs

Use an Apple Silicon M1 or newer running macOS 26.2 or later. The upstream Qwen4-35B-A3B STQ pack at 4 bits per weight supports Macs with at least 32 GB. The native Cooler engine takes its own base pack and the `sushi/` sidecar. The following build pins the revision with the v4.2 delta-RMS equations and fetches Zig 0.17.1. It requires Homebrew, a macOS SDK of at least 26.2 and Xcode’s Metal Toolchain. [Pinned build instructions](https://github.com/beamivalice/sushi/blob/38f5b8183fead6e43b9b3bd029203da238fcf72b/CONTRIBUTING.md) · [Hardware and pack requirements](https://github.com/beamivalice/sushi/blob/38f5b8183fead6e43b9b3bd029203da238fcf72b/README.md)

```bash
git clone https://github.com/beamivalice/sushi.git sushi-v42
(
  set -e
  cd sushi-v42
  git checkout --detach 38f5b8183fead6e43b9b3bd029203da238fcf72b
  git submodule update --init
  brew bundle install --file=Brewfile
  ./scripts/fetch-zig.sh
  ./scripts/build-mlx.sh
  ./.zig-toolchain/zig build -Doptimize=ReleaseFast
)
export PATH="$PWD/sushi-v42/zig-out/bin:$PATH"
```

With that build’s `sushi` on your `PATH`, run these commands from the directory containing `release/` on the Mac.

```bash
sushi pull qwen4-35b-a3b
sushi serve --model "$HOME/.sushi/models/beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw" \
  --loop "$PWD/release/sushi/default_t3" --loop-depth 3 --loopcd-omega 0
```

For T=2, use `release/sushi/default_t2` and `--loop-depth 2` together. The exporter folds the 46-tensor source bridge for each depth. For a trained `final_pass_only` policy, sushi reads the Pi pairs directly at the final Core pass and at Coda layer 31. The pinned Zig loader opened both initialization exports on Linux. An export that kept the zero Pi pairs verified all 20 rank-32 placements. This release uses omega zero for Cooler. Use Option A for tool-call-guarded guidance or a policy with active first-pass Pi updates. End-to-end Metal speed and peak memory for these sidecars still need a Mac measurement. [Cooler launch examples](https://github.com/beamivalice/sushi/blob/38f5b8183fead6e43b9b3bd029203da238fcf72b/docs/usage.md) · [CPU verification](../research/astra_mlx_optimization.md#dry-run-with-the-v42-pi-checkpoint)
