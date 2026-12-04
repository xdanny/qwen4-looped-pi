# Run Qwen4 Looped + Pi on a MacBook Pro

This server runs one exported Qwen4-35B-A3B policy on Apple Silicon. Pi connects to `http://127.0.0.1:8080/v1`. The export fixes the number of Core passes, Pi weights and LoopCD settings. You can change reasoning effort for each request.

## 1. Export a trained checkpoint

Run these commands from the repository root on the machine that has the training checkpoint. The exporter uses CPU PyTorch and safetensors. Set `profile` to the actual profile produced by training.

```bash
python -m pip install torch safetensors numpy
profile=/path/to/checkpoint/profile.json
python -m mlx_qwen4_loop.export_mlx \
  --profile "$profile" --num-passes 2 --pi-enabled --loop-cd-omega 0 \
  --out-dir qwen4-pi-t2
```

The exporter reads either the sibling files `loop_adapter.safetensors` and `pi_adapter.safetensors`, or the unified `adapter.safetensors`. It checks the source digests in the profile. Copy the complete `qwen4-pi-t2` directory to the Mac. It contains `loop_adapter_mlx.safetensors` and `loop_adapter_mlx.json`. The server verifies the tensor file against the SHA-256 digest in the JSON file.

Use `--num-passes 3` for three passes, `--no-pi-enabled` for the loop-only policy, or `--num-passes 1 --no-pi-enabled` for the stock control. Export each policy into its own directory. For Pi alone, this command also writes a standard MLX-LM adapter and its configuration. The LoRA targets Q/K/V/O at physical layers 15, 19, 23, 27 and 31.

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

Set `--sidecar` to the exported directory on the Mac. The first launch downloads the text weight shards and the official tokenizer. Later launches reuse the Hugging Face cache.

```bash
python -m mlx_qwen4_loop.serve_mlx \
  --model unsloth/Qwen4-35B-A3B-MLX-4bit \
  --sidecar /path/to/qwen4-pi-t2 --engram mmap
```

You can also pass `--model mlx-community/Qwen4-35B-A3B-oQ4e-mtp` or a local directory containing either complete pack. For local tokenizer files, pass `--tokenizer-dir` pointing to the official revision's `tiktoken.model`, `encoding_qwen4.py` and `tokenizer_config.json`. The server uses Qwen's native encoder for tools, assistant history and reasoning. [Unsloth pack](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/tree/a24adf00bacd9ff46c46471bc98c6985fca48b9d) · [mlx-community pack](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f) · [Qwen4 tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md)

With `--engram mmap`, the server maps the original Engram shards from SSD. It gathers and dequantizes the requested rows. macOS can keep frequently used pages in memory. With `--engram ram`, it copies the packed tables into host RAM at startup. Both modes allocate fresh GDN and QSA caches for each chat completion and for each logical layer visit. The server decodes one request at a time.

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

To add that block to `~/.pi/agent/models.json` while keeping your other providers and settings, run the following in the same terminal.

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
