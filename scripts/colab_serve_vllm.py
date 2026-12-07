"""Start the Qwen4 vLLM server and its Colab tunnel."""

import json
import os
import re
import secrets
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = 8000
MODEL_DIR = "/content/models/Qwen4-35B-A3B-FP8"
LOOP_ARCH = "LoopedQwen4MoeForConditionalGeneration"


def _extra_options(extra):
    tokens = shlex.split(extra) if isinstance(extra, str) else list(extra)
    options = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            raise ValueError(f"Expected a vLLM option, got {token!r}")
        key, equals, first = token.partition("=")
        name, dot, field = key.partition(".")
        key = name.replace("_", "-") + dot + field.replace("-", "_")
        vals = [first] if equals else []
        i += 1
        while i < len(tokens) and not tokens[i].startswith("--"):
            vals.append(tokens[i])
            i += 1
        if key in options and options[key] != vals:
            raise ValueError(f"Conflicting duplicate {key}")
        options[key] = vals
    return options


def build_serve_args(model_dir=MODEL_DIR, served_name=None, api_key=None, *, capability, policy=None,
                     env=None, extra_args=None, port=PORT):
    """Build an argv without probing CUDA or starting a process. A profile enables the plugin."""
    env = os.environ if env is None else env
    sm = capability[0] * 10 + capability[1] if isinstance(capability, (tuple, list)) else capability
    loop = bool(policy) if policy is not None else bool(env.get("QWEN4_LOOP_PROFILE"))
    extra = _extra_options(env.get("VLLM_EXTRA_ARGS", "") if extra_args is None else extra_args)
    indexer = env.get("QWEN4_INDEXER_KV_DTYPE", "bf16")
    api_key = api_key or env.get("VLLM_API_KEY") or f"q4-{secrets.token_hex(16)}"
    options = {
        "--served-model-name": [served_name or env.get("SERVED_MODEL_NAME", "qwen4-base-t1")],
        "--trust-remote-code": [], "--language-model-only": [], "--tensor-parallel-size": ["1"],
        "--max-model-len": ["65536"], "--max-num-seqs": ["6"], "--kv-cache-dtype": ["bfloat16"],
        "--enable-prefix-caching": [], "--enable-auto-tool-choice": [], "--tool-call-parser": ["qwen4"],
        "--reasoning-parser": ["qwen4"], "--gpu-memory-utilization": ["0.92"],
        "--host": ["127.0.0.1"], "--port": [str(port)], "--api-key": [api_key],
    }
    configs = {"--attention-config": {"indexer_kv_dtype": indexer}}
    if loop:
        options["--tokenizer-mode"] = ["qwen4"]
        options["--worker-extension-cls"] = ["vllm_qwen4_loop.worker_ext.LoopedWorkerExtension"]
        configs["--hf-overrides"] = {"architectures": [LOOP_ARCH]}
        configs["--additional-config"] = {"gdn_prefill_backend": "triton"}
        strip = extra.pop("--strip-zero-loras", None)
        if strip not in (None, []):
            raise ValueError("--strip-zero-loras takes no value")
        if strip is not None or env.get("QWEN4_STRIP_ZERO_LORAS") == "1":
            configs["--additional-config"]["qwen4_loop_strip_zero_loras"] = True
        if env.get("QWEN4_OMIT_ENGRAM_CONFIG") != "1":
            # Omitting the flag on the pinned build auto-enables offload for a registered PLE.
            configs["--engram-config"] = {"cpu_offload": env.get("QWEN4_DISABLE_ENGRAM_OFFLOAD") != "1"}
        if env.get("QWEN4_ENFORCE_EAGER") == "1" or "--enforce-eager" in extra:
            if any(k.split(".")[0] == "--compilation-config" for k in extra):
                raise ValueError("--enforce-eager conflicts with --compilation-config")
            options["--enforce-eager"] = []
        else:
            configs["--compilation-config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    elif env.get("QWEN4_ENFORCE_EAGER") == "1":
        options["--enforce-eager"] = []
    for flag, defaults in configs.items():
        overrides = {}
        if flag in extra:
            values = extra.pop(flag)
            if len(values) != 1 or not isinstance(obj := json.loads(values[0]), dict):
                raise ValueError(f"{flag} needs a JSON object")
            overrides.update(obj)
        for key in list(extra):
            if key.startswith(flag + "."):
                field = key[len(flag) + 1:]
                values = extra.pop(key)
                if len(values) != 1:
                    raise ValueError(f"{key} needs one value")
                try:
                    value = json.loads(values[0])
                except json.JSONDecodeError:
                    value = values[0]
                if field in overrides and overrides[field] != value:
                    raise ValueError(f"Conflicting duplicate {key}")
                overrides[field] = value
        cfg = defaults | overrides
        if flag == "--attention-config":
            indexer = cfg["indexer_kv_dtype"]
        if flag == "--engram-config" and env.get("QWEN4_DISABLE_ENGRAM_OFFLOAD") == "1" and cfg["cpu_offload"]:
            raise ValueError("--engram-config conflicts with disabled Engram offload")
        options[flag] = [json.dumps(cfg, separators=(",", ":"))]
    for key in extra:
        opposite = "--" + key[5:] if key.startswith("--no-") else "--no-" + key[2:]
        if opposite in extra:
            raise ValueError(f"Conflicting {key} and {opposite}")
        options.pop(opposite, None)
    options.update(extra)
    if indexer not in ("bf16", "fp8") or (sm < 89 and (indexer == "fp8" or options["--kv-cache-dtype"] != ["bfloat16"])):
        raise ValueError("Select BF16 main and indexer caches below SM89")
    return [env.get("VLLM_BIN", "vllm"), "serve", str(model_dir),
            *(arg for option, values in options.items() for arg in (option, *values))]


def main():
    import torch

    argv = build_serve_args(capability=torch.cuda.get_device_capability())
    port = int(argv[argv.index("--port") + 1])
    served = argv[argv.index("--served-model-name") + 1]
    key_idx = argv.index("--api-key") + 1
    api_key = argv[key_idx]
    redacted = list(argv)
    keys = []
    for i in range(key_idx, len(argv)):
        if argv[i].startswith("--"):
            break
        keys.append(argv[i])
        redacted[i] = "<redacted>"
    for pattern in ("[v]llm serve", "[v]llm.entrypoints", "VLLM::EngineCore", "[c]loudflared"):
        subprocess.run(["pkill", "-9", "-f", pattern], check=False)
    time.sleep(4)
    root = Path("/content")
    server_log, cf_log = root / "vllm_server.log", root / "cloudflared.log"
    print("Launching vLLM", shlex.join(redacted), flush=True)
    with server_log.open("w") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    local = f"http://127.0.0.1:{port}"
    with cf_log.open("w") as log:
        subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", local],
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    tunnel_url = None
    for _ in range(30):
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", cf_log.read_text())
        if match:
            tunnel_url = match.group()
            break
        time.sleep(1)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    started = time.monotonic()
    while time.monotonic() - started < 600 and proc.poll() is None:
        try:
            with urllib.request.urlopen(urllib.request.Request(local + "/v1/models", headers=headers), timeout=5) as r:
                if r.status == 200:
                    print("VLLM READY", [m["id"] for m in json.load(r)["data"]], flush=True)
                    break
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5)
    else:
        tail = server_log.read_text()[-3500:]
        for key in keys:
            tail = tail.replace(key, "<redacted>")
        raise SystemExit("vLLM startup failed\n" + tail)

    def call_chat(prompt, limit):
        body = {"model": served, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
                "max_tokens": limit, "chat_template_kwargs": {"reasoning_effort": "off"}}
        request = urllib.request.Request(local + "/v1/chat/completions", json.dumps(body).encode(), headers=headers)
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=120) as r:
            return json.load(r)["usage"]["completion_tokens"] / (time.monotonic() - start)

    call_chat("Say ok.", 8)
    rate = call_chat("Write Dijkstra's shortest path algorithm in Python using heapq and type annotations.", 192)
    info = {"tunnel_url": tunnel_url, "api_key": api_key, "model": served, "tok_s_1stream": round(rate, 2)}
    (root / "vllm_connection.json").write_text(json.dumps(info, indent=2))
    print("CONNECTION_JSON:" + json.dumps({**info, "api_key": "<redacted>"}), flush=True)


if __name__ == "__main__":
    main()
