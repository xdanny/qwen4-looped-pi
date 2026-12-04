import json
import os
import re
import secrets
import subprocess
import time
import urllib.request

API_KEY = os.environ.get("VLLM_API_KEY") or f"q4-{secrets.token_hex(16)}"
PORT = 8000
MODEL_DIR = "/content/models/Qwen4-35B-A3B-FP8"
SERVED_NAME = os.environ.get("SERVED_MODEL_NAME", "qwen4-base-t1")
EXTRA_ARGS = os.environ.get("VLLM_EXTRA_ARGS", "")
PROFILE_PATH = os.environ.get("QWEN4_LOOP_PROFILE", "")

# Kill any existing vllm / cloudflared
subprocess.run("pkill -f 'vllm.entrypoints.openai.api_server' || true; pkill -f 'vllm serve' || true; pkill -f cloudflared || true", shell=True)
time.sleep(2)

env = os.environ.copy()
loop_args = ""
if PROFILE_PATH:
    env["QWEN4_LOOP_PROFILE"] = PROFILE_PATH
    loop_args = """--hf-overrides '{"architectures":["LoopedQwen4MoeForConditionalGeneration"]}' """

cmd = (
    f"nohup vllm serve {MODEL_DIR} "
    f"--served-model-name {SERVED_NAME} "
    f"--trust-remote-code "
    f"--language-model-only "
    f"--tensor-parallel-size 1 "
    f"--max-model-len 65536 "
    f"--max-num-seqs 6 "
    f"--kv-cache-dtype bfloat16 "
    f"--attention-config.indexer_kv_dtype bf16 "
    f"--enable-prefix-caching "
    f"--enable-auto-tool-choice "
    f"--tool-call-parser qwen4 "
    f"--reasoning-parser qwen4 "
    f"--gpu-memory-utilization 0.92 "
    f"--host 127.0.0.1 --port {PORT} "
    f"--api-key {API_KEY} "
    f"{loop_args}{EXTRA_ARGS} "
    f"> /content/vllm_server.log 2>&1 &"
)
print("Launching vLLM:", cmd, flush=True)
subprocess.run(cmd, shell=True, env=env, check=True)

# Start cloudflared tunnel
cf_cmd = f"nohup cloudflared tunnel --no-autoupdate --url http://127.0.0.1:{PORT} > /content/cloudflared.log 2>&1 &"
subprocess.run(cf_cmd, shell=True, check=True)

# Wait for tunnel URL
tunnel_url = None
for _ in range(30):
    if os.path.exists("/content/cloudflared.log"):
        txt = open("/content/cloudflared.log").read()
        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)
        if m:
            tunnel_url = m.group(0)
            break
    time.sleep(1)

print("TUNNEL_URL:", tunnel_url, flush=True)

# Wait for vLLM /v1/models health (up to 600s for first CUDA graph capture)
ready = False
t0 = time.time()
while time.time() - t0 < 600:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/models",
            headers={"Authorization": f"Bearer {API_KEY}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode())
                print(f"VLLM READY in {time.time()-t0:.1f}s! Models:", [m["id"] for m in data.get("data", [])], flush=True)
                ready = True
                break
    except Exception:
        pass
    # Check if vllm process died
    ps = subprocess.run("pgrep -f '[v]llm serve'", shell=True, capture_output=True)
    if ps.returncode != 0 and time.time() - t0 > 15:
        print("VLLM PROCESS EXITED EARLY! Tail of /content/vllm_server.log:", flush=True)
        print(open("/content/vllm_server.log").read()[-3500:], flush=True)
        raise SystemExit(1)
    time.sleep(5)

if not ready:
    print("VLLM TIMED OUT! Tail of /content/vllm_server.log:", flush=True)
    print(open("/content/vllm_server.log").read()[-3500:], flush=True)
    raise SystemExit(1)

# Quick speed benchmark (2 requests: warmup + timed 128 tokens)
def call_chat(prompt, max_tokens=128, effort="off"):
    body = json.dumps({
        "model": SERVED_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    t_s = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode())
    dt = time.time() - t_s
    ctok = res["usage"]["completion_tokens"]
    return ctok, dt, res["choices"][0]["message"]

call_chat("Say ok.", max_tokens=8, effort="off")
ctok, dt, msg = call_chat("Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq with type annotations.", max_tokens=192, effort="off")
print(f"BENCH off: {ctok} toks in {dt:.2f}s ({ctok/dt:.1f} tok/s)", flush=True)
print("Sample output prefix:", repr((msg.get("content") or "")[:180]), flush=True)

# Write connection info JSON
info = {"tunnel_url": tunnel_url, "api_key": API_KEY, "model": SERVED_NAME, "tok_s_1stream": round(ctok / dt, 2)}
open("/content/vllm_connection.json", "w").write(json.dumps(info, indent=2))
print("CONNECTION_JSON:" + json.dumps(info), flush=True)
