"""Serve one fixed Qwen4 Looped + Pi policy over the OpenAI Chat Completions API."""

from __future__ import annotations

import argparse
import base64
import codecs
import hashlib
import importlib.util
import json
import math
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import BASES, MAC_PRESETS

TOKENIZER_REV = BASES["Qwen/Qwen4-35B-A3B"]
TOKENIZER_FILES = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
}
EFFORTS = ("off", "low", "high", "xhigh")


class NativeChat:
    """Qwen's segment encoder and token-ID tool parser with a tiktoken vocabulary."""
    def __init__(self, directory=None):
        import tiktoken

        if directory is None:
            from huggingface_hub import snapshot_download
            directory = snapshot_download("Qwen/Qwen4-35B-A3B", revision=TOKENIZER_REV,
                                          allow_patterns=list(TOKENIZER_FILES))
        root = Path(directory)
        for name, digest in TOKENIZER_FILES.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"{name} must match Qwen/Qwen4-35B-A3B@{TOKENIZER_REV}")
        spec = importlib.util.spec_from_file_location("_qwen4_loop_native_encoding", root / "encoding_qwen4.py")
        protocol = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = protocol
        spec.loader.exec_module(protocol)
        config = json.loads((root / "tokenizer_config.json").read_text())
        with (root / "tiktoken.model").open("rb") as f:
            ranks = {base64.b64decode(raw): int(i) for raw, i in (line.split() for line in f if line.strip())}
        known = config["added_tokens_decoder"]
        special = {known.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
                   for i in range(len(ranks), 248320)}
        self.encoding = tiktoken.Encoding("qwen4", pat_str=config["pretokenize_regex"],
                                          mergeable_ranks=ranks, special_tokens=special)
        self.encoder = protocol.Qwen4ChatEncoder(self)
        self.protocol = protocol
        self.end = {special["<|im_end|>"], special["<|endoftext|>"]}
        self.think_end = special["</think>"]
        self.call_open, self.call_close = special["<tool_call>"], special["</tool_call>"]

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode_ordinary(text)

    def decode(self, ids):
        return self.encoding.decode(ids)

    def token_bytes(self, token):
        return self.encoding.decode_single_token_bytes(token)

    def render(self, messages, tools, effort, preserve):
        return self.encoder.render_tokens(messages, tools, reasoning_effort=effort,
                                          preserve_thinking=preserve, add_generation_prompt=True)

    def parse_call(self, ids, tools):
        call, = self.protocol.parse_assistant_response_ids(ids, self)["tool_calls"]
        name, arguments = call["name"], call["arguments"]
        # The native parser JSON-decodes parameter values. Recover original bytes
        # for schema-declared strings (notably numeric-looking paths and text edits).
        props = next((t["function"].get("parameters", {}).get("properties", {}) for t in tools
                      if t["function"]["name"] == name), {})
        for param in self.protocol._PARAMETER_RE.finditer(self.decode(ids[1:-1])):
            key = param["key"]
            if props.get(key, {}).get("type") == "string":
                arguments[key] = param["value"]
        return {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))}


class ReplyParser:
    def __init__(self, tokenizer, effort, tools, stops):
        self.tok, self.tools, self.stops = tokenizer, tools, stops
        self.field = "content" if effort == "off" else "reasoning_content"
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.tool = None
        self.calls = 0
        self.tail = ""
        self.stopped = False

    def _text(self, data, final=False):
        piece = self.decoder.decode(data, final=final)
        if self.field == "content" and self.stops:
            piece = self.tail + piece
            cut = min((pos for s in self.stops if (pos := piece.find(s)) >= 0), default=len(piece))
            if cut < len(piece):
                piece, self.tail, self.stopped = piece[:cut], "", True
            elif not final:
                keep = max((n for s in self.stops for n in range(1, len(s)) if piece.endswith(s[:n])), default=0)
                self.tail = piece[len(piece) - keep:] if keep else ""
                piece = piece[:len(piece) - keep]
            else:
                self.tail = ""
        return [{self.field: piece}] if piece else []

    def push(self, token):
        if self.tool is not None:
            self.tool.append(token)
            if token != self.tok.call_close:
                return []
            function = self.tok.parse_call(self.tool, self.tools)
            self.tool = None
            self.calls += 1
            return [{"tool_calls": [{"index": self.calls - 1, "id": "call_" + uuid.uuid4().hex[:16],
                                     "type": "function", "function": function}]}]
        if self.field == "reasoning_content" and token == self.tok.think_end:
            events = self._text(b"", final=True)
            self.decoder.reset()
            self.field = "content"
            return events
        if self.field == "content" and token == self.tok.call_open:
            events = self._text(b"", final=True)
            self.decoder.reset()
            self.tool = [token]
            return events
        if self.calls:
            return []
        return self._text(self.tok.token_bytes(token))

    def finish(self, reason):
        if self.tool is not None and reason != "length":
            raise ValueError("Qwen4 ended an incomplete tool call")
        return self._text(b"", final=True)


def pi_config(host, port, model, context, max_tokens):
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    if ":" in display_host:
        display_host = f"[{display_host}]"
    return {"providers": {"qwen4-mlx": {
        "baseUrl": f"http://{display_host}:{port}/v1", "api": "openai-completions", "apiKey": "local",
        "models": [{"id": model, "name": "Qwen4 Looped + Pi", "reasoning": True, "input": ["text"],
                    "thinkingLevelMap": {"off": "off", "minimal": None, "low": "low", "medium": None,
                                         "high": "high", "xhigh": "xhigh", "max": None},
                    "cost": dict(input=0, output=0, cacheRead=0, cacheWrite=0),
                    "contextWindow": context, "maxTokens": max_tokens,
                    "compat": {"thinkingFormat": "qwen", "supportsReasoningEffort": True,
                               "supportsDeveloperRole": False, "supportsStore": False,
                               "supportsUsageInStreaming": True, "requiresReasoningContentOnAssistantMessages": True}}]}}}


def _sampling(body, effort):
    defaults = {"temperature": 0.7 if effort == "off" else 1.0, "top_p": 0.8 if effort == "off" else 0.95,
                "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5 if effort == "off" else 0.0,
                "frequency_penalty": 0.0}
    out = {k: body.get(k, v) for k, v in defaults.items()}
    for key, (lo, hi) in {"temperature": (0, 2), "top_p": (0, 1), "min_p": (0, 1),
                           "presence_penalty": (-2, 2), "frequency_penalty": (-2, 2)}.items():
        value = out[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"Invalid {key}")
    if type(out["top_k"]) is not int or not 0 <= out["top_k"] <= 248320:
        raise ValueError("Invalid top_k")
    return out


class _GenerateWorker:
    """Runs all generation and cache cleanup on one persistent thread.

    MLX Metal uses thread-local GPU streams, so running successive
    `ThreadingHTTPServer` requests on ephemeral handler threads can fail when
    reusing cached model states across threads.
    """

    def __init__(self, generate):
        self._generate = generate
        self._jobs: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="mlx-generate", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            prompt, limit, sampling, cancel, ack, out = job
            tokens = None
            error = None
            try:
                tokens = iter(self._generate(prompt, limit, sampling))
                for token in tokens:
                    if cancel.is_set():
                        break
                    ack.clear()
                    out.put(("token", token))
                    ack.wait()
                    if cancel.is_set():
                        break
            except Exception as exc:
                error = exc
            finally:
                close = getattr(tokens, "close", None)
                if close:
                    try:
                        close()
                    except Exception as close_exc:
                        if error is None:
                            error = close_exc
                if error is not None:
                    out.put(("error", error))
                else:
                    out.put(("done", getattr(self._generate, "last_metrics", {})))

    def stream(self, prompt, limit, sampling):
        cancel = threading.Event()
        ack = threading.Event()
        out: queue.Queue = queue.Queue()
        finished = False
        metrics = {}
        self._jobs.put((prompt, limit, sampling, cancel, ack, out))

        def tokens():
            nonlocal finished, metrics
            try:
                while True:
                    kind, payload = out.get()
                    if kind == "token":
                        yield payload
                        ack.set()
                    elif kind == "done":
                        metrics = payload
                        finished = True
                        return
                    elif kind == "error":
                        finished = True
                        raise payload
            finally:
                if not finished:
                    cancel.set()
                    ack.set()
                    while not finished:
                        kind, payload = out.get()
                        if kind == "done":
                            metrics = payload
                            finished = True
                        elif kind == "error":
                            finished = True
                            raise payload

        return tokens(), lambda: metrics

    def close(self):
        self._jobs.put(None)
        self._thread.join(timeout=5)


class Service:
    def __init__(self, tokenizer, generate, model_id, context, max_tokens, *, metrics=False):
        self.tok, self.generate, self.model_id = tokenizer, generate, model_id
        self.context, self.max_tokens = context, max_tokens
        self.metrics = metrics
        self.lock = threading.Lock()
        self._worker = _GenerateWorker(generate)

    def close(self):
        self._worker.close()

    def prepare(self, body):
        if not isinstance(body, dict) or body.get("model") != self.model_id:
            raise ValueError(f"Select the loaded model {self.model_id}")
        if body.get("n", 1) != 1 or body.get("tool_choice", "auto") not in ("auto", "none", None):
            raise ValueError("Use n=1 and tool_choice auto or none")
        if type(body.get("stream", False)) is not bool:
            raise ValueError("stream must be a boolean")
        if not isinstance(body.get("stream_options") or {}, dict):
            raise ValueError("stream_options must be an object")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty array")
        normalized = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("developer", "system", "user", "tool", "assistant"):
                raise ValueError("Invalid message role")
            msg = dict(message)
            if msg["role"] == "developer":
                msg["role"] = "system"
            blocks = msg.get("content")
            if isinstance(blocks, list):
                if any(not isinstance(b, dict) or b.get("type") != "text" for b in blocks):
                    raise ValueError("This text model accepts text content blocks")
                msg["content"] = "".join(b["text"] for b in blocks)
            normalized.append(msg)
        kw = body.get("chat_template_kwargs") or {}
        effort = kw.get("reasoning_effort", body.get("reasoning_effort", "high"))
        if kw.get("enable_thinking", body.get("enable_thinking", True)) is False:
            effort = "off"
        if effort not in EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {EFFORTS}")
        tools = [] if body.get("tool_choice") == "none" else body.get("tools") or []
        if not isinstance(tools, list) or any(t.get("type") != "function" or
                not isinstance(t.get("function", {}).get("name"), str) for t in tools):
            raise ValueError("tools must contain OpenAI function definitions")
        prompt = self.tok.render(normalized, tools, effort, kw.get("preserve_thinking", True))
        cap = body.get("max_completion_tokens", body.get("max_tokens", self.max_tokens))
        if type(cap) is not int or cap <= 0 or len(prompt) >= self.context:
            raise ValueError(f"A positive output budget must fit inside the {self.context}-token context")
        stops = body.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        if not isinstance(stops, list) or len(stops) > 4 or any(not isinstance(s, str) or not s for s in stops):
            raise ValueError("stop must contain at most four nonempty strings")
        return (prompt, min(cap, self.max_tokens, self.context - len(prompt)), _sampling(body, effort),
                ReplyParser(self.tok, effort, tools, stops))

    def events(self, prepared):
        prompt, limit, sampling, parser = prepared
        yield {"role": "assistant"}, None, None
        count, reason = 0, "length"
        with self.lock:
            tokens, get_metrics = self._worker.stream(prompt, limit, sampling)
            try:
                for token in tokens:
                    count += 1
                    if token in self.tok.end:
                        reason = "stop"
                        break
                    for event in parser.push(token):
                        yield event, None, None
                    if parser.stopped:
                        reason = "stop"
                        break
                    if count >= limit:
                        break
            finally:
                tokens.close()
            metrics = get_metrics()
            if self.metrics and metrics:
                print(json.dumps(metrics), file=sys.stderr, flush=True)
        for event in parser.finish(reason):
            yield event, None, None
        if reason == "stop" and parser.calls:
            reason = "tool_calls"
        usage = {"prompt_tokens": len(prompt), "completion_tokens": count, "total_tokens": len(prompt) + count}
        if metrics:
            usage["prompt_tokens_details"] = {"cached_tokens": metrics["cached_tokens"]}
        yield {}, reason, usage


def handler(service):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            payload = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path.rstrip("/") != "/v1/models":
                return self.send_json(404, {"error": {"message": "Unknown endpoint"}})
            self.send_json(200, {"object": "list", "data": [{"id": service.model_id, "object": "model",
                                                             "created": 0, "owned_by": "local"}]})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self.send_json(404, {"error": {"message": "Unknown endpoint"}})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32 * 1024 * 1024:
                    raise ValueError("Invalid request body size")
                body = json.loads(self.rfile.read(size))
                prepared = service.prepare(body)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                return self.send_json(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
            streaming = body.get("stream", False)
            base = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": service.model_id,
                    "object": "chat.completion.chunk" if streaming else "chat.completion"}
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
            events = service.events(prepared)
            try:
                if streaming:
                    self.stream_events(events, base, (body.get("stream_options") or {}).get("include_usage"))
                else:
                    self.complete(events, base)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                problem = {"error": {"message": str(error), "type": "server_error"}}
                if streaming:
                    self.sse(problem)
                    self.sse("[DONE]")
                else:
                    self.send_json(500, problem)
            finally:
                events.close()

        def sse(self, obj):
            text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
            self.wfile.write(("data: " + text + "\n\n").encode())
            self.wfile.flush()

        def stream_events(self, events, base, include_usage):
            for delta, reason, usage in events:
                self.sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})
                if reason and include_usage:
                    self.sse({**base, "choices": [], "usage": usage})
            self.sse("[DONE]")

        def complete(self, events, base):
            content, reasoning, calls = [], [], []
            for delta, finish, usage in events:
                if "content" in delta:
                    content.append(delta["content"])
                if "reasoning_content" in delta:
                    reasoning.append(delta["reasoning_content"])
                for call in delta.get("tool_calls", []):
                    calls.append({k: v for k, v in call.items() if k != "index"})
                if finish:
                    message = {"role": "assistant", "content": "".join(content) or None}
                    if reasoning:
                        message["reasoning_content"] = "".join(reasoning)
                    if calls:
                        message["tool_calls"] = calls
                    self.send_json(200, {**base, "choices": [{"index": 0, "message": message,
                                                              "finish_reason": finish}], "usage": usage})
    return Handler


def benchmark(tokenizer, generate, count, context):
    import mlx.core as mx

    messages = [{"role": "system", "content": "Help maintain the package described below.\n"
                 + "The package exports a Python client and has a test suite.\n" * 24},
                {"role": "user", "content": "How do I run the tests?"}]
    followup = [*messages, {"role": "assistant", "content": "Run pytest."},
                {"role": "user", "content": "How do I run one test?"}]
    settings = _sampling({"temperature": 0.0}, "off")
    outputs, first_logits = [], []
    for label, turns in (("first_turn", messages), ("followup", followup), ("cold_followup", followup)):
        if label == "cold_followup" and generate.cache is not None:
            generate.cache.clear()
        prompt = tokenizer.render(turns, [], "off", True)
        if len(prompt) + count > context:
            raise ValueError(f"Benchmark needs at least {len(prompt) + count} context tokens")
        capture = [] if label != "first_turn" else None
        outputs.append(list(generate(prompt, count, settings, first_logits=capture)))
        if capture is not None:
            first_logits.append(capture[0])
        print(json.dumps({"trial": label, **generate.last_metrics}), flush=True)
    warm, cold = first_logits
    same = mx.array_equal(warm.view(mx.uint8), cold.view(mx.uint8)).item()
    tokens_match = outputs[1] == outputs[2]
    print(json.dumps({"trial": "parity", "first_logits_byte_equal": same, "greedy_tokens_equal": tokens_match,
                      "max_abs_first_logit_diff": mx.max(mx.abs(warm.astype(mx.float32) - cold)).item()}), flush=True)
    if not same or not tokens_match:
        raise RuntimeError("Cached and cold benchmark differ")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--base-model", "--model", help="Pinned Hugging Face ID or local indexed checkpoint")
    base.add_argument("--preset", choices=MAC_PRESETS,
                      help="Use unsloth-dynamic for 32–48 GB Macs. The default preset is 32gb.")
    parser.add_argument("--model-id", default="qwen4-loop-pi")
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, help="Local copy of the pinned official tokenizer")
    parser.add_argument("--engram", choices=("mmap", "ram"), default="mmap")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--prefill-step-size", type=int, default=256)
    parser.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fuse-projections", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--metrics", action="store_true", help="Log throughput, memory and cached tokens per request")
    parser.add_argument("--benchmark", action="store_true", help="Run a two-turn greedy benchmark and cold replay")
    parser.add_argument("--benchmark-tokens", type=int, default=32, help="Fixed output tokens per benchmark trial")
    parser.add_argument("--print-pi-config", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.max_tokens <= args.context <= 1048576 or args.prefill_step_size <= 0:
        parser.error("Choose positive token budgets with max-tokens <= context <= 1048576")
    if args.benchmark and not 0 < args.benchmark_tokens <= args.max_tokens:
        parser.error("Choose 1 <= benchmark-tokens <= max-tokens")
    if args.print_pi_config:
        print(json.dumps(pi_config(args.host, args.port, args.model_id, args.context, args.max_tokens), indent=2))
        return
    if not args.sidecar:
        parser.error("--sidecar must point to an exported bundle")

    from .generation import MLXGenerator
    from .looped_qwen4_mlx import load_model

    tokenizer = NativeChat(args.tokenizer_dir)
    base_model = args.base_model or MAC_PRESETS[args.preset or "32gb"]
    # MLX-LM starts the next forward before yielding a token to ReplyParser.
    # Track these reserved IDs in the model cache during both prefill and decode.
    model = load_model(base_model, args.sidecar, args.engram, fuse_projections=args.fuse_projections,
                       tool_delimiters=(tokenizer.call_open, tokenizer.call_close))
    generate = MLXGenerator(model, tokenizer.end, args.context, args.prefill_step_size, args.prefix_cache)
    if args.benchmark:
        import mlx.core as mx
        policy = getattr(model, "meta", {})
        print(json.dumps({"base_model": base_model, "hub_revision": BASES.get(base_model),
                          "sidecar": str(args.sidecar), "num_passes": getattr(model, "T", 1),
                          "control_t1": policy.get("control_t1", False), "policy_sha256": policy.get("sha256"),
                          "loop_cd_omega": getattr(model, "cd_omega", 0.0),
                          "loop_cd_rms_mode": policy.get("loop_cd_rms_mode", "per_stream"),
                          "loop_cd_outlier_thresh": policy.get("loop_cd_outlier_thresh", 0.0),
                          "loop_cd_guard_active": getattr(model, "guarded", False),
                          "device": str(mx.default_device()), "engram": args.engram,
                          "prefill_step_size": args.prefill_step_size, "prefix_cache": args.prefix_cache,
                          "fuse_projections": args.fuse_projections}), flush=True)
        return benchmark(tokenizer, generate, args.benchmark_tokens, args.context)
    service = Service(tokenizer, generate, args.model_id, args.context, args.max_tokens, metrics=args.metrics)
    try:
        with ThreadingHTTPServer((args.host, args.port), handler(service)) as server:
            print(f"Serving {args.model_id} at http://{args.host}:{args.port}/v1", flush=True)
            server.serve_forever()
    finally:
        service.close()


if __name__ == "__main__":
    main()
