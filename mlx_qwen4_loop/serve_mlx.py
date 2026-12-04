"""Serve one fixed Qwen4 Looped + Pi policy over the OpenAI Chat Completions API."""

from __future__ import annotations

import argparse
import base64
import codecs
import hashlib
import importlib.util
import json
import math
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import BASES

TOKENIZER_REV = "849378c8db0d4537b7c6731738147378729d8920"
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


class Service:
    def __init__(self, tokenizer, generate, model_id, context, max_tokens):
        self.tok, self.generate, self.model_id = tokenizer, generate, model_id
        self.context, self.max_tokens = context, max_tokens
        self.lock = threading.Lock()

    def prepare(self, body):
        if not isinstance(body, dict) or body.get("model") != self.model_id:
            raise ValueError(f"Select the loaded model {self.model_id}")
        if body.get("n", 1) != 1 or body.get("tool_choice", "auto") not in ("auto", "none", None):
            raise ValueError("Use n=1 and tool_choice auto or none")
        if type(body.get("stream", False)) is not bool:
            raise ValueError("stream must be a boolean")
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
            tokens = iter(self.generate(prompt, limit, sampling))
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
                close = getattr(tokens, "close", None)
                if close:
                    close()
        for event in parser.finish(reason):
            yield event, None, None
        if reason == "stop" and parser.calls:
            reason = "tool_calls"
        usage = {"prompt_tokens": len(prompt), "completion_tokens": count, "total_tokens": len(prompt) + count}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=next(iter(BASES)), help="Pinned pack ID or local model directory")
    parser.add_argument("--model-id", default="qwen4-loop-pi")
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, help="Local copy of the pinned official tokenizer")
    parser.add_argument("--engram", choices=("mmap", "ram"), default="mmap")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--prefill-step-size", type=int, default=256)
    parser.add_argument("--print-pi-config", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.max_tokens <= args.context <= 1048576 or args.prefill_step_size <= 0:
        parser.error("Choose positive token budgets with max-tokens <= context <= 1048576")
    if args.print_pi_config:
        print(json.dumps(pi_config(args.host, args.port, args.model_id, args.context, args.max_tokens), indent=2))
        return
    if not args.sidecar:
        parser.error("--sidecar must point to an exported bundle")

    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    from .looped_qwen4_mlx import load_model

    tokenizer = NativeChat(args.tokenizer_dir)
    model = load_model(args.model, args.sidecar, args.engram)

    def generate(prompt, limit, settings):
        sampler = make_sampler(temp=settings["temperature"], top_p=settings["top_p"],
                               top_k=settings["top_k"], min_p=settings["min_p"])
        modifiers = make_logits_processors(presence_penalty=settings["presence_penalty"],
                                           frequency_penalty=settings["frequency_penalty"],
                                           presence_context_size=args.context, frequency_context_size=args.context)
        steps = generate_step(mx.array(prompt), model, max_tokens=limit, sampler=sampler,
                              logits_processors=modifiers, prefill_step_size=args.prefill_step_size)
        try:
            for token, _ in steps:
                yield int(token)
        finally:
            steps.close()

    service = Service(tokenizer, generate, args.model_id, args.context, args.max_tokens)
    with ThreadingHTTPServer((args.host, args.port), handler(service)) as server:
        print(f"Serving {args.model_id} at http://{args.host}:{args.port}/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
