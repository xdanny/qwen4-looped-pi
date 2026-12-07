"""Regression tests for single-thread MLX generation affinity in serve_mlx."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from mlx_qwen4_loop.serve_mlx import Service, handler


class _StubTokenizer:
    end = {99}
    think_end = 98
    call_open = 97
    call_close = 96

    def render(self, messages, tools, effort, preserve):
        return [1, 2, 3, len(messages)]

    def token_bytes(self, token):
        return f"t{token} ".encode()

    def parse_call(self, ids, tools):
        raise AssertionError("No tool calls expected in stub tokenizer")


def _post_chat(port: int, content: str, *, stream: bool = False) -> bytes:
    body = json.dumps({
        "model": "test-model",
        "messages": [{"role": "user", "content": content}],
        "reasoning_effort": "off",
        "stream": stream,
        "max_tokens": 8,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.read()


def test_threading_http_server_keeps_all_generation_on_one_thread():
    """Successive ThreadingHTTPServer requests run generate() and close() on the same worker thread."""
    gen_threads: list[tuple[int, str]] = []
    close_threads: list[tuple[int, str]] = []
    handler_threads: set[str] = set()

    def generate(prompt, limit, sampling):
        cur = threading.current_thread()
        gen_threads.append((cur.ident, cur.name))
        try:
            yield 10
            yield 11
            yield 99
            yield 12  # Must not be decoded after end token.
        finally:
            end = threading.current_thread()
            close_threads.append((end.ident, end.name))
            generate.last_metrics = {"cached_tokens": len(gen_threads) - 1}

    generate.last_metrics = {}
    service = Service(_StubTokenizer(), generate, "test-model", 1024, 128)
    base_handler = handler(service)

    class TrackingHandler(base_handler):
        def do_POST(self):
            handler_threads.add(threading.current_thread().name)
            super().do_POST()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), TrackingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for i in range(4):
            raw = _post_chat(server.server_port, f"turn {i}", stream=(i % 2 == 1))
            if i % 2 == 0:
                data = json.loads(raw)
                assert data["choices"][0]["message"]["content"] == "t10 t11 "
                assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == i
            else:
                assert b"data: [DONE]" in raw
    finally:
        server.shutdown()
        server.server_close()
        service.close()

    assert len(handler_threads) == 4
    assert len(gen_threads) == 4
    assert len(close_threads) == 4
    assert len(set(gen_threads)) == 1
    assert gen_threads[0][1] == "mlx-generate"
    assert gen_threads[0][1] not in handler_threads
    assert set(close_threads) == set(gen_threads)


def test_early_close_cancels_worker_without_extra_tokens_and_propagates_errors():
    """Closing Service.events() early stops generation on the worker thread and errors propagate cleanly."""
    yielded: list[int] = []
    closed_on: list[int] = []

    def generate(prompt, limit, sampling):
        tid = threading.get_ident()
        try:
            if prompt[-1] == 2:
                raise RuntimeError("boom on worker")
            for tok in range(1, 20):
                yielded.append(tok)
                yield tok
        finally:
            closed_on.append(tid)
            generate.last_metrics = {"cached_tokens": 0}

    generate.last_metrics = {}
    service = Service(_StubTokenizer(), generate, "test-model", 1024, 128)
    try:
        prepared = service.prepare({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "off",
            "max_tokens": 10,
        })
        ev = service.events(prepared)
        assert next(ev)[0] == {"role": "assistant"}
        assert next(ev)[0] == {"content": "t1 "}
        ev.close()
        assert yielded == [1]
        assert len(closed_on) == 1

        failing = service.prepare({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "user", "content": "b"},
            ],
            "reasoning_effort": "off",
            "max_tokens": 10,
        })
        ev2 = service.events(failing)
        assert next(ev2)[0] == {"role": "assistant"}
        with pytest.raises(RuntimeError, match="boom on worker"):
            next(ev2)
        assert len(closed_on) == 2
        assert closed_on[0] == closed_on[1]
    finally:
        service.close()


def test_cleanup_failure_on_normal_end_token_propagates():
    """Exceptions raised in generator finally blocks on normal stops propagate instead of returning 200 OK."""

    def generate(prompt, limit, sampling):
        try:
            yield 10
            yield 99  # normal end token
        finally:
            raise RuntimeError("cache publish failed")

    generate.last_metrics = {}
    service = Service(_StubTokenizer(), generate, "test-model", 1024, 128)
    try:
        prepared = service.prepare({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "off",
            "max_tokens": 10,
        })
        with pytest.raises(RuntimeError, match="cache publish failed"):
            list(service.events(prepared))
    finally:
        service.close()
