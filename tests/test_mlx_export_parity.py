import json
import os
import subprocess
import threading
import urllib.request
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mlx_qwen4_loop import sidecar_metadata
from mlx_qwen4_loop.export_mlx import export_bundle, main as export_cli
from mlx_qwen4_loop.serve_mlx import NativeChat, Service, TOKENIZER_REV, handler, pi_config
from vllm_qwen4_loop.layers import (
    PI_LAYERS, QSA, TAPS, Policy, digest, expected_shapes, sites, visits,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def raw():
    generator = torch.Generator().manual_seed(4103)
    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.18
    weights = {}
    for name in ("entry", *(f"mixers.{i}" for i in TAPS)):
        prefix = "loop." + name + "."
        entry = name == "entry"
        width, rank = 16, 5 if entry else 3
        weights[prefix + "A"] = rand(rank, 2 * width if entry else width)
        weights[prefix + "B"] = rand(width, rank)
        weights[prefix + "C"] = rand(4, rank)
        for k in (("norm_a", "norm_s") if entry else ("norm",)):
            weights[prefix + k] = rand(4, 4)
        for gate in (("state", "mix") if entry else ("scale", "carry")):
            for term in ("0", "p3", "rem1"):
                weights[prefix + f"g_{gate}_{term}"] = rand(4, 4)
    for i in range(12, 32):
        for site in sites(i):
            key = f"loop.{'core_lora' if i < 28 else 'coda_lora'}.{i}.{site}."
            weights[key + "A"], weights[key + "B"] = rand(2, 4), rand(5, 2)
            if i < 28:
                weights[key + "delta_p3"], weights[key + "delta_rem1"] = rand(2), rand(2)
        if i in PI_LAYERS:
            for site in QSA:
                key = f"pi.lora.{i}.{site}."
                weights[key + "A"], weights[key + "B"] = rand(3, 4), rand(5, 3)
    return weights


def reference_site(raw, i, p, T, pi, site, x):
    loop = (12 <= i < 28 and p > 1) or (28 <= i < 32 and T > 1)
    use_pi = pi and i in PI_LAYERS and site.startswith("self_attn.")
    if not loop and not use_pi:
        return None
    y = 0
    if loop:
        key = f"loop.{'core_lora' if i < 28 else 'coda_lora'}.{i}.{site}."
        z = F.linear(x, raw[key + "A"])
        if i < 28 and p == 3:
            z = z * (1 + raw[key + "delta_p3"])
        if i < 28 and T - p == 1:
            z = z * (1 + raw[key + "delta_rem1"])
        y = y + 2 * F.linear(z, raw[key + "B"])
    if use_pi:
        key = f"pi.lora.{i}.{site.split('.')[-1]}."
        y = y + 2 * F.linear(F.linear(x, raw[key + "A"]), raw[key + "B"])
    return y


def rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def reference_bridge(raw, name, p, T, current, previous):
    w = {k.removeprefix("loop." + name + "."): v for k, v in raw.items() if k.startswith("loop." + name + ".")}
    def gate(key):
        g = w[key + "_0"]
        if p == 3:
            g = g + w[key + "_p3"]
        if T - p == 1:
            g = g + w[key + "_rem1"]
        return g.tanh()
    x, m = current.unflatten(-1, (4, 4)), previous.unflatten(-1, (4, 4))
    if name == "entry":
        v, u = (1 + w["norm_s"]) * m / rms(m), (1 + w["norm_a"]) * x / rms(x)
        z = F.linear(torch.cat([v.flatten(-2), u.flatten(-2)], -1), w["A"])
        d = F.linear(z, w["B"]).reshape_as(x)
        update = gate("g_state") * (v * rms(x) / rms(v) - x) + gate("g_mix") * d * rms(x) / rms(d)
    else:
        z = F.linear(((1 + w["norm"]) * m / rms(m)).flatten(-2), w["A"])
        d = F.linear(z, w["B"]).reshape_as(x)
        z = z + F.linear(((1 + w["norm"]) * x / rms(x)).flatten(-2), w["A"])
        update = gate("g_scale") * x + gate("g_carry") * d * rms(x) / rms(d)
    return (x + F.linear(z, w["C"]).sigmoid().unsqueeze(-1) * update).flatten(-2)


def numpy_bridge(weights, name, p, x, m):
    field = lambda k: weights[f"{name}.{k}"]
    gate = lambda k: weights[f"pass.{p}.{name}.{k}"]
    norm = lambda a: np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-6)
    shape = x.shape
    x, m = x.reshape(*shape[:-1], 4, 4), m.reshape(*shape[:-1], 4, 4)
    if name == "entry":
        v = (1 + field("norm_s")) * m / norm(m)
        u = (1 + field("norm_a")) * x / norm(x)
        z = np.concatenate([v.reshape(shape), u.reshape(shape)], -1) @ field("A").T
        d = (z @ field("B").T).reshape(x.shape)
        update = gate("g_state") * (v * norm(x) / norm(v) - x) + gate("g_mix") * d * norm(x) / norm(d)
    else:
        zm = ((1 + field("norm")) * m / norm(m)).reshape(shape) @ field("A").T
        z = zm + ((1 + field("norm")) * x / norm(x)).reshape(shape) @ field("A").T
        d = (zm @ field("B").T).reshape(x.shape)
        update = gate("g_scale") * x + gate("g_carry") * d * norm(x) / norm(d)
    return (x + update / (1 + np.exp(-(z @ field("C").T)))[..., None]).reshape(shape)


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("T", [1, 2, 3])
@pytest.mark.parametrize("pi", [False, True])
@pytest.mark.parametrize("omega", [0.0, 0.15])
def test_exported_profile_against_unfolded_torch(tmp_path, raw, T, pi, omega, dtype, tolerance):
    policy = Policy(T, pi, omega)
    export_bundle(raw, policy, tmp_path, {}, dtype=dtype)
    meta = sidecar_metadata(tmp_path)
    assert (meta["T"], meta["pi_enabled"], meta["loop_cd_omega"]) == (T, pi, omega)
    stored = load_file(tmp_path / "loop_adapter_mlx.safetensors")
    assert all(t.dtype == dtype for t in stored.values())
    weights = {k: v.float().numpy() for k, v in stored.items()}
    x = torch.linspace(-0.74, 0.86, 24).view(2, 3, 4)
    for v, i, p in visits(T):
        for site in sites(i):
            target = reference_site(raw, i, p, T, pi, site, x)
            key = f"visits.{v}.{site}."
            if target is None:
                assert key + "A" not in weights and key + "B" not in weights
            else:
                y = x.numpy() @ weights[key + "A"].T @ weights[key + "B"].T
                assert np.max(np.abs(y - target.numpy())) < tolerance
    rng = torch.Generator().manual_seed(19)
    anchor = torch.randn(2, 3, 16, generator=rng) * 0.3
    first = torch.randn(2, 3, 16, generator=rng) * 0.4
    reference, result = first, first.numpy()
    for p in range(2, T + 1):
        for name in ("entry", *(f"mixers.{i}" for i in TAPS)):
            current = anchor if name == "entry" else torch.randn(2, 3, 16, generator=rng) * 0.4
            result = numpy_bridge(weights, name, p, current.numpy(), result)
            reference = reference_bridge(raw, name, p, T, current, reference)
            assert np.max(np.abs(result - reference.numpy())) < tolerance
    if T > 1 and omega:
        z = reference + omega * (reference - first)
        target = z * (rms(reference.unflatten(-1, (4, 4))) / rms(z.unflatten(-1, (4, 4)))).expand(-1, -1, -1, 4).flatten(-2)
        shaped = result.reshape(2, 3, 4, 4)
        guided = shaped + meta["loop_cd_omega"] * (shaped - first.numpy().reshape(shaped.shape))
        scale = np.sqrt((np.mean(shaped**2, axis=-1, keepdims=True) + 1e-6) /
                        (np.mean(guided**2, axis=-1, keepdims=True) + 1e-6))
        assert np.max(np.abs((guided * scale).reshape(2, 3, 16) - target.numpy())) < tolerance


def test_pi_only_cli_loads_canonical_split_and_unified_files(tmp_path, monkeypatch):
    shapes = expected_shapes()
    pi = {k: torch.full(shape, 0.125, dtype=torch.bfloat16) for k, shape in shapes.items() if k.startswith("pi.")}
    save_file(pi, tmp_path / "pi_adapter.safetensors", metadata={"schema_version": "qwen4_loop_pi_v1"})
    meta = dict(schema_version="qwen4_loop_pi_v1", num_passes=2, pi_enabled=True,
                adapter_sha256="a" * 64, pi_sha256=digest(tmp_path / "pi_adapter.safetensors"))
    profile = tmp_path / "profile.json"
    out = tmp_path / "out"
    profile.write_text(json.dumps(meta))
    export_cli(["--profile", str(profile), "--pi-only", "--out-dir", str(out),
                "--loop-cd-ref", "previous", "--no-loop-cd-rms-match"])
    sidecar = sidecar_metadata(out)
    assert sidecar["T"] == 1 and sidecar["mlx_lora_sha256"] == digest(out / "adapters.safetensors")
    assert sidecar["loop_cd_ref"] == "previous" and not sidecar["loop_cd_rms_match"]
    config = json.loads((out / "adapter_config.json").read_text())
    assert len(config["lora_parameters"]["keys"]) == 5 * 4
    lora = load_file(out / "adapters.safetensors")
    for path in config["lora_parameters"]["keys"]:
        _, _, layer, _, site = path.split(".")
        for field in ("A", "B"):
            assert torch.equal(lora[path + ".lora_" + field.lower()], pi[f"pi.lora.{layer}.{site}.{field}"].T)
    (tmp_path / "pi_adapter.safetensors").rename(tmp_path / "adapter.safetensors")
    meta["adapter_sha256"] = meta["pi_sha256"]
    profile.write_text(json.dumps(meta))
    export_cli(["--profile", str(profile), "--pi-only", "--out-dir", str(out)])
    assert sidecar_metadata(out)["source_sha256"]["adapter"] == meta["pi_sha256"]
    monkeypatch.delenv("QWEN4_LOOP_PROFILE", raising=False)
    export_cli(["--checkpoint", str(tmp_path / "adapter.safetensors"), "--pi-only", "--out-dir", str(out)])
    assert sidecar_metadata(out)["source_sha256"]["adapter"] == meta["pi_sha256"]
    meta["pi_sha256"] = meta["adapter_sha256"] = "0" * 64
    profile.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_cli(["--profile", str(profile), "--pi-only", "--out-dir", str(out)])
    outer = out / "loop_adapter_mlx.json"
    original = outer.read_text()
    outer.write_text(json.dumps({**json.loads(original), "T": 3}))
    with pytest.raises(ValueError, match="different policies"):
        sidecar_metadata(out)
    outer.write_text(original)
    with (out / "loop_adapter_mlx.safetensors").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sidecar_metadata(out)
    export_bundle({}, Policy(1, False), out, {})
    assert set(p.name for p in out.iterdir()) == {"loop_adapter_mlx.json", "loop_adapter_mlx.safetensors"}


@pytest.fixture(scope="module")
def tokenizer():
    hub = pytest.importorskip("huggingface_hub")
    path = hub.try_to_load_from_cache("Qwen/Qwen4-35B-A3B", "tiktoken.model", revision=TOKENIZER_REV)
    if not isinstance(path, str):
        pytest.skip("Cache the official Qwen4 tokenizer to exercise its native token-ID protocol")
    return NativeChat(Path(path).parent)


def http_server(service):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def request(url, body):
    with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(),
                                {"Content-Type": "application/json"}), timeout=10) as r:
        return r.read().decode()


def call_ids(t, path):
    return [t.call_open, *t.tokenize_segment(f"\n<function=read>\n<parameter=path>\n{path}\n</parameter>\n</function>\n"),
            t.call_close]


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
@pytest.mark.parametrize("stream", [False, True])
def test_qwen4_protocol_and_http(tokenizer, effort, stream):
    t = tokenizer
    def generate(prompt, limit, sampling):
        assert prompt[-1] == (t.think_end if effort == "off" else t.tokenize_segment("<think>", allow_special=True)[0])
        if effort != "off":
            yield from t.tokenize_segment("Consider 🧪 <tool_call>")
            yield t.think_end
        yield from t.tokenize_segment("Literal <tool_call>.")
        yield from call_ids(t, "75001")
        yield from call_ids(t, "α.py")
        yield next(iter(t.end))
    service = Service(t, generate, "test-model", 2048, 1024)
    server = http_server(service)
    address = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        with urllib.request.urlopen(address + "/models") as r:
            assert json.load(r)["data"][0]["id"] == "test-model"
        body = {"model": "test-model", "stream": stream, "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "Read both files"}], "reasoning_effort": effort,
                "tools": [{"type": "function", "function": {"name": "read", "parameters": {
                    "type": "object", "properties": {"path": {"type": "string"}}}}}]}
        result = request(address + "/chat/completions", body)
        if stream:
            records = [line[6:] for line in result.splitlines() if line.startswith("data: ")]
            assert records.pop() == "[DONE]"
            chunks = list(map(json.loads, records))
            assert chunks.pop()["usage"]["completion_tokens"] > 0
            choices = [c["choices"][0] for c in chunks]
            assert choices[-1]["finish_reason"] == "tool_calls" and choices[0]["delta"]["role"] == "assistant"
            deltas = [c["delta"] for c in choices]
            content = "".join(d.get("content", "") for d in deltas)
            reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
            calls = [c for d in deltas for c in d.get("tool_calls", [])]
            assert [c["index"] for c in calls] == [0, 1]
        else:
            choice = json.loads(result)["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            msg = choice["message"]
            content, reasoning, calls = msg["content"], msg.get("reasoning_content", ""), msg["tool_calls"]
        assert content == "Literal <tool_call>."
        assert reasoning == ("" if effort == "off" else "Consider 🧪 <tool_call>")
        assert [json.loads(c["function"]["arguments"]) for c in calls] == [{"path": "75001"}, {"path": "α.py"}]
        assert len({c["id"] for c in calls}) == 2
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("use_mlx_cache", [False, True])
def test_installed_pi_agent_completes_tool_round_trip(tmp_path, tokenizer, use_mlx_cache):
    binary = Path(__file__).resolve().parents[1] / ".tools/pi/node_modules/.bin/pi"
    if not binary.is_file():
        pytest.skip("Install Pi to exercise the coding agent's openai-completions provider")
    t, requests = tokenizer, []
    def reply():
        yield from t.tokenize_segment("Check.")
        yield t.think_end
        if len(requests) == 1:
            yield from call_ids(t, "sample.txt")
        else:
            yield from t.tokenize_segment("Finished the local read.")
        yield next(iter(t.end))
    cache_hits = []
    if use_mlx_cache:
        mx = pytest.importorskip("mlx.core")
        from mlx_lm.models.cache import ArraysCache
        from mlx_qwen4_loop.generation import MLXGenerator

        class ScriptedModel:
            def make_cache(self):
                return [ArraysCache(1)]

            def __call__(self, ids, cache):
                offset = (cache[0][0] or 0) + ids.shape[1]
                cache[0][0] = offset
                index = max(0, min(len(self.reply) - 1, offset - len(requests[-1])))
                logits = mx.full((1, 1, 248320), -1e5)
                logits[..., self.reply[index]] = 0
                return logits

        model = ScriptedModel()
        runner = MLXGenerator(model, t.end, 16384, 256)

    def generate(prompt, limit, settings):
        requests.append(prompt)
        if use_mlx_cache:
            model.reply = list(reply())
            try:
                yield from runner(prompt, limit, {**settings, "temperature": 0.0})
            finally:
                generate.last_metrics = runner.last_metrics
                cache_hits.append(runner.last_metrics["cached_tokens"])
        else:
            yield from reply()
    server = http_server(Service(t, generate, "test-model", 16384, 2048))
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "models.json").write_text(json.dumps(pi_config("127.0.0.1", server.server_port, "test-model", 16384, 2048)))
    (tmp_path / "sample.txt").write_text("exact-local-read-proof")
    try:
        result = subprocess.run([str(binary), "--offline", "--no-session", "--no-extensions", "--no-skills",
                                 "--no-context-files", "--no-prompt-templates", "--model", "qwen4-mlx/test-model",
                                 "--thinking", "xhigh", "--tools", "read", "-p", "Read sample.txt"],
                                cwd=tmp_path, env={**os.environ, "PI_CODING_AGENT_DIR": str(agent)}, text=True,
                                capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr + result.stdout
        assert "Finished the local read." in result.stdout
        assert len(requests) == 2 and "exact-local-read-proof" in t.decode(requests[1]) and "xhigh" in t.decode(requests[0])
        boundary = max(i + 1 for i, token in enumerate(requests[0][:-1]) if token in t.end)
        assert requests[1][:boundary] == requests[0][:boundary]
        if use_mlx_cache:
            assert cache_hits == [0, boundary]
            print(f"Installed Pi tool round trip reused {boundary}/{len(requests[1])} prompt tokens")
    finally:
        server.shutdown()
        server.server_close()


def tiny_text_config():
    return dict(hidden_size=4, num_hidden_layers=40, num_attention_heads=2, num_key_value_heads=1,
               head_dim=4, vocab_size=53, rms_norm_eps=1e-6,
               rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 1.0}, eos_token_id=1,
               num_experts=4, num_experts_per_tok=2, moe_intermediate_size=6, shared_expert_intermediate_size=6,
               linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
               linear_conv_kernel_dim=4, hc_count=4, hc_lowrank=4, indexer_n_heads=2, indexer_kv_heads=1,
               indexer_head_dim=4, indexer_budget=8, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=1,
               ngram_vocab_size_base=17, ple_embed_dim=4, ple_layer_ids=[2], output_gate_type="sigmoid")


def adapter_for_tiny_base(base, raw):
    weights = dict(raw)
    g = torch.Generator().manual_seed(74)
    hidden = base.args.text.hidden_size
    for key, tensor in raw.items():
        if not key.startswith(("loop.entry.", "loop.mixers.")):
            continue
        field = key.rsplit(".", 1)[-1]
        if field == "A":
            shape = (tensor.shape[0], hidden * (8 if key.startswith("loop.entry.") else 4))
        elif field == "B":
            shape = (4 * hidden, tensor.shape[1])
        elif field == "C":
            continue
        else:
            shape = (4, hidden)
        if tensor.shape != shape:
            weights[key] = torch.randn(shape, generator=g) * 0.1
    for i in range(12, 32):
        for site in sites(i):
            linear = base.layers[i]
            for part in site.split("."):
                linear = getattr(linear, part)
            rows, cols = linear.weight.shape
            if hasattr(linear, "bits"):
                cols = linear.scales.shape[1] * linear.group_size
            keys = [f"loop.{'core_lora' if i < 28 else 'coda_lora'}.{i}.{site}"]
            if i in PI_LAYERS and site.startswith("self_attn."):
                keys.append(f"pi.lora.{i}.{site.split('.')[-1]}")
            for key in keys:
                rank = weights[key + ".A"].shape[0]
                weights[key + ".A"] = torch.randn(rank, cols, generator=g) * 0.1
                weights[key + ".B"] = torch.randn(rows, rank, generator=g) * 0.1
    return weights


@pytest.fixture
def make_loop(raw, tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_qwen4_loop.looped_qwen4_mlx import LoopedQwen4MLX, Model, ModelArgs

    mx.random.seed(23)
    base = Model(ModelArgs("qwen4_moe", tiny_text_config()))
    base.eval()
    weights = adapter_for_tiny_base(base, raw)
    def build(T=3, fuse=False):
        profile = export_bundle(weights, Policy(T, True, 0.15), tmp_path, {})
        sidecar = mx.load(str(tmp_path / "loop_adapter_mlx.safetensors"))
        return LoopedQwen4MLX(base, profile, sidecar, fuse_projections=fuse)
    return build


def test_mlx_decoder_prefill_decode_and_cache_ownership(make_loop):
    import mlx.core as mx

    loop = make_loop()
    cache = loop.make_cache()
    assert len({id(c) for c in cache}) == 72
    for i in TAPS:
        assert len({id(cache[i + n][1]) for n in (0, 16, 32)}) == 3
        assert loop.layers[i].self_attn.q_proj.base is loop.layers[i + 16].self_attn.q_proj.base
    ids = mx.array([[2, 4, 6, 8, 10, 12]])
    all_logits = loop(ids, cache=loop.make_cache())
    prefill, decode = loop(ids[:, :-1], cache=cache), loop(ids[:, -1:], cache=cache)
    assert np.max(np.abs(np.array(all_logits) - np.array(mx.concatenate([prefill, decode], axis=1)))) < 1e-4
    for i in TAPS:
        assert all(cache[i + n][0].offset == cache[i + n][1].offset == 6 for n in (0, 16, 32))
    assert np.max(np.abs(np.array(all_logits) - np.array(loop.base(ids)))) > 1e-5
    fused = make_loop(fuse=True)
    fused_logits = fused(ids, cache=fused.make_cache())
    np.testing.assert_allclose(np.array(fused_logits), np.array(all_logits), rtol=2e-5, atol=1e-5)
    for i in TAPS:
        assert fused.layers[i].self_attn.groups[0].base is fused.layers[i + 16].self_attn.groups[0].base


@pytest.mark.parametrize("bits", [None, 4, 5, 6, 8])
def test_native_and_fused_adapted_projection_slices(bits, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx_qwen4_loop.projections import AdditiveLinear, fuse_inputs

    class Inputs(nn.Module):
        def __call__(self, x):
            return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    mx.random.seed(37)
    layer = nn.Module()
    native = layer.self_attn = Inputs()
    x = mx.random.normal((1, 5, 128)).astype(mx.bfloat16)
    sites, expected = [], []
    for name, width, rank in (("q_proj", 96, 7), ("k_proj", 32, 3), ("v_proj", 32, 5)):
        base = nn.Linear(128, width)
        base.set_dtype(mx.bfloat16)
        if bits is not None:
            base = base.to_quantized(group_size=32, bits=bits)
        a = (0.05 * mx.random.normal((rank, 128))).astype(mx.bfloat16)
        b = (0.05 * mx.random.normal((width, rank))).astype(mx.bfloat16)
        delta = (x.astype(mx.float32) @ a.astype(mx.float32).T) @ b.astype(mx.float32).T
        expected.append((base(x).astype(mx.float32) + delta).astype(mx.bfloat16))
        site = AdditiveLinear(base, a, b)
        native[name] = site
        sites.append(site)
    # All production paths must retain the packed base, including construction of the fused rows.
    monkeypatch.setattr(mx, "dequantize", lambda *a, **k: pytest.fail("unpacked a base projection"))
    fused = fuse_inputs(layer, {}).self_attn
    for target, plain, packed in zip(expected, native(x), fused(x), strict=True):
        assert mx.array_equal(target, plain).item()
        assert mx.array_equal(target, packed).item()
    if bits is not None:
        assert fused.groups[0].base.weight.dtype == mx.uint32
        assert fused.groups[0].base.bits == bits
        # A mixed-width group must dispatch its original native leaves.
        native.v_proj = AdditiveLinear(nn.Linear(128, 32).to_quantized(bits=8 if bits == 4 else 4),
                                       sites[-1].a, sites[-1].b)
        assert fuse_inputs(layer, {}) is layer


@pytest.mark.parametrize("T", [2, 3])
def test_exact_turn_reuse_matches_cold_logits_state_and_tokens(make_loop, monkeypatch, T):
    assert_exact_turn_reuse(make_loop(T, fuse=True), monkeypatch)


def assert_exact_turn_reuse(loop, monkeypatch):
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache
    from mlx_qwen4_loop.generation import MLXGenerator
    from mlx_qwen4_loop.serve_mlx import _sampling

    # Force expansion on a branch so some unused KV rows belong to an older generation.
    monkeypatch.setattr(KVCache, "step", 4)

    def array_bytes(x):
        return np.asarray(mx.contiguous(x).view(mx.uint8)).tobytes()

    class Trace:
        def __init__(self):
            self.single_logits = []

        make_cache = staticmethod(loop.make_cache)

        def __call__(self, ids, cache):
            y = loop(ids, cache=cache)
            if ids.shape[1] == 1:
                self.single_logits.append(array_bytes(y))
            return y

    def state_bytes(bank):
        result = []
        for visit in bank:
            if isinstance(visit, ArraysCache):
                result.append(tuple(array_bytes(a) for a in visit.cache))
            else:
                result.append(tuple((kv.offset, *(array_bytes(a) for a in kv.keys_and_values()))
                                    for kv in visit.caches))
        return result

    trace = Trace()
    runner = MLXGenerator(trace, {1}, 64, 4)
    settings = _sampling({"temperature": 0.0, "presence_penalty": 0.8, "frequency_penalty": 0.4}, "off")
    # For guarded models using (5, 9), the saved boundary is inside the span.
    # The suffix closes it before cancellation rolls the bank back.
    first = [2, 3, 5, 7, 8, 1, 4, 9]
    followup = first + [3, 1, 9, 10, 1, 4, 6]
    # Cancel during decode. Only the completed input boundary should become reusable.
    partial = runner(first, 9, settings)
    next(partial)
    partial.close()
    assert runner.cache.tokens == tuple(first[:6])
    if getattr(loop, "guarded", False):
        assert runner.cache.bank[0][-1].item() is False
    edited = [*first[:2], 8, *first[3:]]
    for prompt, hit in ((followup, 6), (followup, 13), (first, 0), (edited, 0)):
        trace.single_logits.clear()
        warm_tokens = list(runner(prompt, 3, settings))
        warm_logits = trace.single_logits[-4:]
        assert runner.last_metrics["cached_tokens"] == hit
        fresh_trace = Trace()
        fresh = MLXGenerator(fresh_trace, {1}, 64, 4)
        assert list(fresh(prompt, 3, settings)) == warm_tokens
        assert fresh_trace.single_logits[-4:] == warm_logits
        assert state_bytes(fresh.cache.bank) == state_bytes(runner.cache.bank)
        uncached = MLXGenerator(Trace(), {1}, 64, 4, prefix_cache=False)
        assert list(uncached(prompt, 3, settings)) == warm_tokens
        assert uncached.model.single_logits[-4:] == warm_logits
        assert uncached.last_metrics["cached_tokens"] == 0


def test_failed_forward_invalidates_turn_and_restores_full_penalty_history(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import ArraysCache
    from mlx_qwen4_loop import generation
    from mlx_qwen4_loop.serve_mlx import _sampling

    class Model:
        fail = False

        def make_cache(self):
            return [ArraysCache(1)]

        def __call__(self, ids, cache):
            cache[0][0] = ids
            if self.fail:
                raise RuntimeError("interrupted forward")
            return mx.zeros((*ids.shape, 53))

    histories = []
    def observe(tokens, logits):
        histories.append(tokens.tolist())
        return logits
    monkeypatch.setattr(generation, "make_logits_processors", lambda **kw: [observe])
    model = Model()
    runner = generation.MLXGenerator(model, {1}, 32, 3)
    settings = _sampling({"temperature": 0.0}, "low")
    first, second = [2, 9, 1, 5], [2, 9, 1, 5, 8, 1, 6]
    list(runner(first, 1, settings))
    histories.clear()
    list(runner(second, 2, settings))
    assert runner.last_metrics["cached_tokens"] == 3
    assert histories[:2] == [second, second + [0]]
    model.fail = True
    with pytest.raises(RuntimeError, match="interrupted forward"):
        list(runner(second, 2, settings))
    assert runner.cache.bank is None
    model.fail = False
    list(runner(second, 2, settings))
    assert runner.last_metrics["cached_tokens"] == 0


def test_benchmark_exercises_cold_warm_and_logit_parity(capsys):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import ArraysCache
    from mlx_qwen4_loop.generation import MLXGenerator
    from mlx_qwen4_loop.serve_mlx import benchmark

    class Model:
        def make_cache(self):
            return [ArraysCache(1)]

        def __call__(self, ids, cache):
            current = ids.sum() if cache[0][0] is None else cache[0][0] + ids.sum()
            cache[0][0] = current
            return (mx.arange(53, dtype=mx.float32) * current).reshape(1, 1, -1)

    class Tokenizer:
        def render(self, messages, *args):
            return [2, 9, 1, 2, 3, 1, 6] + ([7, 9, 1, 6] if len(messages) > 2 else [])

    benchmark(Tokenizer(), MLXGenerator(Model(), {1}, 32, 3), 3, 32)
    first, followup, cold, parity = map(json.loads, capsys.readouterr().out.splitlines())
    assert [r["cached_tokens"] for r in (first, followup, cold)] == [0, 6, 0]
    assert followup["prefix_cache_hit_rate"] == 0.5 and followup["decode_tok_s"] > 0
    assert parity == dict(trial="parity", first_logits_byte_equal=True, greedy_tokens_equal=True,
                          max_abs_first_logit_diff=0.0)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_mlx_bridge_operators_match_torch(raw, dtype, tol, tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_qwen4_loop.looped_qwen4_mlx import HCWorkspaceEntry, HCCrossPassMixer, loop_cd_hidden

    g = torch.Generator().manual_seed(9)
    x, m = (torch.randn(2, 3, 16, generator=g) * 0.35 for _ in range(2))
    for T in (2, 3):
        export_bundle(raw, Policy(T, True, 0.15), tmp_path, {}, dtype=dtype)
        stored = mx.load(str(tmp_path / "loop_adapter_mlx.safetensors"))
        for p in range(2, T + 1):
            for name in ("entry", *(f"mixers.{i}" for i in TAPS)):
                fields = {}
                for prefix in (name + ".", f"pass.{p}.{name}."):
                    fields.update({k[len(prefix):]: v for k, v in stored.items() if k.startswith(prefix)})
                module = (HCWorkspaceEntry if name == "entry" else HCCrossPassMixer)(fields)
                target = reference_bridge(raw, name, p, T, x, m).numpy()
                actual = module(mx.array(x.numpy()), mx.array(m.numpy()))
                assert np.max(np.abs(np.array(actual) - target)) < tol
    for omega in (0.0, 0.15):
        for match in (False, True):
            target = x + omega * (x - m)
            if match and omega:
                z, ref = target.unflatten(-1, (4, 4)), x.unflatten(-1, (4, 4))
                target = (z * rms(ref) / rms(z)).flatten(-2)
            actual = loop_cd_hidden(mx.array(x.numpy()), mx.array(m.numpy()), omega, match)
            assert np.max(np.abs(np.array(actual) - target.numpy())) < tol


def test_vllm_bridges_use_fp32_under_ambient_autocast(raw):
    from vllm_qwen4_loop.layers import HCWorkspaceEntry, HCCrossPassMixer, fold_bridge

    g = torch.Generator().manual_seed(74)
    x, previous = (torch.randn(3, 16, generator=g) for _ in range(2))
    for name in ("entry", "mixers.15"):
        cls = HCWorkspaceEntry if name == "entry" else HCCrossPassMixer
        bridge = cls(fold_bridge(raw, name, 2, 3))
        target = bridge(x, previous)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            assert torch.equal(target, bridge(x, previous))


@pytest.mark.parametrize("mode", ["mmap", "ram"])
def test_mlx_engram_reads_only_requested_shard_rows(tmp_path, mode):
    mx = pytest.importorskip("mlx.core")
    from mlx_qwen4_loop.looped_qwen4_mlx import HostHead, HostTable, _header, _DTYPES

    width = 128
    source = mx.arange(12 * width, dtype=mx.float32).reshape(12, width) / 400
    reference, shards, specs = [], [], []
    for i, block in enumerate((source[:5], source[5:])):
        q = dict(group_size=32, bits=(4, 8)[i])
        w, s, b = mx.quantize(block, **q)
        filename = tmp_path / f"model-{i}.safetensors"
        mx.save_safetensors(str(filename), dict(weight=w, scales=s, biases=b))
        start, hdr = _header(filename)
        parts = {}
        for k, info in hdr.items():
            mm = np.memmap(filename, mode="r", dtype=_DTYPES[info["dtype"]],
                           offset=start + info["data_offsets"][0], shape=tuple(info["shape"]))
            parts[k] = (mm.copy() if mode == "ram" else mm, info["dtype"])
        shards.append(parts)
        specs.append(q)
        reference.append(mx.dequantize(w, s, b, **q))
    table = HostTable(shards, specs, width)
    head = HostHead(table, 3)
    ids = mx.array([[4, 0, 7, 2, 4]])
    expected = mx.concatenate(reference)[ids + 3]
    assert np.array_equal(np.array(head(ids)), np.array(expected))


@pytest.mark.parametrize("layout,bits", [("per_head", 4), ("per_head", 6), ("equal_shards", 8), ("hf", None)])
def test_mlx_loads_checkpoint_through_serving_entry_point(tmp_path, monkeypatch, raw, layout, bits):
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen4_exp import checkpoint
    from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchLinear
    from mlx_qwen4_loop import looped_qwen4_mlx as runtime

    # Keep the actual 16 hash partitions and 128-wide quantized rows while reducing
    # decoder dimensions. Only the size of the model allocated by the loader is patched.
    cfg = {**tiny_text_config(), "hidden_size": 32, "moe_intermediate_size": 32,
           "heads_per_ngram": 8, "ple_embed_dim": 2048}
    args = runtime.ModelArgs("qwen4_moe", cfg)
    model_class = runtime.Model
    mx.random.seed(41)
    base = model_class(args)
    ple = base.layers[1].ple
    table = ple.ple_embedding
    table_quant = dict(bits=bits, group_size=32)
    projection_quant = dict(bits=8, group_size=32)
    quant_sites = ("model.layers.0.mlp.switch_mlp.gate_proj", "model.layers.12.linear_attn.in_proj_qkv",
                   "model.layers.12.linear_attn.in_proj_z", "model.layers.12.linear_attn.in_proj_b",
                   "model.layers.12.linear_attn.in_proj_a", "model.layers.15.self_attn.q_proj",
                   "model.layers.15.self_attn.k_proj", "model.layers.15.self_attn.v_proj")
    if bits:
        import mlx.nn as nn
        table.ngram_embedding = [emb.to_quantized(**table_quant) for emb in table.ngram_embedding]
        ple.key_proj = ple.key_proj.to_quantized(**projection_quant)
        nn.quantize(base, class_predicate=lambda path, _: table_quant if path in quant_sites else False)
    else:
        base.set_dtype(mx.bfloat16)
    def cpu_expert_dtype(model, dtype):
        # MLX 0.32.5 CPU GatherMM accepts FP32. Keep BF16 on disk and verify
        # its loaded dtype before making this tiny CPU-only oracle executable.
        if bits is None and mx.default_device() == mx.Device(mx.cpu):
            for block in model.layers:
                block.mlp.switch_mlp.set_dtype(dtype)

    base.eval()
    ids = mx.array([[2, 4, 1, 6, 8, 1, 10, 12]])
    cpu_expert_dtype(base, mx.float32)
    expected = np.array(base(ids).astype(mx.float32))
    cpu_expert_dtype(base, mx.bfloat16)
    qcfg = dict(bits=bits, group_size=64)
    prefix = "language_model." if layout == "equal_shards" else ""
    path = prefix + "model.layers.1.ple.ple_embedding.ngram_embedding."
    if layout == "hf":
        path = path.replace("model.", "model.language_model.", 1)
    weight_map = {}
    regular, eng = {}, {}
    for key, value in tree_flatten(base.parameters()):
        if ".ngram_embedding." in key:
            continue
        if key == "model.layers.1.ple.key_proj.weight":
            qcfg[prefix + key.removesuffix(".weight")] = projection_quant
        if key.endswith(".weight") and key.removesuffix(".weight") in quant_sites:
            qcfg[prefix + key.removesuffix(".weight")] = {"group_size": table_quant["group_size"]}
        if layout != "per_head":
            if key.endswith(checkpoint._FOLD_ONE):
                value = value - 1
            if layout == "hf" and key.startswith("model."):
                key = key.replace("model.", "model.language_model.", 1)
            if layout == "hf" and "switch_mlp." in key:
                root, projection = key.split("switch_mlp.")
                if projection == "gate_proj.weight":
                    layer = int(root.split(".layers.")[1].split(".")[0])
                    regular[root + "experts.gate_up_proj"] = mx.concatenate(
                        [value, base.layers[layer].mlp.switch_mlp.up_proj.weight], axis=-2)
                elif projection == "down_proj.weight":
                    regular[root + "experts.down_proj"] = value
                continue
            if layout == "hf" and key.endswith("conv1d.weight"):
                value = value.transpose(0, 2, 1)
            if key.endswith("hyper_connection.input_mix_weight_down.weight"):
                regular[prefix + key.replace("input_mix_weight_down", "block_inject_weight")] = value[cfg["hc_lowrank"]:]
                value = value[:cfg["hc_lowrank"]]
        regular[prefix + key] = value
    if layout != "per_head":
        for key, value in (("layer_multipliers", table._mults), ("ngram_heads_offsets", table._offsets),
                           ("ngram_heads_vocab_sizes", table._sizes)):
            regular[path.removesuffix("ngram_embedding.") + key] = value
        if layout == "equal_shards":
            regular[path + "weight_scale"] = mx.array([1.0], mx.bfloat16)
    regular["model.vision_tower.unused"] = mx.array([1])
    regular["mtp.unused"] = mx.array([2])
    for part in (("weight", "scales", "biases") if bits else ("weight",)):
        arrays = [getattr(emb, part) for emb in table.ngram_embedding]
        if layout != "per_head":
            combined = mx.concatenate(arrays)
            padded = mx.pad(combined, [(0, -combined.shape[0] % 128), (0, 0)])
            arrays = mx.split(padded, 128)
        for i, block in enumerate(arrays):
            stem = path + {"per_head": "", "equal_shards": "shards.", "hf": "shard_"}[layout] + str(i)
            eng[stem + "." + part] = block
            qcfg[stem] = {"group_size": table_quant["group_size"]}
    for name, tensors in (("model-00001-of-00002.safetensors", regular), ("model-00002-of-00002.safetensors", eng)):
        mx.save_safetensors(str(tmp_path / name), tensors)
        weight_map.update(dict.fromkeys(tensors, name))
    disk_cfg = dict(model_type="qwen4_moe", text_config={**cfg, "num_hidden_layers": 40, "hidden_size": 2048})
    if bits:
        disk_cfg["quantization"] = qcfg
    (tmp_path / "config.json").write_text(json.dumps(disk_cfg))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    monkeypatch.setattr(runtime, "Model", lambda full_args: model_class(args))
    sidecar = tmp_path / "stock"
    export_bundle({}, Policy(1, False), sidecar, {})
    stock = runtime.load_model(tmp_path, sidecar, engram="mmap" if layout == "per_head" else "ram")
    assert type(stock) is model_class
    if bits is None:
        assert stock.layers[0].mlp.switch_mlp.gate_proj.weight.dtype == mx.bfloat16
        assert stock.layers[1].ple.ple_embedding.table.parts[0]["weight"][1] == "BF16"
    cpu_expert_dtype(stock, mx.float32)
    actual = np.array(stock(ids).astype(mx.float32))
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)
    from mlx_lm.generate import generate_step
    decoded = list(generate_step(ids[0], stock, max_tokens=2, prefill_step_size=3))
    assert len(decoded) == 2 and int(decoded[0][0]) == expected[0, -1].argmax()
    loaded_ple = stock.layers[1].ple
    if bits:
        assert (loaded_ple.key_proj.bits, loaded_ple.key_proj.group_size) == (8, 32)
        assert isinstance(stock.layers[0].mlp.switch_mlp.gate_proj, QuantizedSwitchLinear)
        assert stock.layers[0].mlp.switch_mlp.gate_proj.bits == bits
    else:
        assert isinstance(stock.layers[0].mlp.switch_mlp.gate_proj, SwitchLinear)
    parts = loaded_ple.ple_embedding.table.parts
    assert len(parts) == (16 if layout == "per_head" else 128)
    if bits:
        adapted = tmp_path / "adapted"
        export_bundle(adapter_for_tiny_base(stock, raw), Policy(3 if bits == 6 else 2, True, 0.15), adapted, {})
        fused = runtime.load_model(tmp_path, adapted)
        separate = runtime.load_model(tmp_path, adapted, fuse_projections=False)
        for i, member in ((12, "linear_attn"), (15, "self_attn")):
            assert all(group.base.bits == bits for group in fused.layers[i + 16][member].groups)
        fused_y = fused(ids, cache=fused.make_cache())
        separate_y = separate(ids, cache=separate.make_cache())
        np.testing.assert_allclose(np.array(fused_y), np.array(separate_y), rtol=2e-5, atol=1e-5)
        assert not np.allclose(np.array(fused_y), actual)


@pytest.fixture(scope="module")
def unsloth_checkpoint(tmp_path_factory, raw):
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.layers.moe import SwitchLinear
    from mlx_lm.models.qwen4_exp import Model, ModelArgs

    root = tmp_path_factory.mktemp("unsloth")
    cfg = {**tiny_text_config(), "hidden_size": 64, "head_dim": 32, "indexer_head_dim": 16,
           "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
           "linear_value_head_dim": 32,
           "hc_lowrank": 64, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
           "heads_per_ngram": 8, "ple_embed_dim": 2048}
    mx.random.seed(410)
    source = Model(ModelArgs("qwen4_moe", cfg))
    source.set_dtype(mx.bfloat16)
    default = {"bits": 4, "group_size": 64, "mode": "affine"}
    overrides = {}

    def recipe(path, module):
        if path.endswith("mlp.gate") or not isinstance(module, (nn.Embedding, nn.Linear, SwitchLinear)):
            return False
        if path.endswith("switch_mlp.down_proj"):
            bits = 5
        elif isinstance(module, SwitchLinear) or ".ngram_embedding." in path:
            bits = 4
        else:
            bits = 8
        overrides[path] = {**default, "bits": bits}
        return overrides[path]

    nn.quantize(source, class_predicate=recipe)
    source.eval()
    assert Counter(spec["bits"] for spec in overrides.values()) == {4: 96, 5: 40, 8: 526}
    tensors = dict(tree_flatten(source.parameters()))
    shard = "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(root / shard), tensors)
    index = dict.fromkeys(tensors, shard)
    # A vision-only shard appears in the Hub index and is never needed for text.
    index["vision_tower.blocks.0.attn.proj.weight"] = "model-vision.safetensors"
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    # Keep the loader's release-width check. The test allocates only 64 hidden features.
    config = {"model_type": "qwen4_moe", "text_config": {**cfg, "hidden_size": 2048},
              "quantization": {**default, **overrides}}
    (root / "config.json").write_text(json.dumps(config))
    return root, source, adapter_for_tiny_base(source, raw)


@pytest.mark.parametrize("T", [2, 3])
def test_unsloth_dynamic_loop_pi_and_exact_turn_cache(unsloth_checkpoint, tmp_path, monkeypatch, T):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.layers.moe import QuantizedSwitchLinear
    from mlx_qwen4_loop import BASES, MAC_PRESETS, looped_qwen4_mlx as runtime

    root, source, raw = unsloth_checkpoint
    requested = []

    def snapshot(repo_id, *, revision, allow_patterns):
        assert repo_id == "unsloth/Qwen4-35B-A3B-MLX-4bit"
        assert revision == BASES[repo_id]
        requested.append(set(allow_patterns))
        return str(root)

    def reduced_model(args):
        args.text.hidden_size = source.args.text.hidden_size
        return type(source)(args)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr(runtime, "Model", reduced_model)
    meta = export_bundle(raw, Policy(T, True, 0.15), tmp_path, {})
    loop = runtime.load_model(MAC_PRESETS["unsloth-dynamic"], tmp_path)
    manifests = {"config.json", "model.safetensors.index.json"}
    assert requested == [manifests, manifests | {"model-00001-of-00001.safetensors"}]
    assert loop.base.model.embed_tokens.bits == loop.base.lm_head.bits == 8
    mlp = loop.base.layers[0].mlp
    assert type(mlp.gate) is nn.Linear and mlp.gate.weight.dtype == mx.bfloat16
    assert mlp.shared_expert.down_proj.bits == 8
    for name, bits in (("gate_proj", 4), ("up_proj", 4), ("down_proj", 5)):
        expert = mlp.switch_mlp[name]
        assert isinstance(expert, QuantizedSwitchLinear)
        assert (expert.bits, expert.group_size, expert.weight.dtype) == (bits, 64, mx.uint32)

    down = mlp.switch_mlp.down_proj
    experts = mx.array([2, 0])
    inputs = mx.linspace(-0.75, 0.75, 128).reshape(2, 1, 64)
    dense = mx.dequantize(down.weight[experts], down.scales[experts].astype(mx.float32),
                          down.biases[experts].astype(mx.float32), group_size=64, bits=5)
    np.testing.assert_allclose(np.asarray(down(inputs, experts)),
                               np.asarray(inputs @ dense.swapaxes(-1, -2)), rtol=1e-5, atol=1e-6)

    ple = loop.base.layers[1].ple
    parts = ple.ple_embedding.table.parts
    assert len(parts) == 16 and all(isinstance(part["weight"][0], np.memmap) for part in parts)
    ids = mx.array([[0, 2, 4, 1, 6, 8]])
    hidden = mx.tile(source.model.embed_tokens(ids), (1, 1, 4))
    assert mx.array_equal(ple(hidden, ids, mask=ids != 0),
                          source.layers[1].ple(hidden, ids, mask=ids != 0)).item()

    # Compare the serving forward with the original packed model, native Engram
    # lookups and separate per-visit LoRA projections.
    weights = mx.load(str(tmp_path / "loop_adapter_mlx.safetensors"))
    reference = runtime.LoopedQwen4MLX(source, meta, weights)
    actual = loop(ids, cache=loop.make_cache())
    assert mx.all(mx.isfinite(actual)).item()
    assert mx.array_equal(actual, reference(ids, cache=reference.make_cache())).item()

    # On a repeated QSA layer both Pi and the pass-specific loop change Q.
    # Compare the folded BF16 path with the two original FP32 deltas.
    x = torch.linspace(-0.75, 0.75, 64).to(torch.bfloat16).float().reshape(1, 1, -1)
    mx_x = mx.array(x.numpy()).astype(mx.bfloat16)
    base_q = np.asarray(source.layers[15].self_attn.q_proj(mx_x).astype(mx.float32))
    for p in range(2, T + 1):
        group = loop.layers[15 + (p - 1) * 16].self_attn.groups[0]
        assert isinstance(group.base, nn.QuantizedLinear) and group.base.bits == 8
        expected = base_q + reference_site(raw, 15, p, T, True, "self_attn.q_proj", x).numpy()
        np.testing.assert_allclose(np.asarray(group(mx_x)[0].astype(mx.float32)), expected, rtol=1e-2, atol=5e-3)

    assert_exact_turn_reuse(loop, monkeypatch)


@pytest.mark.parametrize("s_hat", ["rms_match", "mul_ref_rms"])
@pytest.mark.parametrize("matched", [False, True])
def test_native_v2_fp32_export_matches_unfolded_torch(tmp_path, monkeypatch, s_hat, matched):
    mx = pytest.importorskip("mlx.core")
    from dataclasses import replace
    from mlx_qwen4_loop.looped_qwen4_mlx import TitusEntry, TitusMixer
    from test_vllm_plugin_logic import dense_titus, tiny_v2

    policy, raw = tiny_v2(monkeypatch, pi=False, s_hat_mode=s_hat, delta_rms_match=matched)
    x = torch.linspace(-1.3, .97, 64).reshape(4, 16) * torch.tensor([.1, 1., 3., 7.]).repeat_interleave(4)
    previous = x.flip((0,1)) + .77
    x[0, :4] *= 1e-7
    maximum = 0.0
    for T in (2, 3):
        fixed = replace(policy, num_passes=T)
        export_bundle(raw, fixed, tmp_path, {}, dtype=torch.float32, strip_zero_loras=True)
        meta = sidecar_metadata(tmp_path)
        assert meta["format"] == "qwen4_loop_pi_mlx_v2" and meta["present_sites"] == []
        stored = mx.load(str(tmp_path / "loop_adapter_mlx.safetensors"))
        for p in range(2, T + 1):
            for name in ("entry", *(f"mixers.{i}" for i in TAPS)):
                fields = {k[len(prefix):]: tensor for prefix in (name + ".", f"pass.{p}.{name}.")
                          for k, tensor in stored.items() if k.startswith(prefix)}
                module = (TitusEntry if name == "entry" else TitusMixer)(fields, meta)
                actual = np.asarray(module(mx.array(x.numpy()), mx.array(previous.numpy())))
                expected = dense_titus(raw, name, x, previous, fixed, p).numpy()
                maximum = max(maximum, float(np.abs(actual - expected).max()))
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)
    print(f"MLX bridge max_abs={maximum:.9g}")


@pytest.mark.parametrize("mode", ["per_stream", "global"])
@pytest.mark.parametrize("matched,threshold", [(True, 8.), (True, 0.), (False, 8.), (False, 0.)])
def test_v2_cd_axes_outliers_and_tool_scope(mode, matched, threshold):
    mx = pytest.importorskip("mlx.core")
    from mlx_qwen4_loop.looped_qwen4_mlx import loop_cd_hidden as mlx_cd
    from vllm_qwen4_loop.layers import loop_cd_hidden as torch_cd
    from test_vllm_plugin_logic import NoHostScalars
    rng = torch.Generator().manual_seed(4103)
    x = torch.randn(4, 4, 128, generator=rng) * torch.tensor([.125, 1., 4., 8.])[None, :, None]
    x[:, 0, 0] = 900
    ref = x.flip([1]) * .72
    mask = torch.tensor([True, False, False, True])
    flat, other = x.flatten(-2), ref.flatten(-2)
    axes = (-1,) if mode == "per_stream" else (-2, -1)
    sigma = (x.square().mean(dim=axes, keepdim=True) + 1e-6).sqrt()
    clean = x.abs() <= threshold * sigma if threshold else torch.ones_like(x, dtype=torch.bool)
    z = x + .2 * (x - ref)
    if matched:
        count = clean.sum(dim=axes, keepdim=True).clamp_min(1)
        def ref_rms(v):
            return ((v * clean).square().sum(dim=axes, keepdim=True) / count + 1e-6).sqrt()
        z = z * (ref_rms(x) / ref_rms(z))
    expected = torch.where(clean & mask[:, None, None], z, x).flatten(-2)
    with NoHostScalars():
        actual = torch_cd(flat, other, torch.tensor(.2), matched, rms_mode=mode, outlier_thresh=threshold,
                          token_mask=mask)
    np_mx = np.asarray(mlx_cd(mx.array(flat.numpy()), mx.array(other.numpy()), .2, matched, mode,
                              threshold, mx.array(mask.numpy())))
    torch.testing.assert_close(actual, expected)
    np.testing.assert_allclose(np_mx, expected.numpy(), rtol=2e-5, atol=1e-5)
    assert np.array_equal(np_mx[1:3], flat.numpy()[1:3])
    print(f"{mode=} {matched=} {threshold=} MLX CD max_abs={np.abs(np_mx - expected.numpy()).max():.9g}")


def test_v2_tool_span_mask_matches_vllm_across_prefill_and_decode():
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import ArraysCache
    from mlx_qwen4_loop.looped_qwen4_mlx import tool_span_mask
    from vllm_qwen4_loop.worker_ext import TOOL_CLOSE, TOOL_OPEN, packed_tool_mask

    rows = torch.tensor([[2, TOOL_OPEN, 3, 4, TOOL_CLOSE, TOOL_OPEN, TOOL_CLOSE, 5],
                         [TOOL_CLOSE, 2, TOOL_OPEN, TOOL_OPEN, 3, 4, 5, TOOL_CLOSE]])
    batch, length = rows.shape
    expected = packed_tool_mask(rows.flatten(), torch.arange(batch + 1) * length, rows,
                                torch.arange(batch), torch.zeros(batch, dtype=torch.long)).reshape_as(rows)
    ids = mx.array(rows.numpy())
    delimiters = (TOOL_OPEN, TOOL_CLOSE)
    np.testing.assert_array_equal(tool_span_mask(ids, None, delimiters), expected.numpy())
    cache = ArraysCache(1)
    for start, stop in ((0, 3), (3, 4), (4, 5), (5, 7), (7, 8)):
        mask = tool_span_mask(ids[:, start:stop], cache, delimiters)
        np.testing.assert_array_equal(mask, expected[:, start:stop].numpy())
        np.testing.assert_array_equal(cache[-1], expected[:, stop - 1:stop].numpy())


def test_compact_v2_prunes_constituents_after_cast_and_authenticates_coverage(tmp_path, monkeypatch):
    from test_vllm_plugin_logic import tiny_v2
    from mlx_qwen4_loop import FORMAT_V2, POLICY_FIELDS_V2
    policy, raw = tiny_v2(monkeypatch, loop_lora_rank=2, coda_lora_layers=4, coda_lora_rank=2)
    for k in raw:
        if k.endswith((".lora_b", ".B")):
            raw[k].zero_()
    # This loop half vanishes in float16, its Pi half and the Coda update survive.
    raw["loop.layers.15.self_attn.q_proj.lora_b"].fill_(1e-11)
    raw["pi.lora.15.q_proj.B"].fill_(.03125)
    raw["pi.lora.31.v_proj.B"].fill_(.125)
    export_bundle(raw, policy, tmp_path, {}, dtype=torch.float16, strip_zero_loras=True)
    meta = sidecar_metadata(tmp_path)
    assert meta["present_sites"] == [dict(visit=47, site="self_attn.q_proj", ranks={"pi": 2}),
                                     dict(visit=63, site="self_attn.v_proj", ranks={"pi": 2})]
    path = tmp_path / "loop_adapter_mlx.safetensors"
    w = load_file(path)
    assert w["pass.3.entry.g_state"].dtype == w["entry.norm_s"].dtype == torch.float32
    assert w["entry.A"].dtype == w["visits.47.self_attn.q_proj.B"].dtype == torch.float16
    assert torch.equal(w["visits.47.self_attn.q_proj.B"], (raw["pi.lora.15.q_proj.B"] * 2).half())
    (tmp_path / "loop_adapter_mlx.json").write_text(json.dumps({**meta, "pi_pass_mode": "all_passes"}))
    with pytest.raises(ValueError, match="different policies"):
        sidecar_metadata(tmp_path)
    def write(meta, w):
        header = json.dumps({k: meta[k] for k in POLICY_FIELDS_V2})
        save_file(w, path, metadata={"format": FORMAT_V2, "policy": header})
        (tmp_path / "loop_adapter_mlx.json").write_text(json.dumps(meta | {"sha256": digest(path)}))
    write(meta | {"strip_zero_loras": False}, w)
    with pytest.raises(ValueError, match="coverage"):
        sidecar_metadata(tmp_path)
    write(meta | {"present_sites": meta["present_sites"] * 2}, w)
    with pytest.raises(ValueError, match="coverage"):
        sidecar_metadata(tmp_path)
    del w["visits.47.self_attn.q_proj.A"]
    write(meta, w)
    with pytest.raises(ValueError, match="visits.47"):
        sidecar_metadata(tmp_path)


def test_v2_rejects_missized_pi_projection_before_loading_backbone(tmp_path):
    from mlx_qwen4_loop import FORMAT_V2, POLICY_FIELDS_V2
    from vllm_qwen4_loop import SCHEMA_V2
    p = Policy(1, True, schema_version=SCHEMA_V2, pi_lora_rank=2, pi_qsa_layers=(31,))
    raw = {k: torch.ones(shape) for k, shape in expected_shapes(p).items() if k.startswith("pi.")}
    meta = export_bundle(raw, p, tmp_path, {})
    assert sidecar_metadata(tmp_path)["T"] == 1
    path = tmp_path / "loop_adapter_mlx.safetensors"
    w = load_file(path)
    key = "visits.31.self_attn.k_proj.B"
    w[key] = w[key][:-1].contiguous()
    header = json.dumps({k: meta[k] for k in POLICY_FIELDS_V2})
    save_file(w, path, metadata={"format": FORMAT_V2, "policy": header})
    (tmp_path / "loop_adapter_mlx.json").write_text(json.dumps(meta | {"sha256": digest(path)}))
    with pytest.raises(ValueError, match=key):
        sidecar_metadata(tmp_path)


def test_published_step40_fp32_native_bridges(tmp_path):
    root = os.environ.get("QWEN4_TITUS_REFERENCE")
    if not root:
        pytest.skip("Set QWEN4_TITUS_REFERENCE to the pinned step-40 checkpoint")
    mx = pytest.importorskip("mlx.core")
    from dataclasses import replace
    from mlx_qwen4_loop import looped_qwen4_mlx as runtime
    from test_vllm_plugin_logic import NoHostScalars, dense_titus
    from vllm_qwen4_loop import SCHEMA_V2, layers as plugin
    path = Path(root) / "ckpt_best.safetensors"
    assert digest(path) == "ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f"
    raw = {"loop." + k: v for k, v in load_file(path).items()}
    policy = Policy(3, False, schema_version=SCHEMA_V2, max_extra_passes=7, s_hat_mode="rms_match",
                    loop_lora_rank=16, gate_lora_rank=16, coda_lora_layers=8, coda_lora_rank=16)
    rng = torch.Generator().manual_seed(4103)
    x = torch.randn(4, 8192, generator=rng)
    m = torch.randn(4, 8192, generator=rng)
    maximum_torch, maximum_mlx = 0., 0.
    for T in (2, 3):
        fixed = replace(policy, num_passes=T)
        meta = export_bundle(raw, fixed, tmp_path, {}, dtype=torch.float32, strip_zero_loras=True)
        assert meta["present_sites"] == []
        stored = mx.load(str(tmp_path / "loop_adapter_mlx.safetensors"))
        for p in range(2, T + 1):
            for name in ("entry", *(f"mixers.{i}" for i in TAPS)):
                reference = dense_titus(raw, name, x, m, fixed, p).numpy()
                weights = plugin.fold_bridge(raw, name, p, T, fixed)
                bridge = (plugin.TitusEntry if name == "entry" else plugin.TitusMixer)(weights, fixed)
                with NoHostScalars():
                    native = bridge(x, m)
                fields = {k[len(prefix):]: tensor for prefix in (name + ".", f"pass.{p}.{name}.")
                          for k, tensor in stored.items() if k.startswith(prefix)}
                mlx_bridge = (runtime.TitusEntry if name == "entry" else runtime.TitusMixer)(fields, meta)
                apple = np.asarray(mlx_bridge(mx.array(x.numpy()), mx.array(m.numpy())))
                maximum_torch = max(maximum_torch, float(np.abs(native.numpy() - reference).max()))
                maximum_mlx = max(maximum_mlx, float(np.abs(apple - reference).max()))
    print(f"Published 4x2048 FP32 bridge max_abs: vLLM={maximum_torch:.9g}, MLX={maximum_mlx:.9g}")
    assert maximum_torch < 2e-6 and maximum_mlx < 2e-6


@pytest.fixture
def load_v2_unsloth(unsloth_checkpoint, tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from mlx_qwen4_loop import MAC_PRESETS, looped_qwen4_mlx as runtime
    from vllm_qwen4_loop import SCHEMA_V2, layers as l
    root, source, legacy = unsloth_checkpoint
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(root))
    hidden = source.args.text.hidden_size
    def reduced(args):
        args.text.hidden_size = hidden
        return type(source)(args)
    monkeypatch.setattr(runtime, "Model", reduced)
    monkeypatch.setitem(l.GEOMETRY, "hidden_size", hidden)
    # Derive the fixture's logical widths before running the production sidecar validators.
    for site in l.QSA:
        key = f"pi.lora.15.{site}"
        monkeypatch.setitem(l.QSA, site, (legacy[key + ".B"].shape[0], legacy[key + ".A"].shape[1]))
    for site in l.GDN:
        key = f"loop.core_lora.12.linear_attn.{site}"
        monkeypatch.setitem(l.GDN, site, (legacy[key + ".B"].shape[0], legacy[key + ".A"].shape[1]))
    for site in l.SHARED:
        key = f"loop.core_lora.12.{site}"
        monkeypatch.setitem(l.SHARED, site, (legacy[key + ".B"].shape[0], legacy[key + ".A"].shape[1]))

    def load(T, control=False, ref="first"):
        policy = Policy(T, not control, .15, schema_version=SCHEMA_V2, control_t1=control,
                        gate_lora_rank=1, coda_gate_lora_rank=1, coda_lora_layers=4,
                        entry_rank=4, mixer_rank=4, pi_lora_rank=3, pi_lora_alpha=6.,
                        loop_cd_ref=ref, loop_cd_guard_tool_calls=True, loop_lora_alpha=1., loop_cd_outlier_thresh=8.)
        gen = torch.Generator().manual_seed(222)
        raw = {k: torch.randn(shape, generator=gen) * .03 for k, shape in l.expected_shapes(policy).items()}
        meta = export_bundle(raw, policy, tmp_path, {}, strip_zero_loras=True)
        model = runtime.load_model(MAC_PRESETS["unsloth-dynamic"], tmp_path, tool_delimiters=(5, 9))
        return model, source, meta, mx.load(str(tmp_path / "loop_adapter_mlx.safetensors"))

    return load


@pytest.mark.parametrize("T,control", [(1, False), (1, True), (2, False), (3, False)])
def test_v2_unsloth_normal_load_and_exact_turn_reuse(load_v2_unsloth, monkeypatch, T, control):
    import mlx.core as mx
    from mlx_qwen4_loop import looped_qwen4_mlx as runtime

    model, source, meta, weights = load_v2_unsloth(T, control)
    assert isinstance(model, runtime.LoopedQwen4MLX) and len(model.make_cache()) == 40 + (T-1)*16
    assert model.base.lm_head.bits == 8
    pi = {r["visit"] for r in meta["present_sites"] if "pi" in r["ranks"]}
    assert pi == (set() if control else {i+(T-1)*16 for i in PI_LAYERS})
    plain = runtime.LoopedQwen4MLX(source, meta, weights, tool_delimiters=(5, 9))
    ids = mx.array([[2, 5, 4, 9, 3]])
    assert mx.array_equal(model(ids, cache=model.make_cache()), plain(ids, cache=plain.make_cache())).item()
    assert_exact_turn_reuse(model, monkeypatch)


@pytest.mark.parametrize("T,ref", [(2, "first"), (3, "previous")])
def test_v2_generated_tool_calls_match_fixed_omega_logits(load_v2_unsloth, monkeypatch, T, ref):
    import mlx.core as mx
    from mlx_qwen4_loop import generation, looped_qwen4_mlx as runtime
    from mlx_qwen4_loop.serve_mlx import _sampling

    model, _, meta, weights = load_v2_unsloth(T, ref=ref)
    opening, closing = model.tool_delimiters
    # Each flag describes the prediction following that sampled token.
    scripted = [(4, True), (opening, False), (6, False), (closing, True),
                (opening, False), (closing, True), (7, True)]
    reply = [token for token, _ in scripted]
    samples = iter(reply)
    monkeypatch.setattr(generation, "make_sampler", lambda **_: lambda _: mx.array([next(samples, 1)]))
    logits = []

    class Trace:
        make_cache = staticmethod(model.make_cache)

        def __call__(self, ids, cache):
            output = model(ids, cache=cache)
            logits.append(output.view(mx.uint8))
            return output

    runner = generation.MLXGenerator(Trace(), {1}, 64, 4)
    assert list(runner([2, 1, 3], len(reply), _sampling({"temperature": 0.0}, "off"))) == reply

    # Replay identical forwards, choosing the fixed policy by hand for every sampled token.
    guided = runtime.LoopedQwen4MLX(model.base, meta | {"loop_cd_guard_tool_calls": False}, weights,
                                    fuse_projections=True)
    unguided = runtime.LoopedQwen4MLX(model.base, meta | {"loop_cd_omega": 0.0}, weights, fuse_projections=True)
    bank = guided.make_cache()
    normal_slots = len(model.base.make_cache()[0].cache)
    assert len(bank[0].cache) == len(unguided.make_cache()[0].cache) == normal_slots
    assert len(runner.cache.bank[0].cache) == normal_slots + 1
    monkeypatch.setattr(runtime, "tool_span_mask", lambda *_: pytest.fail("Inactive guard scanned tokens"))
    apply_cd = runtime.loop_cd_hidden
    cd_calls = []

    def checked_cd(final, reference, omega, *args):
        cd_calls.append(omega)
        return apply_cd(final, reference, omega, *args)

    monkeypatch.setattr(runtime, "loop_cd_hidden", checked_cd)
    steps = [([2, 1], True), ([3], True), *[([token], active) for token, active in scripted]]
    for (ids, active), actual in zip(steps, logits, strict=True):
        policy = guided if active else unguided
        expected = policy(mx.array([ids]), cache=bank)
        assert mx.array_equal(actual, expected.view(mx.uint8)).item(), ids
    assert cd_calls == [meta["loop_cd_omega"] for _, active in steps if active]
