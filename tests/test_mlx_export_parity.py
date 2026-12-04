import json
import os
import subprocess
import threading
import urllib.request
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
    y = torch.zeros(*x.shape[:-1], 5)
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


def test_pi_only_cli_loads_canonical_split_and_unified_files(tmp_path):
    shapes = expected_shapes()
    pi = {k: torch.full(shape, 0.125, dtype=torch.bfloat16) for k, shape in shapes.items() if k.startswith("pi.")}
    save_file(pi, tmp_path / "pi_adapter.safetensors")
    meta = dict(schema_version="qwen4_loop_pi_v1", num_passes=2, pi_enabled=True,
                adapter_sha256="a" * 64, pi_sha256=digest(tmp_path / "pi_adapter.safetensors"))
    profile = tmp_path / "profile.json"
    out = tmp_path / "out"
    profile.write_text(json.dumps(meta))
    export_cli(["--profile", str(profile), "--pi-only", "--out-dir", str(out)])
    sidecar = sidecar_metadata(out)
    assert sidecar["T"] == 1 and sidecar["mlx_lora_sha256"] == digest(out / "adapters.safetensors")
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


def test_installed_pi_agent_completes_tool_round_trip(tmp_path, tokenizer):
    binary = Path(__file__).resolve().parents[1] / ".tools/pi/node_modules/.bin/pi"
    if not binary.is_file():
        pytest.skip("Install Pi to exercise the coding agent's openai-completions provider")
    t, requests = tokenizer, []
    def generate(prompt, limit, settings):
        requests.append(t.decode(prompt))
        yield from t.tokenize_segment("Check.")
        yield t.think_end
        if len(requests) == 1:
            yield from call_ids(t, "sample.txt")
        else:
            yield from t.tokenize_segment("Finished the local read.")
        yield next(iter(t.end))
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
        assert len(requests) == 2 and "exact-local-read-proof" in requests[1] and "xhigh" in requests[0]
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


def test_mlx_decoder_prefill_decode_and_cache_ownership(raw, tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx_qwen4_loop.looped_qwen4_mlx import LoopedQwen4MLX, Model, ModelArgs

    # Exercise the actual MLX-LM GDN, QSA/indexer, PLE, HC and quantizable MoE modules.
    mx.random.seed(23)
    base = Model(ModelArgs("qwen4_moe", tiny_text_config()))
    base.eval()
    weights = dict(raw)
    g = torch.Generator().manual_seed(74)
    for i in range(12, 32):
        for site in sites(i):
            linear = base.layers[i]
            for part in site.split("."):
                linear = getattr(linear, part)
            rows, cols = linear.weight.shape
            keys = [f"loop.{'core_lora' if i < 28 else 'coda_lora'}.{i}.{site}"]
            if i in PI_LAYERS and site.startswith("self_attn."):
                keys.append(f"pi.lora.{i}.{site.split('.')[-1]}")
            for key in keys:
                rank = weights[key + ".A"].shape[0]
                weights[key + ".A"] = torch.randn(rank, cols, generator=g) * 0.1
                weights[key + ".B"] = torch.randn(rows, rank, generator=g) * 0.1
    policy = Policy(3, True, 0.15)
    profile = export_bundle(weights, policy, tmp_path, {})
    sidecar = mx.load(str(tmp_path / "loop_adapter_mlx.safetensors"))
    loop = LoopedQwen4MLX(base, profile, sidecar)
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
    assert np.max(np.abs(np.array(all_logits) - np.array(base(ids)))) > 1e-5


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


@pytest.mark.parametrize("layout", ["per_head", "equal_shards"])
def test_mlx_loads_both_quantized_pack_layouts_through_stock_entry_point(tmp_path, monkeypatch, layout):
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen4_exp import checkpoint
    from mlx_qwen4_loop import looped_qwen4_mlx as runtime

    # Keep the actual 16 hash partitions and 128-wide quantized rows while reducing
    # decoder dimensions. Only the size of the model allocated by the loader is patched.
    cfg = {**tiny_text_config(), "num_hidden_layers": 4, "heads_per_ngram": 8, "ple_embed_dim": 2048}
    args = runtime.ModelArgs("qwen4_moe", cfg)
    model_class = runtime.Model
    mx.random.seed(41)
    base = model_class(args)
    ple = base.layers[1].ple
    table = ple.ple_embedding
    table_quant = dict(bits=4, group_size=32)
    projection_quant = dict(bits=8, group_size=32)
    table.ngram_embedding = [emb.to_quantized(**table_quant) for emb in table.ngram_embedding]
    ple.key_proj = ple.key_proj.to_quantized(**projection_quant)
    base.eval()
    ids = mx.array([[2, 4, 6, 8, 10, 12]])
    expected = np.array(base(ids))
    qcfg = dict(bits=8, group_size=64)
    prefix = "language_model." if layout == "equal_shards" else ""
    path = prefix + "model.layers.1.ple.ple_embedding.ngram_embedding."
    weight_map = {}
    regular, eng = {}, {}
    for key, value in tree_flatten(base.parameters()):
        if ".ngram_embedding." in key:
            continue
        if key == "model.layers.1.ple.key_proj.weight":
            qcfg[prefix + key.removesuffix(".weight")] = projection_quant
        if layout == "equal_shards":
            if key.endswith(checkpoint._FOLD_ONE):
                value = value - 1
            if key.endswith("hyper_connection.input_mix_weight_down.weight"):
                regular[prefix + key.replace("input_mix_weight_down", "block_inject_weight")] = value[cfg["hc_lowrank"]:]
                value = value[:cfg["hc_lowrank"]]
        regular[prefix + key] = value
    if layout == "equal_shards":
        for key, value in (("layer_multipliers", table._mults), ("ngram_heads_offsets", table._offsets),
                           ("ngram_heads_vocab_sizes", table._sizes)):
            regular[path.removesuffix("ngram_embedding.") + key] = value
        regular[path + "weight_scale"] = mx.array([1.0], mx.bfloat16)
    for part in ("weight", "scales", "biases"):
        arrays = [getattr(emb, part) for emb in table.ngram_embedding]
        if layout == "equal_shards":
            combined = mx.concatenate(arrays)
            padded = mx.pad(combined, [(0, -combined.shape[0] % 128), (0, 0)])
            arrays = mx.split(padded, 128)
        for i, block in enumerate(arrays):
            stem = path + ("shards." if layout == "equal_shards" else "") + str(i)
            eng[stem + "." + part] = block
            qcfg[stem] = table_quant
    for name, tensors in (("model-00001-of-00002.safetensors", regular), ("model-00002-of-00002.safetensors", eng)):
        mx.save_safetensors(str(tmp_path / name), tensors)
        weight_map.update(dict.fromkeys(tensors, name))
    disk_cfg = dict(model_type="qwen4_moe", text_config={**cfg, "num_hidden_layers": 40, "hidden_size": 2048},
                    quantization=qcfg)
    (tmp_path / "config.json").write_text(json.dumps(disk_cfg))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    monkeypatch.setattr(runtime, "Model", lambda full_args: model_class(args))
    sidecar = tmp_path / "stock"
    export_bundle({}, Policy(1, False), sidecar, {})
    stock = runtime.load_model(tmp_path, sidecar, engram="mmap" if layout == "per_head" else "ram")
    assert type(stock) is model_class
    actual = np.array(stock(ids))
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)
    from mlx_lm.generate import generate_step
    decoded = list(generate_step(ids[0], stock, max_tokens=2, prefill_step_size=3))
    assert len(decoded) == 2 and int(decoded[0][0]) == expected[0, -1].argmax()
    loaded_ple = stock.layers[1].ple
    assert (loaded_ple.key_proj.bits, loaded_ple.key_proj.group_size) == (8, 32)
    parts = loaded_ple.ple_embedding.ngram_embedding[0]._table.parts
    assert len(parts) == (16 if layout == "per_head" else 128)
