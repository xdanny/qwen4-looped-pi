import asyncio
import json
import sys
from dataclasses import asdict, replace
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from scripts.colab_serve_vllm import build_serve_args
from test_vllm_plugin_logic import NoHostScalars, fake_trunk, tiny_v2
from vllm_qwen4_loop import model as plugin
from vllm_qwen4_loop.layers import digest, load_checkpoint, read_profile
from vllm_qwen4_loop.worker_ext import (
    TOOL_CLOSE, TOOL_OPEN, LoopedWorkerExtension, packed_tool_mask, reload_engine_loop_adapters, tool_guard_model_state,
)


def arg(argv, name):
    assert argv.count(name) == 1
    return argv[argv.index(name) + 1]


@pytest.mark.parametrize("sm", [(8, 0), (8, 9), (9, 0)])
def test_launcher_graph_offload_and_cache_precision(sm):
    env = {"QWEN4_LOOP_PROFILE": "/path with spaces/profile.json", "SERVED_MODEL_NAME": "loop-pi-t3",
           "VLLM_API_KEY": "key with spaces", "VLLM_EXTRA_ARGS": "--max-num-seqs 4 --max-num-seqs=4"}
    argv = build_serve_args(capability=sm, env=env)
    assert arg(argv, "--served-model-name") == "loop-pi-t3" and arg(argv, "--api-key") == "key with spaces"
    assert arg(argv, "--max-num-seqs") == "4" and "--enable-prefix-caching" in argv
    assert arg(argv, "--kv-cache-dtype") == "bfloat16"
    assert json.loads(arg(argv, "--attention-config")) == {"indexer_kv_dtype": "bf16"}
    assert json.loads(arg(argv, "--engram-config")) == {"cpu_offload": True}
    assert json.loads(arg(argv, "--compilation-config")) == {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    assert json.loads(arg(argv, "--additional-config")) == {"gdn_prefill_backend": "triton"}
    assert arg(argv, "--worker-extension-cls").endswith(".LoopedWorkerExtension")
    env["QWEN4_INDEXER_KV_DTYPE"] = "fp8"
    if sm < (8, 9):
        with pytest.raises(ValueError, match="SM89"):
            build_serve_args(capability=sm, env=env)
    else:
        assert json.loads(arg(build_serve_args(capability=sm, env=env), "--attention-config"))["indexer_kv_dtype"] == "fp8"


def test_launcher_fallbacks_and_conflicting_overrides():
    env = {"VLLM_API_KEY": "k", "QWEN4_ENFORCE_EAGER": "1", "QWEN4_DISABLE_ENGRAM_OFFLOAD": "1"}
    argv = build_serve_args(capability=80, policy=True, env=env,
                            extra_args=['--additional-config', '{"test":1}', '--no-enable-prefix-caching'])
    assert "--enforce-eager" in argv and "--compilation-config" not in argv
    assert json.loads(arg(argv, "--engram-config")) == {"cpu_offload": False}
    assert json.loads(arg(argv, "--additional-config")) == {"test": 1, "gdn_prefill_backend": "triton"}
    assert "--enable-prefix-caching" not in argv
    assert "--engram-config" not in build_serve_args(capability=80, policy=True, env=env | {"QWEN4_OMIT_ENGRAM_CONFIG": "1"})
    compact = build_serve_args(capability=80, policy=True, env=env, extra_args="--strip-zero-loras")
    assert json.loads(arg(compact, "--additional-config"))["qwen4_loop_strip_zero_loras"] is True
    assert "--strip-zero-loras" not in compact
    for extra in ('--max-model-len 1 --max-model-len=2', '--compilation-config.mode 0',
                  '''--attention-config '{"indexer_kv_dtype":"bf16"}' --attention-config.indexer_kv_dtype fp8'''):
        with pytest.raises(ValueError, match="[Cc]onflict"):
            build_serve_args(capability=80, policy=True, env=env, extra_args=extra)
    stock = build_serve_args(capability=80, env={"VLLM_API_KEY": "k"})
    assert "--hf-overrides" not in stock and "--worker-extension-cls" not in stock
    assert arg(build_serve_args(capability=80, policy=True, env={}), "--api-key").startswith("q4-")


def test_packed_tool_guard_handles_chunked_prefill_prefix_hits_and_mixed_decode():
    # Physical request row 2 is inside a cached call. Row 0 has already closed it.
    history = torch.tensor([[2, TOOL_OPEN, TOOL_CLOSE, 7], [9, 0, 0, 0], [8, TOOL_OPEN, 4, 5]])
    indices = torch.tensor([2, 0, 1])
    ids = torch.tensor([13, TOOL_CLOSE, 9, TOOL_OPEN, 10, TOOL_CLOSE, 17])
    starts = torch.tensor([0, 3, 5, 7])
    with NoHostScalars():
        result = packed_tool_mask(ids, starts, history, indices, torch.tensor([3, 4, 0]))
    assert result.tolist() == [False, True, True, False, False, True, True]
    class State:
        def __init__(self):
            self.max_num_tokens, self.device = 12, "cpu"
        def prepare_dummy_inputs(self, *args):
            return {"ngram_context": 1}
        def prepare_inputs(self, *args):
            return {"ngram_context": 2}
    state = tool_guard_model_state(State)()
    capture = state.prepare_dummy_inputs(3, 8)
    batch = NS(input_ids=ids, query_start_loc=starts, idx_mapping=indices, num_reqs=3, num_tokens=7, num_tokens_after_padding=8)
    reqs = NS(all_token_ids=NS(gpu=history), num_computed_tokens=NS(gpu=torch.tensor([4, 0, 3])))
    replay = state.prepare_inputs(batch, reqs)
    assert capture["loop_cd_mask"].data_ptr() == replay["loop_cd_mask"].data_ptr()
    assert replay["ngram_context"] == 2 and torch.equal(capture["loop_cd_mask"][:7], result)


def save_profile(root, policy, raw, *, bad_hash=False):
    root.mkdir(exist_ok=True)
    file = root / "adapter.safetensors"
    save_file(raw, file)
    checksum = "0"*64 if bad_hash else digest(file)
    meta = dict(schema_version=policy.schema_version, num_passes=policy.num_passes, pi_enabled=policy.pi_enabled,
                loop_config=asdict(policy), adapter_sha256=checksum,
                pi_sha256=checksum if any(k.startswith("pi.") for k in raw) else "", renderer_hash="pinned")
    p = root / "profile.json"
    p.write_text(json.dumps(meta))
    return p


def test_control_t1_acquires_a_loop_only_joint_file_and_bridges_are_bypassed(tmp_path, monkeypatch):
    from vllm_qwen4_loop import layers
    policy, raw = tiny_v2(monkeypatch, pi=False, gate_lora_rank=1, coda_gate_lora_rank=1, coda_lora_layers=4)
    native, cfg, trunk = fake_trunk()
    monkeypatch.setitem(layers.SHARED, "mlp.gate", (256, 3))
    for k in raw:
        if k.endswith(".lora_a"):
            raw[k] = torch.ones(1, 3)
        if k.endswith(".lora_b"):
            raw[k] = torch.zeros(256, 1)
            raw[k][42] = 100
    path = save_profile(tmp_path, policy, raw)
    monkeypatch.setenv("VLLM_LOOPED_CONTROL_T1", "1")
    manifest, ctl = read_profile(path)
    assert ctl.num_passes == 1 and ctl.loop_cd_omega == 0 and not ctl.stock
    state, _ = load_checkpoint(path, manifest, ctl)
    run = plugin.Execution(native, cfg, trunk, state, ctl)
    assert len(run.order) == 40 and len(run.entries) == len(run.mixers) == 0
    assert cfg.compilation_config.static_all_moe_layers == [x.mlp.experts.layer_name for x in run.layers]
    for i in (12, 31):
        assert run.layers[i].mlp.experts.gate(torch.ones(1, 3))[0].argmax().item() == 42


class Engine:
    def __init__(self, worker):
        self.worker = worker
        self.prefix = {"old"}
        self.active, self.paused, self.events = 1, False, []

    async def pause_generation(self, mode, clear_cache):
        assert mode == "wait" and not self.paused
        self.active, self.paused = 0, True
        self.events.append("drain")

    async def collective_rpc(self, method, args, kwargs=None):
        assert self.paused and not self.active
        self.events.append(method)
        return [getattr(self.worker, method)(*args, **(kwargs or {}))]

    async def reset_prefix_cache(self, reset_running_requests, reset_connector):
        assert self.paused and reset_connector and not reset_running_requests
        self.events.append("reset")
        self.prefix.clear()
        return True

    async def resume_generation(self):
        self.paused = False
        self.events.append("resume")


def test_reload_keeps_all_pointers_and_validation_is_atomic(tmp_path, monkeypatch):
    from vllm_qwen4_loop import layers
    policy, raw = tiny_v2(monkeypatch, pi=False, gate_lora_rank=1)
    native, cfg, trunk = fake_trunk()
    monkeypatch.setitem(layers.SHARED, "mlp.gate", (256, 3))
    for key in raw:
        if key.endswith(".lora_a"):
            raw[key] = torch.full((1, 3), .25)
        if key.endswith(".lora_b"):
            raw[key] = torch.zeros(256, 1)
    run = plugin.Execution(native, cfg, trunk, raw, policy)
    # Use the actual model's checkpoint staging method on the tiny native trunk.
    vcfg = ModuleType("vllm.config")
    vcfg.set_current_vllm_config = lambda *a: None
    monkeypatch.setitem(sys.modules, "vllm.config", vcfg)
    native.Qwen4ExpForConditionalGeneration = nn.Module
    native.MULTIMODAL_REGISTRY = NS(register_processor=lambda *a, **k: lambda cls: cls)
    native.Qwen3VLMultiModalProcessor = native.Qwen4ExpProcessingInfo = native.Qwen3VLDummyInputsBuilder = object
    mod = ModuleType("vllm.models.qwen4_exp.nvidia")
    mod.model = native
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    cls = plugin._model_class()
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.execution = run
    model._manifest = {"renderer_hash": "pinned"}
    model._source_dtypes = {k: v.dtype for k, v in raw.items()}
    model._policy, model.policy_digest, model.policy_epoch = policy, "", 0
    worker = LoopedWorkerExtension()
    worker.model_runner = NS(get_model=lambda: model)
    engine = Engine(worker)
    targets = {id(run.cd_omega_buf), id(run.cd_thinking_buf)}
    for bridge in (*run.entries.values(), *run.mixers.values()):
        targets.update(id(buf) for buf in bridge.buffers())
    for _, _, bank in run.factor_banks:
        targets.update((id(bank.a_t), id(bank.b_t)))
    def ptrs():
        return {name: buf.data_ptr() for name, buf in run.named_buffers() if id(buf) in targets}
    original = ptrs()
    key = "loop.layers.12.mlp.gate.lora_proj.lora_b"
    changed = dict(raw)
    changed[key] = torch.full_like(raw[key], .5)
    changed["loop.workspace_entry.g_state_base"] = raw["loop.workspace_entry.g_state_base"] + .4
    active = save_profile(tmp_path / "active", replace(policy, loop_cd_omega=.2), changed)
    zero = save_profile(tmp_path / "zero", policy, raw)
    x = torch.linspace(-1, .7, 16).view(4,4)
    def decode():
        with NoHostScalars():
            return run(trunk, torch.arange(4), torch.arange(4), x, None, None)
    baseline = decode()
    for path, epoch, nonzero in [(active, 1, True), (zero, 2, False), (active, 3, True), (active, 3, True)]:
        engine.events.clear()
        result = asyncio.run(reload_engine_loop_adapters(engine, path))
        assert not engine.prefix and not engine.paused
        assert engine.events == ["drain", "prepare_loop_adapter_reload", "reset", "reload_loop_adapters", "resume"]
        assert result["epoch"] == epoch and original == ptrs()
        assert bool(run.factor_banks[0][2].b_t.count_nonzero()) == nonzero
        assert torch.equal(baseline, decode()) != nonzero
    print(f"stable registered adapter data_ptrs={len(original)}, epochs=1,2,3,3")
    snapshot = {name: buf.clone() for name, buf in run.named_buffers() if id(buf) in targets}
    invalid = changed.copy()
    del invalid[next(reversed(invalid))]
    nan = changed.copy()
    nan[key] = torch.full_like(raw[key], float("nan"))
    cases = [(policy, invalid, False, "Missing"), (policy, changed, True, "SHA-256"),
             (policy, nan, False, "Nonfinite"), (replace(policy, mixer_source="layer_tap"), changed, False, "topology"),
             (replace(policy, entry_rank=4), changed, False, "Invalid adapter tensor")]
    for i, (p, state, bad_hash, message) in enumerate(cases):
        path = save_profile(tmp_path / f"bad{i}", p, state, bad_hash=bad_hash)
        with pytest.raises(ValueError, match=message):
            asyncio.run(reload_engine_loop_adapters(engine, path))
        assert original == ptrs() and model.policy_epoch == 3 and not engine.paused
        assert all(torch.equal(run.get_buffer(k), value) for k, value in snapshot.items())
    # Fail after writing every destination. Roll back each buffer before exposing an epoch.
    from vllm_qwen4_loop import worker_ext
    def fail_first_sync(tensor):
        monkeypatch.setattr(worker_ext, "_synchronize", lambda tensor: None)
        raise RuntimeError("device copy failed")
    monkeypatch.setattr(worker_ext, "_synchronize", fail_first_sync)
    with pytest.raises(RuntimeError, match="device copy failed"):
        asyncio.run(reload_engine_loop_adapters(engine, zero))
    assert engine.paused and original == ptrs() and model.policy_epoch == 3
    assert all(torch.equal(run.get_buffer(k), value) for k, value in snapshot.items())


def test_compact_capture_rejects_newly_active_projection(monkeypatch):
    from vllm_qwen4_loop import layers
    policy, raw = tiny_v2(monkeypatch, pi=False, gate_lora_rank=1)
    native, cfg, trunk = fake_trunk()
    cfg.additional_config = {"qwen4_loop_strip_zero_loras": True}
    monkeypatch.setitem(layers.SHARED, "mlp.gate", (256, 3))
    for key in raw:
        if key.endswith(".lora_a"):
            raw[key] = torch.ones(1, 3)
        elif key.endswith(".lora_b"):
            raw[key] = torch.zeros(256, 1)
    key = "loop.layers.12.mlp.gate.lora_proj.lora_b"
    raw[key].fill_(1)
    run = plugin.Execution(native, cfg, trunk, raw, policy)
    assert len(run.factor_banks) == policy.num_passes - 1
    changed = dict(raw)
    changed[key] = torch.zeros_like(raw[key])
    assert run.stage_reload(changed, policy)
    changed[key.replace(".12.", ".13.")] = raw[key]
    with pytest.raises(ValueError, match="Omitted loop factor 13"):
        run.stage_reload(changed, policy)


def test_calibrated_virtual_qsa_scales_survive_initial_and_repeated_loading():
    native, cfg, trunk = fake_trunk()
    physical = trunk.layers[15].self_attn
    view = plugin.new_core_visit(native, trunk.layers[15], cfg, trunk, 15, "model.layers.47").self_attn
    for module in (view, physical):
        module.attn = nn.Module()
        for child in (module, module.attn, module.indexer):
            for name in plugin.SCALE_NAMES:
                if name.endswith("_float"):
                    setattr(child, name, 1.0)
                elif not hasattr(child, name):
                    child.register_buffer(name, torch.ones(()))
    for epoch in (1, 2):
        for i, child in enumerate((physical, physical.attn, physical.indexer), 1):
            for j, name in enumerate(plugin.SCALE_NAMES, 1):
                value = epoch + i / 4 + j / 16
                if name.endswith("_float"):
                    setattr(child, name, value)
                else:
                    getattr(child, name).fill_(value)
        plugin.propagate_qsa_scales(physical, view)
        for src, dst in zip((physical, physical.attn, physical.indexer), (view, view.attn, view.indexer)):
            for name in plugin.SCALE_NAMES:
                assert getattr(src, name) == getattr(dst, name)
    assert view._k_scale.data_ptr() == physical._k_scale.data_ptr()
    assert view.kv_cache.data_ptr() != physical.kv_cache.data_ptr()
