import copy
from math import prod
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from vllm_qwen4_loop.layers import (
    PACKED, Policy, expected_shapes, loop_cd_hidden, packed_slices, visits,
)
from vllm_qwen4_loop.model import Execution, adapt_projections, cache_slots, module_view


class Linear(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(width * 3, dtype=torch.float32).reshape(width, 3) / width)
        self.output_size = width

    def forward(self, x):
        return x @ self.weight.T, None


@pytest.mark.parametrize("path,width,intervals", [
    ("linear_attn.in_proj_qkvz", 12288, [(0, 8192), (8192, 12288)]),
    ("linear_attn.in_proj_ba", 64, [(0, 32), (32, 64)]),
    ("self_attn.qkv_proj", 9216, [(0, 8192), (8192, 8704), (8704, 9216)]),
    ("self_attn.qkv_proj", 9856, [(0, 8192), (8192, 8704), (8704, 9216)]),
    ("mlp.shared_expert.gate_up_proj", 1024, [(0, 512), (512, 1024)]),
])
def test_packed_rows_are_additive_and_leave_unadapted_rows_bitwise_intact(path, width, intervals):
    torch.manual_seed(7)
    assert list(packed_slices(path, width).values()) == intervals
    with pytest.raises(ValueError):
        packed_slices(path, width + 1)
    layer, parent = nn.Module(), nn.Module()
    prefix, leaf = path.rsplit(".", 1)
    if "." in prefix:
        layer.mlp = nn.Module()
        layer.mlp.shared_expert = parent
    else:
        setattr(layer, prefix, parent)
    base = Linear(width)
    original = base.weight.detach().clone()
    setattr(parent, leaf, base)
    x = torch.randn(2, 3)
    y, _ = base(x)
    expected = y.clone()
    pairs = {}
    for j, ((name, _), (lo, hi)) in enumerate(zip(PACKED[path], intervals)):
        if j == 1:  # an intentionally untouched slice between active slices
            continue
        a, b = torch.randn(2, 3), torch.randn(hi - lo, 2)
        pairs[prefix + "." + name] = (a, b)
        expected[:, lo:hi] += (x @ a.T) @ b.T
    adapt_projections(layer, pairs)
    actual, bias = getattr(parent, leaf)(x)
    torch.testing.assert_close(actual, expected)
    assert bias is None and torch.equal(base.weight, original)
    if width == 9856:
        assert torch.equal(actual[:, 9216:].view(torch.int32), y[:, 9216:].view(torch.int32))


class Slot(nn.Module):
    def __init__(self, context, prefix, attr="prefix"):
        super().__init__()
        assert prefix not in context
        context[prefix] = self
        setattr(self, attr, prefix)
        self.kv_cache = torch.zeros(1)


class GDN(Slot):
    def __init__(self, cfg, *, vllm_config, prefix, **kwargs):
        super().__init__(vllm_config.compilation_config.static_forward_context, prefix)
        self.dt_bias = nn.Parameter(torch.zeros(1))
        self.A_log = nn.Parameter(torch.ones(1))
        for name in ("in_proj_qkvz", "in_proj_ba", "out_proj", "conv1d", "norm"):
            setattr(self, name, nn.Linear(1, 1))


class QSA(Slot):
    def __init__(self, *, vllm_config, prefix, layer_id, **kwargs):
        context = vllm_config.compilation_config.static_forward_context
        super().__init__(context, prefix + ".attn", "layer_name")
        self.indexer = nn.Module()
        self.indexer.prefix = prefix + ".indexer"
        self.indexer.layer_id = layer_id
        for name in ("raw_key_cache", "compressed_key_cache"):
            setattr(self.indexer, name, Slot(context, self.indexer.prefix + "." + name))
        self.fuse_indexer_projection = True
        self.register_buffer("_k_scale", torch.tensor(0.5))
        for name in ("qkv_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            setattr(self, name, nn.Linear(1, 1))
        for name in ("q_layernorm", "k_layernorm", "rotary_emb"):
            setattr(self.indexer, name, nn.Linear(1, 1))


class HC(nn.Module):
    def combine(self, x, bo, inj):
        return x + bo * inj

    def combine_and_mix(self, x, bo, inj):
        x = self.combine(x, bo, inj)
        return x, x, None


class MoERunner(nn.Module):
    def __init__(self, *, layer_name, moe_config, gate, routed_experts, router=None, enable_dbo=False,
                 routed_input_transform=None, routed_output_transform=None, routed_scaling_factor=1, routed_scale_mode=None):
        super().__init__()
        self.layer_name, self.moe_config = layer_name, moe_config
        self.gate, self.routed_experts, self.router = gate, routed_experts, router
        self.enable_dbo = enable_dbo
        self.routed_input_transform, self.routed_output_transform = routed_input_transform, routed_output_transform
        self.routed_scaling_factor, self.routed_scale_mode = routed_scaling_factor, routed_scale_mode
        moe_config.static_all_moe_layers.append(layer_name)
        moe_config.static_forward_context[layer_name] = self


class Decoder(nn.Module):
    def __init__(self, i, config):
        super().__init__()
        prefix = f"model.layers.{i}"
        self.layer_type = "full_attention" if i % 4 == 3 else "linear_attention"
        if i % 4 == 3:
            self.self_attn = QSA(vllm_config=config, prefix=prefix + ".self_attn", layer_id=i)
        else:
            self.linear_attn = GDN(None, vllm_config=config, prefix=prefix + ".linear_attn")
        self.mlp = nn.Module()
        self.mlp.gate = Linear(256)
        self.mlp.defer_shared_add = True
        self.mlp.shared_expert = nn.Module()
        self.mlp.experts = MoERunner(layer_name=prefix + ".mlp.experts", moe_config=config.compilation_config,
                                     gate=self.mlp.gate, routed_experts=nn.Linear(1, 1))
        self.mlp_hyper_connection = HC()

    def forward(self, *, hidden_states, prev_block_output, prev_injection, positions, **kwargs):
        if prev_block_output is not None:
            hidden_states = self.mlp_hyper_connection.combine(hidden_states, prev_block_output, prev_injection)
        for owner, _ in cache_slots(self):
            owner.kv_cache.add_(positions.numel())
        return hidden_states, torch.ones_like(hidden_states), torch.ones_like(hidden_states)


@pytest.mark.parametrize("T", (1, 2, 3))
def test_controller_uses_real_visit_wrappers_and_independent_native_registrations(T, monkeypatch):
    cfg = NS(compilation_config=NS(static_forward_context={}, static_all_moe_layers=[]), quant_config=None)
    trunk = nn.Module()
    trunk.config = NS(hc_count=4)
    trunk.topk_indices_buffer = torch.zeros(3)
    trunk.layers = nn.ModuleList(Decoder(i, cfg) for i in range(40))
    trunk._start_layer_ple_prefetch = lambda *args: None
    trunk.hyper_connection_mixer = HC()
    native = NS(QwenGatedDeltaNetAttention=GDN, Qwen4ExpQSAAttention=QSA)
    delta = torch.zeros(256, 1)
    delta[42] = 100
    def factors(raw, i, site, p, policy):
        if i == 12 and p == 2 and site == "mlp.gate":
            return torch.ones(1, 3), delta
    monkeypatch.setattr("vllm_qwen4_loop.model.fold_site", factors)
    # A zero-gated entry returns the anchor. Selected mixers also see a zero update.
    def bridge(_, name, p, T):
        fields = {"A": torch.ones(2, 8 if name == "entry" else 4), "B": torch.ones(4, 2),
                  "C": torch.ones(4, 2)}
        names = ("norm_a", "norm_s", "g_state", "g_mix") if name == "entry" else ("norm", "g_scale", "g_carry")
        return {**fields, **{k: torch.zeros(4, 1) for k in names}}
    monkeypatch.setattr("vllm_qwen4_loop.model.fold_bridge", bridge)
    run = Execution(native, cfg, trunk, {}, Policy(T, False))
    order = visits(T)
    assert len(order) == 40 + 16 * (T - 1)
    owners = set()
    for v, i, p in order:
        physical, visit = trunk.layers[i], run.layers[v]
        assert v == i + (16 * (p - 1) if i >= 12 else 0)
        assert visit.mlp.experts.routed_experts.weight.data_ptr() == physical.mlp.experts.routed_experts.weight.data_ptr()
        runner_name = cfg.compilation_config.static_all_moe_layers[v]
        assert cfg.compilation_config.static_forward_context[runner_name] is visit.mlp.experts
        if i == 12:
            logits = visit.mlp.experts.gate(torch.ones(1, 3))[0]
            assert logits.float().softmax(-1).topk(1).indices.item() == (42 if p == 2 else 255)
        if i % 4 == 3:
            assert visit.self_attn.qkv_proj.weight.data_ptr() == physical.self_attn.qkv_proj.weight.data_ptr()
            assert visit.self_attn._k_scale.data_ptr() == physical.self_attn._k_scale.data_ptr()
            assert visit.self_attn.indexer.layer_id == i
        else:
            assert visit.linear_attn.A_log.data_ptr() == physical.linear_attn.A_log.data_ptr()
        for owner, attr in cache_slots(visit):
            name = getattr(owner, attr)
            assert name.startswith(f"model.layers.{v}.") and cfg.compilation_config.static_forward_context[name] is owner
            ptr = owner.kv_cache.data_ptr()
            assert ptr not in owners
            owners.add(ptr)
    state = [o for o in cfg.compilation_config.static_forward_context.values() if hasattr(o, "kv_cache")]
    assert len(state) == len(owners) and len(cfg.compilation_config.static_all_moe_layers) == len(order)
    for n in (3, 1):
        output = run(trunk, torch.arange(n), torch.arange(n), torch.zeros(n, 1), None, None)
        assert torch.equal(output, torch.full((n, 4), 40.0))
    assert all(o.kv_cache.item() == 4 for o in state)


def test_independent_adapter_containers_and_schema():
    source = nn.Sequential(nn.Linear(6, 8))
    other = module_view(source)
    assert source[0].weight.data_ptr() == other[0].weight.data_ptr()
    other[0] = copy.deepcopy(source[0])
    assert source[0].weight.data_ptr() != other[0].weight.data_ptr()
    shapes = expected_shapes()
    assert sum(prod(v) for k, v in shapes.items() if k.startswith("loop.")) == 18_961_280
    assert sum(prod(v) for k, v in shapes.items() if k.startswith("pi.")) == 3_440_640
    x = torch.randn(2, 32)
    assert loop_cd_hidden(x, torch.zeros_like(x), 0) is x


def test_native_loader_tracks_only_successfully_loaded_base_weights():
    from vllm_qwen4_loop.model import _loaded_aliases

    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.gate = Linear(256)
    layer.mlp.unloaded = nn.Linear(3, 5, bias=False)
    before = list(layer.named_parameters())
    gate = layer.mlp.gate
    delta = torch.zeros(256, 1)
    delta[42] = 100
    adapt_projections(layer, {"mlp.gate": (torch.ones(1, 3), delta)})
    loaded = _loaded_aliases(layer, {"mlp.gate.weight"}, before)
    assert loaded == {"mlp.gate.weight", "mlp.gate.base.weight"}
    assert gate.weight.data_ptr() == layer.mlp.gate.base.weight.data_ptr()
    x = torch.ones(1, 3)
    assert gate(x)[0].float().softmax(-1).topk(1).indices.item() == 255
    assert layer.mlp.gate(x)[0].float().softmax(-1).topk(1).indices.item() == 42


def test_plugin_registration_is_lazy_and_preserves_native_mappings(tmp_path, monkeypatch):
    import hashlib
    import sys
    from types import ModuleType
    from vllm_qwen4_loop import ARCH, STOCK, register

    def install(name, **attributes):
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    class StockConfig:
        @staticmethod
        def verify_and_update_model_config(config):
            config.native_model_checked = True

        @staticmethod
        def verify_and_update_config(config):
            config.native_checked = True

    models, configs, fields = {STOCK: "native.class"}, {STOCK: StockConfig}, {STOCK: "ple_layer_ids"}
    renderers = {"qwen4": ("native_renderer", "Qwen4Renderer")}
    registry = NS(get_supported_archs=models.keys, register_model=models.__setitem__)
    install("vllm", ModelRegistry=registry)
    install("vllm.model_executor.models.config", MODELS_CONFIG_MAP=configs)
    install("vllm.config.engram", _NGRAM_LAYER_FIELDS=fields)
    install("vllm.renderers.registry", RENDERER_REGISTRY=NS(renderers=renderers))
    install("vllm.tokenizers.registry", TokenizerRegistry=NS(tokenizers={"qwen4": object()}))
    register()
    assert models == {STOCK: "native.class", ARCH: f"vllm_qwen4_loop.model:{ARCH}"}
    assert configs[STOCK] is StockConfig and fields[ARCH] == fields[STOCK]
    profile = tmp_path / "profile.json"
    profile.write_text("{}")
    monkeypatch.setenv("QWEN4_LOOP_PROFILE", str(profile))
    config = NS(tokenizer_mode="auto", additional_config={"other": True})
    configs[ARCH].verify_and_update_model_config(config)
    configs[ARCH].verify_and_update_config(config)
    assert config.native_model_checked and config.native_checked and config.tokenizer_mode == "qwen4"
    assert config.additional_config == {"other": True, "qwen4_loop_profile_sha256": hashlib.sha256(b"{}").hexdigest()}
    del renderers["qwen4"]
    with pytest.raises(KeyError, match="qwen4"):
        register()


def test_stock_delegates_before_trunk_or_adapter_access(monkeypatch, tmp_path):
    import json
    import sys
    from types import ModuleType
    import vllm_qwen4_loop.model as plugin

    def module(name):
        mod = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod
    vcfg = module("vllm.config")
    vcfg.set_current_vllm_config = lambda *a: None
    native = module("vllm.models.qwen4_exp.nvidia").model = NS()
    native.MULTIMODAL_REGISTRY = NS(register_processor=lambda *a, **kw: lambda cls: cls)
    native.Qwen3VLMultiModalProcessor = native.Qwen4ExpProcessingInfo = native.Qwen3VLDummyInputsBuilder = object
    class Base(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
        def load_weights(self, weights):
            return weights
        def forward(self, ids, positions, inter, embeds, **kwargs):
            return ids
    native.Qwen4ExpForConditionalGeneration = Base
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(dict(schema_version="qwen4_loop_pi_v1", num_passes=1, pi_enabled=False)))
    monkeypatch.setenv("QWEN4_LOOP_PROFILE", str(path))
    cfg = NS(cache_config=NS(cache_dtype="bfloat16"))
    cls = plugin._model_class()
    engine = cls(vllm_config=cfg)
    ids = torch.arange(5)
    assert engine(ids, None) is ids and engine.load_weights(ids) is ids and engine.execution is None
    cfg.cache_config.cache_dtype = "nvfp4"
    with pytest.raises(ValueError, match="NVFP4 KV"):
        cls(vllm_config=cfg)
