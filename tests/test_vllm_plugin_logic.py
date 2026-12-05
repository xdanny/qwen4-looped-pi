import copy
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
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
    original_config = configs[ARCH]
    register()
    assert configs[ARCH] is original_config and fields[ARCH] == "ple_layer_ids"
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


def tiny_v2(monkeypatch, *, hidden=4, pi=True, seed=4103, **options):
    """Use the production folding and validation with reduced linear widths."""
    from vllm_qwen4_loop import SCHEMA_V2, layers as l
    monkeypatch.setitem(l.GEOMETRY, "hidden_size", hidden)
    for name in l.QSA:
        monkeypatch.setitem(l.QSA, name, (hidden, hidden))
    for name in l.GDN:
        monkeypatch.setitem(l.GDN, name, (hidden, hidden))
    for name in l.SHARED:
        monkeypatch.setitem(l.SHARED, name, (hidden, hidden))
    cfg = dict(num_passes=3, pi_enabled=pi, schema_version=SCHEMA_V2, pi_lora_rank=2, pi_lora_alpha=4.0,
               entry_rank=3, mixer_rank=2)
    policy = l.Policy(**(cfg | options))
    gen = torch.Generator().manual_seed(seed)
    raw = {k: torch.randn(shape, generator=gen) * 0.18 for k, shape in l.expected_shapes(policy).items()
           if pi or not k.startswith("pi.")}
    return policy, raw


def dense_titus(raw, name, current, previous, policy, p):
    """Unfolded FP32 reference. Compute both horizon rows from the physical gate tables."""
    from torch.nn import functional as F
    x = current.unflatten(-1, (4, -1)).float()
    m = previous.unflatten(-1, (4, -1)).float()
    rms = lambda t: (t.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    match = lambda t, ref: t * (rms(ref) / rms(t))
    entry = name == "entry"
    prefix = "loop.workspace_entry." if entry else "loop.cross_pass_mixers." + name.split(".")[-1] + "."
    w = {k[len(prefix):]: t for k, t in raw.items() if k.startswith(prefix)}
    def gate(key):
        base = w[key + "_base" if entry else key]
        if policy.per_pass_conditioning:
            stem = "dkappa" if key == "delta_kappa" else key
            cap = min(len(w[stem + "_pass"]) - 1, max(policy.max_trained_passes - 2, 0))
            base = base + w[stem + "_pass"][min(p-2, cap)] + w[stem + "_rem"][min(policy.num_passes-p, cap)]
        return base.tanh() if policy.delta_rms_match or key == "g_state" else base
    if entry:
        ns = m / rms(m) * (1 + w["norm_s.weight"])
        na = x / rms(x) * (1 + w["norm_a.weight"])
        feats = torch.cat((ns.flatten(-2), na.flatten(-2)), -1)
        d = F.linear(F.linear(feats, w["entry_a"]), w["entry_b"]).reshape_as(x)
        state = match(ns, x) if policy.s_hat_mode == "rms_match" else ns * rms(x)
        g_state = 1 if policy.force_carry else gate("g_state")
        out = x + g_state * (state - x) + gate("g_mix") * (match(d, x) if policy.delta_rms_match else d)
    else:
        nm = m / rms(m) * (1 + w["norm.weight"])
        d = F.linear(F.linear(nm.flatten(-2), w["mix_a"]), w["mix_b"]).reshape_as(x)
        out = x + gate("delta_kappa") * x + gate("gamma") * (match(d, x) if policy.delta_rms_match else d)
    return out.flatten(-2).to(current.dtype)


@pytest.mark.parametrize("s_hat", ["rms_match", "mul_ref_rms"])
@pytest.mark.parametrize("matched", [False, True])
def test_titus_gates_and_slot_folding_against_unfolded_equations(monkeypatch, s_hat, matched):
    from dataclasses import replace
    from vllm_qwen4_loop.layers import TitusEntry, TitusMixer, fold_bridge, pass_slots
    policy, raw = tiny_v2(monkeypatch, pi=False, s_hat_mode=s_hat, delta_rms_match=matched)
    x = torch.linspace(-1.3, 0.97, 64).reshape(4, 16) * torch.tensor([.1, 1., 3., 7.]).repeat_interleave(4)
    m = x.flip((0, 1)) + 0.77
    x[0, :4] *= 1e-7
    maximum = 0.0
    for p, T, slots in ((2, 2, (0, 0)), (2, 3, (0, 1)), (3, 3, (1, 0)), (5, 8, (1, 1))):
        assert pass_slots(p, T, 7, 3) == slots
        fixed = replace(policy, num_passes=T)
        for name in ("entry", *(f"mixers.{i}" for i in fixed.mixer_layers)):
            fields = fold_bridge(raw, name, p, T, fixed)
            module = (TitusEntry if name == "entry" else TitusMixer)(fields, fixed)
            with torch.autocast("cpu", torch.bfloat16):
                result = module(x, m)
            ref = dense_titus(raw, name, x, m, fixed, p)
            maximum = max(maximum, (result - ref).abs().max().item())
    print(f"Torch bridge max_abs={maximum:.9g}")
    assert maximum < 1e-5


@pytest.mark.parametrize("pi_mode", ["all_passes", "final_pass_only"])
def test_horizon_lora_control_and_coda_pi(monkeypatch, pi_mode):
    from dataclasses import replace
    from vllm_qwen4_loop.layers import fold_site
    policy, raw = tiny_v2(monkeypatch, loop_lora_rank=2, coda_lora_layers=4, coda_lora_rank=2, pi_pass_mode=pi_mode)
    x = torch.tensor([[.1, .2, -.3, 1.]])
    for control, T in ((False, 1), (False, 2), (False, 3), (True, 1)):
        fixed = replace(policy, num_passes=T, control_t1=control)
        for p, layer in [*((p, 15) for p in range(1, T+1)), (T, 31)]:
            contributions = []
            key = f"loop.layers.{layer}.self_attn.q_proj"
            if (p > 1 or control) or (layer == 31 and T > 1):
                mid = x @ raw[key + ".lora_a"].T
                if layer == 15:
                    mid *= 1 + raw[key + ".pass_delta"][max(0, p-2)] + raw[key + ".rem_delta"][T-p]
                contributions.append((mid @ raw[key + ".lora_b"].T) * 16)
            if pi_mode == "all_passes" or p == T:
                key = f"pi.lora.{layer}.q_proj"
                contributions.append((x @ raw[key + ".A"].T @ raw[key + ".B"].T) * 2)
            pair = fold_site(raw, layer, "self_attn.q_proj", p, fixed)
            if contributions:
                torch.testing.assert_close(x @ pair[0].T @ pair[1].T, sum(contributions))
            else:
                assert pair is None


class _NoScalarDispatch(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("tensor scalar extraction during captured forward")
        if func == torch.ops.aten._to_copy.default and str((kwargs or {}).get("device")) == "cpu":
            raise AssertionError("explicit D2H copy during captured forward")
        return func(*args, **(kwargs or {}))


@contextmanager
def NoHostScalars():
    def reject(*args, **kwargs):
        raise AssertionError("tensor host access during captured forward")
    with _NoScalarDispatch(), ExitStack() as stack:
        for name in ("item", "tolist", "cpu", "numpy"):
            stack.enter_context(patch.object(torch.Tensor, name, reject))
        yield


def fake_trunk():
    cfg = NS(compilation_config=NS(static_forward_context={}, static_all_moe_layers=[]), quant_config=None)
    trunk = nn.Module()
    trunk.config = NS(hc_count=4)
    trunk.topk_indices_buffer = torch.zeros(3)
    trunk.layers = nn.ModuleList(Decoder(i, cfg) for i in range(40))
    trunk._start_layer_ple_prefetch = lambda *args: None
    trunk.hyper_connection_mixer = HC()
    native = NS(QwenGatedDeltaNetAttention=GDN, Qwen4ExpQSAAttention=QSA)
    return native, cfg, trunk


@pytest.mark.parametrize("source,anchor_only", [("core_exit", False), ("layer_tap", False), ("core_exit", True)])
@pytest.mark.parametrize("ref", ["first", "previous"])
def test_v2_delayed_hc_equals_eager_noncommuting_oracle(monkeypatch, source, anchor_only, ref):
    from vllm_qwen4_loop.layers import TAPS
    policy, raw = tiny_v2(monkeypatch, pi=False, mixer_source=source, anchor_only=anchor_only, loop_cd_ref=ref,
                          loop_cd_omega=.2)
    native, cfg, trunk = fake_trunk()
    run = Execution(native, cfg, trunk, raw, policy)
    combines = []
    def combine(x, bo, inj):
        return x * inj + bo
    def step(x, i):
        return torch.roll(x, 1, -1) * .17 + (i + 1) * .001, 1.01 + i * .0002
    for _, i, _ in run.order:
        def explicit(x, bo, inj, lid=i):
            combines.append(lid)
            return combine(x, bo, inj)
        trunk.layers[i].mlp_hyper_connection.combine = explicit
    for v, i, _ in run.order:
        def delayed(*, hidden_states, prev_block_output, prev_injection, lid=i, **kw):
            x = hidden_states if prev_block_output is None else combine(hidden_states, prev_block_output, prev_injection)
            return x, *step(x, lid)
        run.layers[v].forward = delayed
    trunk.hyper_connection_mixer.combine_and_mix = lambda x, bo, inj: (None, combine(x, bo, inj), None)
    inp = torch.arange(16).reshape(4, 4) * .025
    ids = torch.arange(4)
    with NoHostScalars():
        actual = run(trunk, ids, ids, inp, None, None)
    boundaries = [11, 27, 27, 27]
    mixer_boundaries = len(TAPS) * ((3 if source == "layer_tap" else 2) if not anchor_only else 0)
    assert len(combines) == len(boundaries) + mixer_boundaries
    assert all(lid in {11, 14, 18, 22, 26, 27} for lid in combines)
    x = torch.cat([inp] * 4, -1)
    taps = {}
    for _, i, p in run.order:
        if i == 12:
            if p == 1:
                anchor = x
            else:
                previous_exit = x
                if p == 2:
                    first = x
                previous, taps = taps, {}
                x = anchor if anchor_only else dense_titus(raw, "entry", anchor, previous_exit, policy, p)
        if i in TAPS and not anchor_only:
            taps[i] = x
            if p > 1:
                x = dense_titus(raw, f"mixers.{i}", x, previous[i] if source == "layer_tap" else previous_exit, policy, p)
        if i == 28:
            x = loop_cd_hidden(x, first if ref == "first" else previous_exit, .2)
        x = combine(x, *step(x, i))
    torch.testing.assert_close(actual, x, rtol=2e-5, atol=1e-5)
    print(f"{source=} {anchor_only=} explicit HC boundaries={len(combines)}")


def test_packed_banks_match_unpacked_fp32_and_bfloat16_on_strided_input():
    from vllm_qwen4_loop.layers import SlicedLoRALinear
    torch.manual_seed(41)
    base = nn.Linear(9, 15, bias=False)
    pairs = [(1, 6, (torch.randn(2, 9), torch.randn(5, 2))), (8, 13, (torch.randn(3, 9), torch.randn(5, 3)))]
    for dtype in (torch.float32, torch.bfloat16):
        model = SlicedLoRALinear(base.to(dtype), pairs, packed=True)
        for x in (torch.randn(5, 9).to(dtype), torch.randn(5, 18).to(dtype)[:, ::2]):
            ref = base(x).clone()
            for lo, hi, (a, b) in pairs:
                ref[:, lo:hi] = (ref[:, lo:hi].float() + x.float() @ a.T @ b.T).to(dtype)
            with NoHostScalars():
                actual = model(x)
            torch.testing.assert_close(actual, ref)
            assert torch.equal(actual[:, [0, 6, 7, 13, 14]], ref[:, [0, 6, 7, 13, 14]])
