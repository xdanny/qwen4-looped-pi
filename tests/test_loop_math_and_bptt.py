"""Local CPU tests using real Qwen4 layers, QSA compression, PLE hashing and grouped GDN."""

import hashlib
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration,
    Qwen4MoeTextConfig, Qwen4MoeVisionConfig, torch_recurrent_gated_delta_rule,
)

from qwen4_looped_pi.config import LoopedQwen4Config, ProfileManifest
from qwen4_looped_pi.fp8_kernels import FrozenFP8ExpertBank, load_qwen4_fp8, windowed_gdn_forward
from qwen4_looped_pi.loop_modules import apply_loop_cd_hidden, count_adapter_parameters
from qwen4_looped_pi.model import LoopedQwen4Cache, LoopedQwen4MoeWrapper


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def tiny_config():
    # Keep four separate Core QSA taps, a Pi site in early Coda, one protected
    # GDN and one protected QSA. Official geometry and cadence are tested on meta.
    indexed = (3, 5, 6, 7, 9, 11)
    config = Qwen4MoeTextConfig(
        vocab_size=97, hidden_size=64, hc_count=4, hc_lowrank=8, num_hidden_layers=12,
        layer_types=["indexed_attention" if i in indexed else "linear_attention" for i in range(12)],
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4, output_gate_type="sigmoid",
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        indexer_head_dim=8, indexer_n_heads=2, indexer_kv_heads=1, indexer_budget=8, indexer_compress_ratio=4,
        ple_layer_ids=[2], heads_per_ngram=2, ngram_vocab_size_base=17, split_ngram_parts=2,
        make_ngram_vocab_size_divisible_by=8, bos_token_id=1, eos_token_id=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 1]},
    )
    config._attn_implementation = "eager"
    return config


def loop_config():
    return LoopedQwen4Config(
        hidden_size=64, num_hidden_layers=12, core_start=3, core_end=8, early_coda_end=10,
        tap_layers=(3, 5, 6, 7), pi_qsa_layers=(3, 5, 6, 7, 9), entry_rank=8, mixer_rank=4,
        loop_lora_rank=3, loop_lora_alpha=6.0, pi_lora_rank=4, pi_lora_alpha=8.0,
    )


def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        return LoopedQwen4MoeWrapper(Qwen4MoeForCausalLM(tiny_config()), loop_config())


@torch.no_grad()
def perturb(model):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(184)
        for module in (model.loop, model.pi):
            for param in module.parameters():
                param.add_(torch.randn_like(param) * 0.035)
    return model


@pytest.fixture(scope="module")
def inference_model():
    return perturb(tiny()).eval()


def token_ids(n, batch=1):
    ids = ((torch.arange(n * batch).reshape(batch, n) * 13 + 19) % 93) + 3
    if n > 3:
        ids[:, 3] = 2
    return ids


def test_full_parameter_counts_and_canonical_keys():
    c = LoopedQwen4Config()
    expected = {"loop": 18_961_280, "pi": 3_440_640, "joint": 22_401_920}
    assert count_adapter_parameters(c) == expected
    config_path = Path(__file__).resolve().parents[1] / "research/qwen4_config.json"
    t = Qwen4MoeTextConfig.from_dict(json.loads(config_path.read_text())["text_config"])
    with torch.device("meta"):
        model = LoopedQwen4MoeWrapper(Qwen4MoeForCausalLM(t), c)
    assert count_adapter_parameters(c, t) == expected
    assert sum(p.numel() for p in model.loop.parameters()) == expected["loop"]
    assert sum(p.numel() for p in model.pi.parameters()) == expected["pi"]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected["joint"]
    keys = model._adapter_tensors()
    assert keys["loop.entry.C"].shape == (4, 128)
    assert keys["loop.entry.g_state_0"].shape == (4, 2048)
    assert keys["loop.mixers.27.C"].shape == (4, 64)
    assert keys["loop.core_lora.12.linear_attn.in_proj_qkv.B"].shape == (8192, 16)
    assert keys["loop.core_lora.19.mlp.gate.delta_rem1"].shape == (16,)
    assert keys["loop.coda_lora.31.self_attn.q_proj.B"].shape == (8192, 16)
    assert keys["pi.lora.31.q_proj.A"].shape == (32, 2048)


@torch.inference_mode()
def test_stock_delegation_byte_exact_prefill_and_decode(inference_model):
    m = inference_model
    ids = token_ids(9)
    expected_cache = cache = None
    with patch.object(m, "_decoder", side_effect=AssertionError("stock touched adapter path")):
        for start, end in ((0, 3), (3, 4), (4, 5), (5, 9)):
            chunk = ids[:, start:end]
            stock = m.base_model(chunk, cache=expected_cache, use_cache=True)
            wrapped = m(chunk, num_passes=1, pi_enabled=False, cache=cache, use_cache=True)
            assert torch.equal(stock.logits.contiguous().view(torch.uint8), wrapped.logits.contiguous().view(torch.uint8))
            assert isinstance(wrapped.cache, DynamicCache)
            assert type(wrapped) is type(stock)
            expected_cache, cache = stock.cache, wrapped.cache
            assert cache.get_seq_length() == expected_cache.get_seq_length() == end


def test_entry_mixers_horizons_cd_and_suppressed_carry():
    m = tiny()
    torch.manual_seed(30)
    a = torch.randn(2, 3, 256)
    s = torch.randn_like(a)
    mixer = m.loop.mixers["3"]
    for p, total in ((2, 2), (2, 3), (3, 3)):
        assert torch.equal(m.loop.entry(a, s, p, total), a)
        assert torch.equal(mixer(a, s, p, total), a)
    assert apply_loop_cd_hidden(a, None, 0) is a
    perturb(m)
    for bridge in (m.loop.entry, mixer):
        intact = [bridge(a, s, p, t) for p, t in ((2, 2), (2, 3), (3, 3))]
        assert all(not torch.equal(x, y) for x, y in itertools.combinations(intact, 2))
        assert not torch.equal(intact[0], bridge(a, -s, 2, 2))
        assert torch.equal(bridge(a, s, 2, 2, True), bridge(a, -s, 2, 2, True))
        with pytest.raises(ValueError, match="horizon"):
            bridge(a, s, 2, 4)
    z = a + 0.2 * (a - s)
    assert torch.equal(apply_loop_cd_hidden(a, s, 0.2, False), z)
    norm = lambda x: (x.unflatten(-1, (4, 64)).square().mean(-1, keepdim=True) + 1e-6).sqrt()
    expected = (z.unflatten(-1, (4, 64)) * (norm(a) / norm(z))).flatten(-2)
    torch.testing.assert_close(apply_loop_cd_hidden(a, s, 0.2, True), expected)


def test_pi_and_loop_controls_and_initial_learning_signal():
    m = tiny().train()
    ids = token_ids(5)
    pi_only = m(ids, num_passes=1, pi_enabled=True, use_cache=False)
    pi_only.logits.square().mean().backward()
    assert all(f.B.grad.abs().max() > 0 for layer in m.pi.lora.values() for f in layer.values())
    assert all(p.grad is None for p in m.loop.parameters())
    m.zero_grad(set_to_none=True)
    m(ids, num_passes=2, pi_enabled=False, use_cache=False).logits.square().mean().backward()
    assert m.loop.entry.g_mix_0.grad.abs().max() > 0
    assert all(mix.g_carry_0.grad.abs().max() > 0 for mix in m.loop.mixers.values())
    assert all(p.grad is None for p in m.pi.parameters())
    with torch.no_grad():
        m.eval()
        stock = m.base_model(ids, use_cache=False).logits
        assert torch.equal(stock, m(ids, num_passes=1, pi_enabled=True, use_cache=False).logits)
        perturb(m)
        policies = [m(ids, num_passes=t, pi_enabled=pi, use_cache=False).logits
                    for t, pi in itertools.product((1, 2, 3), (False, True))]
        assert all(not torch.equal(a, b) for a, b in itertools.combinations(policies, 2))
        ablated = m(ids, num_passes=3, pi_enabled=True, carry_suppressed=True, use_cache=False)
        assert not torch.equal(ablated.logits, policies[-1])


def test_bptt_and_checkpoint_replay_for_every_adapter():
    model = perturb(tiny()).train()
    model.base_model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": True})
    ids = token_ids(7, 2)
    gradients = []
    for checkpointing in (False, True):
        model.gradient_checkpointing = checkpointing
        model.zero_grad(set_to_none=True)
        out = model(ids, num_passes=3, pi_enabled=True, labels=ids, use_cache=False, return_core_exits=True)
        s2 = out.core_exits[1]
        s2.retain_grad()
        out.loss.backward()
        assert s2.grad.isfinite().all() and s2.grad.abs().max() > 0
        grads = {}
        for name, param in model.named_parameters():
            if name.startswith("base_model."):
                assert param.grad is None and not param.requires_grad
            else:
                assert param.grad is not None, name
                assert param.grad.isfinite().all() and param.grad.abs().max() > 0, name
                grads[name] = param.grad.clone()
        assert any(".mlp.gate.B" in name for name in grads)
        gradients.append(grads)
    for key in gradients[0]:
        torch.testing.assert_close(gradients[0][key], gradients[1][key], rtol=2e-6, atol=1e-8, msg=key)
    assert model.text_model.layers[3].gradient_checkpointing


@pytest.mark.parametrize("depth,pi", tuple(itertools.product((1, 2, 3), (False, True))))
@pytest.mark.parametrize("length", (1, 3, 4, 5, 9))
@torch.inference_mode()
def test_cache_parity_with_trained_factors(inference_model, depth, pi, length):
    m = inference_model
    ids = token_ids(length + 4)
    opts = dict(num_passes=depth, pi_enabled=pi, loop_cd_omega=0.15, loop_cd_ref="previous")
    cache = None
    for lo, hi in ((0, length), (length, length+1), (length+1, length+2), (length+2, length+4)):
        mask = torch.ones_like(ids[:, :hi])
        full = m(ids[:, :hi], attention_mask=mask, use_cache=False, **opts)
        step = m(ids[:, lo:hi], attention_mask=mask, use_cache=True, cache=cache, **opts)
        torch.testing.assert_close(step.logits, full.logits[:, lo:], rtol=3e-5, atol=2e-6)
        cache = step.cache
        assert cache.get_seq_length() == hi
    if depth == 1 and not pi:
        assert isinstance(cache, DynamicCache)
        return
    assert isinstance(cache, LoopedQwen4Cache)
    assert len(cache.passes) == depth
    # The stock layer objects own every substate, including each indexer tail's RoPE.
    for getter in (lambda c: c.get_recurrent_state(4, 0), lambda c: c.get_conv_state(4, 0),
                   lambda c: c.layers[3].keys, lambda c: c.layers[3].values,
                   lambda c: c.get_compression_tail(3), lambda c: c.layers[3].compressed_states["indexer"]):
        assert len({getter(c).data_ptr() for c in cache.passes}) == depth
    assert cache.passes[0].get_conv_state(1, 1) is not None
    assert cache.passes[0].get_conv_state(1, 2) is not None
    for extra in cache.passes[1:]:
        assert extra.get_conv_state(1, 1) is None and extra.get_conv_state(1, 2) is None


@torch.inference_mode()
def test_request_interleaving_and_policy_mismatch(inference_model):
    m = inference_model
    ids = token_ids(9, 2)
    caches = [None, None]
    for lo, hi in ((0, 3), (3, 5), (5, 9)):
        for row, depth in enumerate((2, 3)):
            step = m(ids[row:row+1, lo:hi], num_passes=depth, use_cache=True, cache=caches[row])
            expected = m(ids[row:row+1, :hi], num_passes=depth, use_cache=False)
            torch.testing.assert_close(step.logits, expected.logits[:, lo:], rtol=3e-5, atol=2e-6)
            caches[row] = step.cache
    with pytest.raises(ValueError, match="different policy"):
        m(ids[:1, :1], num_passes=3, pi_enabled=False, cache=caches[0], use_cache=True)


@torch.no_grad()
def test_cache_reorder_and_failed_visit_requires_new_prefill():
    m = perturb(tiny()).eval()
    ids = token_ids(7, 2)
    cache = m(ids[:, :5], num_passes=3, use_cache=True).cache
    permutation = torch.tensor([1, 0, 1])
    cache.reorder_cache(permutation)
    selected = ids[permutation]
    decoded = m(selected[:, 5:6], num_passes=3, cache=cache, use_cache=True)
    full = m(selected[:, :6], num_passes=3, use_cache=False)
    torch.testing.assert_close(decoded.logits, full.logits[:, -1:], rtol=3e-5, atol=2e-6)
    with patch.object(m.text_model.layers[11], "forward", side_effect=RuntimeError("cancelled")):
        with pytest.raises(RuntimeError, match="cancelled"):
            m(selected[:, 6:], num_passes=3, cache=cache, use_cache=True)
    with pytest.raises(ValueError, match="fresh cache"):
        m(selected[:, 6:], num_passes=3, cache=cache, use_cache=True)
    cache = m(ids[:, :5], num_passes=3, use_cache=True).cache
    m.loop.entry.C.add_(0.1)
    with pytest.raises(ValueError, match="fresh cache"):
        m(ids[:, 5:6], num_passes=3, cache=cache, use_cache=True)


@pytest.mark.parametrize("depth,pi", tuple(itertools.product((1, 2, 3), (False, True))))
@torch.inference_mode()
def test_anchors_preserve_padding_eos_and_positions(inference_model, depth, pi):
    m = inference_model
    ids = token_ids(7, 2)
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    positions = ((mask.cumsum(-1)-1).clamp_min(0) + 7)[None].expand(3, -1, -1)
    opts = dict(num_passes=depth, pi_enabled=pi, loop_cd_omega=0.05, use_cache=False)
    full = m(ids, attention_mask=mask, position_ids=positions, **opts)
    anchors = m.extract_prelude_anchors(ids, mask, position_ids=positions)
    assert anchors.hidden_states.shape == (2, 7, 256) and not anchors.hidden_states.requires_grad
    replay = m.forward_from_anchors(anchors, **opts)
    torch.testing.assert_close(replay.logits, full.logits, rtol=1e-6, atol=1e-7)
    raw = m.forward_from_anchors(anchors.hidden_states, mask, position_ids=positions, **opts)
    assert torch.equal(replay.logits, raw.logits)


def _quantize(w, block_size):
    """Independent per-block encoder and BF16 decoder used to construct the reference."""
    data = torch.empty(w.shape, dtype=torch.float8_e4m3fn)
    scales = torch.empty((w.shape[0]+block_size-1)//block_size, (w.shape[1]+block_size-1)//block_size)
    restored = torch.empty_like(w)
    for r in range(scales.shape[0]):
        for c in range(scales.shape[1]):
            ix = (slice(r*block_size, (r+1)*block_size), slice(c*block_size, (c+1)*block_size))
            # Powers of two give an exact common reconstruction in BF16 and FP32.
            scale = (w[ix].float().abs().max().clamp_min(1e-8)/400).log2().ceil().exp2()
            scales[r, c] = scale
            data[ix] = (w[ix]/scale).to(data.dtype)
            restored[ix] = (data[ix].float()*scale).to(torch.bfloat16)
    return data, scales, restored


@pytest.mark.parametrize("dtype,amp", ((torch.bfloat16, False), (torch.float32, False), (torch.float32, True)))
def test_fp8_expert_backward_against_dense_reconstruction(dtype, amp):
    torch.manual_seed(22)
    e, d, mid, block = 5, 11, 7, 4
    bank = FrozenFP8ExpertBank.empty(e, d, mid, device="cpu", block_size=block)
    dense = []
    for i in range(e):
        matrices = []
        for site, shape in (("gate_proj", (mid, d)), ("up_proj", (mid, d)), ("down_proj", (d, mid))):
            weight, scale, decoded = _quantize(torch.randn(shape) / 3, block)
            bank.load_piece(i, site, "weight", weight)
            bank.load_piece(i, site, "weight_scale_inv", scale)
            matrices.append(decoded.to(dtype))
        dense.append((torch.cat(matrices[:2]), matrices[2]))
    x = torch.randn(4, d, dtype=dtype).requires_grad_()
    probs = torch.rand(4, 2, dtype=dtype).requires_grad_()
    indices = torch.tensor([[2, 0], [1, 2], [4, 1], [1, e]])
    grad = torch.randn_like(x)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        got = bank(x, indices, probs)
    dx, dp = torch.autograd.grad(got, (x, probs), grad)
    ref = torch.zeros_like(x)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        for i, (gu, dw) in enumerate(dense):
            rows, slots = torch.where(indices == i)
            gate, up = F.linear(x[rows], gu).chunk(2, -1)
            y = F.linear(F.silu(gate) * up, dw)
            ref = ref.index_add(0, rows, y * probs[rows, slots, None])
    ref_dx, ref_dp = torch.autograd.grad(ref, (x, probs), grad)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    torch.testing.assert_close(dp, ref_dp, rtol=0, atol=0)
    torch.testing.assert_close(dx, ref_dx, rtol=1e-6, atol=1e-7)
    assert dp.abs().max() > 0 and dp[-1, -1] == 0
    assert list(bank.parameters()) == [] and all(w.grad is None for w in bank.buffers())


def test_windowed_gdn_terminal_matrix_and_conv_gradients():
    g = tiny().text_model.layers[4].linear_attn
    with torch.no_grad():
        g.A_log.fill_(-5)  # Keep a measurable dependency across all 261 positions.
    torch.manual_seed(4)
    b, n = 1, 261
    x = torch.randn(b, n, 64, requires_grad=True)
    matrix = torch.randn(b, 4, 8, 8, requires_grad=True)
    tail = torch.randn(b, g.conv_dim, 3, requires_grad=True)
    y, state, history = windowed_gdn_forward(g, x, initial_state=matrix, conv_state=tail, return_state=True)
    assert history.shape == (b, g.conv_dim, 3) and state.dtype is torch.float32
    qkv = torch.cat((tail, g.in_proj_qkv(x).transpose(1, 2)), -1)
    convolved = F.silu(F.conv1d(qkv, g.conv1d.weight, groups=g.conv_dim)).transpose(1, 2)
    q, k, v = convolved.split((g.key_dim, g.key_dim, g.value_dim), dim=-1)
    decay = -g.A_log.float().exp() * F.softplus(g.in_proj_a(x).float() + g.dt_bias)
    ref, end = torch_recurrent_gated_delta_rule(
        q.reshape(b, n, 2, 8), k.reshape(b, n, 2, 8), v.reshape(b, n, 4, 8), decay,
        g.in_proj_b(x).sigmoid(), initial_state=matrix, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    normalized = g.norm(ref.reshape(-1, 8), g.in_proj_z(x).reshape(-1, 8))
    expected = g.out_proj(normalized.reshape(b, n, -1))
    torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(state, end, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(history, qkv[..., -3:])
    def loss(out, last, conv):
        return out[:, -5:].sum() + last.sum() + conv.square().mean()
    actual_grads = torch.autograd.grad(loss(y, state, history), (x, matrix, tail))
    reference_grads = torch.autograd.grad(loss(expected, end, qkv[..., -3:]), (x, matrix, tail))
    for a, r in zip(actual_grads, reference_grads):
        torch.testing.assert_close(a, r, rtol=2e-4, atol=2e-6)
    assert actual_grads[0][:, 254:256].abs().max() > 0
    assert actual_grads[1].abs().max() > 0 and actual_grads[2].abs().max() > 0


@pytest.mark.parametrize("unified", (False, True))
def test_adapter_roundtrip_and_peft(tmp_path, inference_model, unified):
    from peft import PeftModel

    m = inference_model
    m.save_adapters(tmp_path, unified=unified)
    path = tmp_path / "profile.json"
    manifest = ProfileManifest.from_json(path)
    assert manifest == ProfileManifest.from_json(manifest.to_json())
    source = tmp_path / ("adapter.safetensors" if unified else "loop_adapter.safetensors")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest.adapter_sha256
    restored = tiny().eval()
    restored.load_adapters(tmp_path)
    ids = token_ids(9)
    with torch.inference_mode():
        assert torch.equal(restored(ids, num_passes=3, use_cache=False).logits,
                           m(ids, num_passes=3, use_cache=False).logits)
    for k, v in restored._adapter_tensors().items():
        assert torch.equal(v, m._adapter_tensors()[k]), k
    target = m.export_pi_peft(tmp_path / "peft")
    peft_config = json.loads((target / "adapter_config.json").read_text())
    assert peft_config["layers_to_transform"] == list(m.loop_config.pi_qsa_layers)
    weights = load_file(target / "adapter_model.safetensors")
    assert len(weights) == 40 and all(".self_attn." in k and ".lora_" in k for k in weights)
    plain_peft = PeftModel.from_pretrained(tiny().base_model, str(target)).eval()
    with torch.inference_mode():
        expected = m(ids, num_passes=1, pi_enabled=True, use_cache=False).logits
        torch.testing.assert_close(plain_peft(ids, use_cache=False).logits, expected, rtol=1e-5, atol=2e-6)
    with source.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        restored.load_adapters(tmp_path)


@torch.no_grad()
def _official_format_fixture(directory):
    """Write all text families, separately sharded PLE rows and per-expert FP8 blocks."""
    m = tiny().base_model.eval()
    m.config._attn_implementation = "sdpa"
    parts = {"prelude": {}, "engram": {}, "core-coda-head": {}}
    for key, tensor in m.state_dict().items():
        if key == "lm_head.weight":
            parts["core-coda-head"][key] = tensor
            continue
        sub = key.removeprefix("model.")
        name = f"model.language_model.{sub}"
        layer = int(sub.split(".")[1]) if sub.startswith("layers.") else None
        group = "prelude" if sub.startswith("embed_tokens.") or (layer is not None and layer < 3) else "core-coda-head"
        dst = parts[group]
        if sub.endswith("ple_embedding.ngram_embedding.weight"):
            scale = torch.tensor([2**-10])
            raw = (tensor/scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            tensor.copy_(raw.float()*scale)
            prefix = name.removesuffix(".weight")
            for i, shard in enumerate(raw.chunk(2)):
                parts["engram"][f"{prefix}.shard_{i}.weight"] = shard.contiguous()
            parts["engram"][prefix+".weight_scale"] = scale
        elif ".mlp.experts." in sub:
            gu = sub.endswith("gate_up_proj")
            for expert, value in enumerate(tensor):
                slices = zip(("gate", "up"), value.chunk(2)) if gu else (("down", value),)
                for site, weight in slices:
                    prefix = f"{name.rsplit('.',1)[0]}.{expert}.{site}_proj"
                    # The target uses 128x128 blocks. These tiny tensors each occupy one.
                    scale = (weight.abs().max().clamp_min(1e-8)/400).log2().ceil().exp2()
                    data = (weight/scale).to(torch.float8_e4m3fn)
                    dst[prefix+".weight"], dst[prefix+".weight_scale_inv"] = data, scale.reshape(1,1)
                    weight.copy_(data.float()*scale)
        else:
            dst[name] = tensor
    files = {}
    for group, tensors in parts.items():
        path = group + ".safetensors"
        save_file(tensors, directory / path)
        files.update({name: path for name in tensors})
    raw_config = {"text_config": m.config.to_dict(), "quantization_config": {
        "quant_method": "fp8", "weight_block_size": [128, 128]}}
    (directory / "config.json").write_text(json.dumps(raw_config))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
    return m


def test_official_format_loader_cpu_table_and_trimmed_anchor_training(tmp_path):
    dense = _official_format_fixture(tmp_path)
    loaded = load_qwen4_fp8(tmp_path, device="cpu", dtype=torch.float32)
    eng = loaded.model.layers[1].ple.ple_embedding.ngram_embedding
    assert eng.weight.device.type == "cpu" and eng.weight.dtype == torch.float8_e4m3fn
    assert loaded.model.layers[1].ple.key_proj.weight.device == loaded.lm_head.weight.device
    assert all(isinstance(layer.mlp.experts, FrozenFP8ExpertBank) for layer in loaded.model.layers)
    ids = token_ids(7)
    with torch.inference_mode():
        expected = dense(ids, use_cache=False).logits
        torch.testing.assert_close(loaded(ids, use_cache=False).logits, expected, rtol=2e-6, atol=1e-7)
    full = perturb(LoopedQwen4MoeWrapper(loaded, loop_config())).eval()
    anchors = full.extract_prelude_anchors(ids)
    with torch.no_grad():
        expected = full(ids, num_passes=3, use_cache=False).logits
    full.save_adapters(tmp_path / "adapters")
    # A trimmed load must not even open a shard containing only discarded weights.
    (tmp_path / "prelude.safetensors").unlink()
    (tmp_path / "engram.safetensors").unlink()
    trim = load_qwen4_fp8(tmp_path, device="cpu", anchor_trimmed=True, core_start=3, dtype=torch.float32)
    assert trim.model.embed_tokens is None and all(layer is None for layer in trim.model.layers[:3])
    model = LoopedQwen4MoeWrapper(trim, loop_config())
    model.load_adapters(tmp_path / "adapters")
    with torch.no_grad():
        torch.testing.assert_close(model.forward_from_anchors(anchors, num_passes=3).logits, expected, rtol=0, atol=0)
    model.train()
    model.forward_from_anchors(anchors, num_passes=3, labels=ids).loss.backward()
    assert model.loop.core_lora["4"].mlp.gate.B.grad.abs().max() > 0
    assert all(p.grad is None for p in model.base_model.parameters())


@pytest.mark.parametrize("container", ("text", "conditional"))
@torch.inference_mode()
def test_native_text_and_conditional_containers(container):
    if container == "text":
        base = tiny().text_model
    else:
        vision = Qwen4MoeVisionConfig(depth=1, hidden_size=16, num_heads=2, intermediate_size=32,
                                      out_hidden_size=64, num_position_embeddings=16)
        config = Qwen4MoeConfig(text_config=tiny_config(), vision_config=vision)
        base = Qwen4MoeForConditionalGeneration(config)
    base = base.to(dtype=torch.bfloat16).eval()
    model = LoopedQwen4MoeWrapper(base, loop_config())
    ids = token_ids(5)
    expected = base(ids, use_cache=False)
    stock = model(ids, num_passes=1, pi_enabled=False, use_cache=False)
    field = "last_hidden_state" if container == "text" else "logits"
    assert torch.equal(getattr(stock, field), getattr(expected, field))
    perturb(model)
    trained = model(ids, num_passes=3, use_cache=False)
    replay = model.forward_from_anchors(model.extract_prelude_anchors(ids), num_passes=3)
    assert torch.equal(getattr(replay, field), getattr(trained, field))
    assert not torch.equal(getattr(trained, field), getattr(stock, field))
