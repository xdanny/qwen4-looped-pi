"""Exercise the three Colab entry points on CPU with the real Qwen4 decoder and chat encoder."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from mlx_qwen4_loop import sidecar_metadata
from qwen4_looped_pi.config import ProfileManifest
from qwen4_looped_pi.data_pipeline import (
    CANDIDATE_HASH,
    DEEPSWE_REVISION,
    _qualification,
)
from qwen4_looped_pi.training_rlvr import snapshot_id
from scripts import colab_stage1_train as s1
from vllm_qwen4_loop.layers import Policy, folded_tensors

ROOT = Path(__file__).resolve().parents[1]
S1 = "colab_stage1_train.py"
S2 = "colab_stage2_rlvr_update.py"
EXPORT = "export_release_artifacts.py"


def cli(script, *args, error=None):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if error is not None:
        assert p.returncode != 0 and error in p.stderr, (p.stdout, p.stderr)
        return
    assert p.returncode == 0, (p.stdout, p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demonstration(i):
    return {
        "task_id": f"task-{i}",
        "num_turns": 2,
        "language": "python",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Edit this repo."},
            {"role": "user", "content": f"Read the file {i}."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "r",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path":"file.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "r", "content": "return 2"},
            {"role": "assistant", "content": "It returns two."},
        ],
    }


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_native_mask_and_4k_windows_preserve_the_full_history():
    renderer = s1.load_renderer()
    row = demonstration(17)
    row["messages"][3]["content"] = " tool-output" * 4300 + " <|im_end|>"
    row["messages"][-1]["content"] += " code" * 4500
    full = renderer.encoder.render_tokens(row["messages"], row["tools"], reasoning_effort="off")
    selected = []
    windows = list(s1.token_windows(renderer, row, 4096))
    for batch in windows:
        ids, mask = batch["input_ids"][0], batch["assistant_mask"][0]
        assert ids == full[: len(ids)]
        scored = [i for i, b in enumerate(mask) if b]
        assert scored[-1] - scored[0] < 4096 and not any(batch["retention_mask"][0])
        selected.extend(scored)
    assert len(windows) >= 3 and selected == sorted(set(selected))
    assert renderer.decode([full[i] for i in selected]) == (
        "<tool_call>\n<function=read>\n<parameter=path>\nfile.py\n</parameter>\n</function>\n"
        "</tool_call><|im_end|>" + row["messages"][-1]["content"] + "<|im_end|>"
    )
    last = s1.retention_examples()[-1]
    (batch,) = s1.token_windows(renderer, last, 4096, retention=True)
    assert batch["input_ids"][0][:-1] == renderer.render(last["messages"], last["tools"], "off", True)
    assert sum(batch["retention_mask"][0]) == 1 and batch["retention_mask"][0][-1]
    assert not any(batch["assistant_mask"][0])


@torch.no_grad()
def test_windowed_stock_teacher_matches_full_prefill_and_visits_each_token_once():
    from argparse import Namespace

    bindings = s1.stage_bindings(Namespace(mode="toy", model_dir=None, window=11), trimmed=False)
    bindings.model.eval()
    ids = torch.arange(48).unsqueeze(0).remainder(37) + 1
    inputs = [
        {"input_ids": ids[:, :n], "attention_mask": torch.ones(1, n, dtype=torch.bool)} for n in (16, 29, 48)
    ]
    reference = [bindings.stock(batch) for batch in inputs]
    sizes = []
    layer = bindings.model.text_model.layers[0]
    hook = layer.register_forward_pre_hook(lambda module, args: sizes.append(args[0].shape[1]))
    try:
        teacher = s1.document_teacher(bindings, 11)
        actual = [teacher.stock(batch) for batch in inputs]
    finally:
        hook.remove()
    assert max(sizes) == 11 and sum(sizes) == ids.numel()
    for (workspace, hidden), (expected_workspace, expected_hidden) in zip(actual, reference, strict=True):
        torch.testing.assert_close(workspace.float(), expected_workspace, rtol=0.005, atol=1e-5)
        torch.testing.assert_close(hidden, expected_hidden, rtol=3e-5, atol=2e-6)


@pytest.fixture(scope="module")
def supervised(tmp_path_factory):
    root = tmp_path_factory.mktemp("colab-drivers")
    demos, off = root / "latent_distill_off.jsonl", root / "off.jsonl"
    demos.write_text("\n".join(json.dumps(demonstration(i)) for i in (0, 1)))
    off.write_text("\n".join(json.dumps(dict(demonstration(i), reward=r)) for i, r in [(2, 1), (3, 0)]))
    out = root / "s1"
    summary = cli(
        S1,
        "--mode",
        "toy",
        "--demos",
        demos,
        "--off-wins",
        off,
        "--out-dir",
        out,
        "--steps",
        20,
        "--train-pi-warmup",
        "--pi-steps",
        2,
        "--anchor-dir",
        root / "anchors",
    )
    return root, out, summary


def test_stage1_schedule_anchors_snapshots_and_carry(supervised):
    root, out, summary = supervised
    assert (summary["ce_windows"], summary["kl_windows"], summary["dev_windows"], summary["pi_steps"]) == (
        2,
        3,
        1,
        2,
    )
    loop, joint = out / "loop_only_s1", out / "joint_s1_warmup"
    metrics = [json.loads(line) for line in (loop / "stage1_metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 20
    assert [(r["substage"], r["depth"], r["lora_lr"]) for r in metrics[:4]] == [("bridge", 2, 0.0)] * 4
    assert all(r["substage"] == "loop" and r["lora_lr"] == 3e-5 for r in metrics[4:])
    assert all(
        r["grad_clip"] == 1
        and r["bridge_lr"] == 1e-4
        and r["lambda_kl"] == 1.0
        and r["teacher_bins"] == 33
        and math.isfinite(r["loss"])
        and math.isfinite(r["gradient_norm"])
        and r["scored_tokens"] > 0
        for r in metrics
    )
    assert [r["objective"] for r in metrics] == ["ce", "ce", "ce", "kl"] * 5
    for kind in ("ce", "kl"):
        depths = [r["depth"] for r in metrics[4:] if r["objective"] == kind]
        assert depths.count(2) == depths.count(3) > 0
    pi_rows = [json.loads(line) for line in (joint / "stage1_metrics.jsonl").read_text().splitlines()][20:]
    assert len(pi_rows) == 2 and all(r["substage"] == "pi_warmup" and r["gradient_norm"] > 0 for r in pi_rows)
    for directory, enabled in ((loop, False), (joint, True)):
        profile = ProfileManifest.from_json(directory / "profile.json")
        assert (
            profile.pi_enabled is enabled
            and sha(directory / "adapter_model.safetensors") == profile.adapter_sha256
        )
        carry = json.loads((directory / "carry_ablation.json").read_text())
        assert carry["held_out_tasks"] == ["task-0"] and carry["warmup"]["max_hidden_delta"] > 0
        assert carry["warmup"]["intact_ce"] < carry["warmup"]["carry_suppressed_ce"]
        if enabled:
            assert carry["loop_final"] == summary["carry"]["final"]
            assert math.isfinite(carry["final"]["intact_ce"]) and carry["final"]["depth"] == 2
    initial = load_file(loop / "adapter_model.safetensors")
    trained = load_file(joint / "adapter_model.safetensors")
    assert all(k.startswith("loop.") and torch.equal(v, trained[k]) for k, v in initial.items())
    assert any(v.count_nonzero() for k, v in trained.items() if k.startswith("pi.") and k.endswith(".B"))
    assert profile.loop_config["pi_lora_rank"] == 32 and profile.loop_config["pi_lora_alpha"] == 64
    anchors = [load_file(p) for p in (root / "anchors").glob("*.safetensors")]
    assert len(anchors) == 6
    for anchor in anchors:
        probs = anchor["teacher_probs"]
        assert probs.shape == (anchor["retention_mask"].sum().item(), 33)
        assert anchor["teacher_ids"].shape == (len(probs), 32)
        assert anchor["anchor"].dtype == torch.bfloat16
        torch.testing.assert_close(probs.sum(1), torch.ones(len(probs)), atol=1e-5, rtol=0)


def test_carry_gate_aborts_before_lora_unlock(supervised):
    root, _, _ = supervised
    from argparse import Namespace

    bindings = s1.stage_bindings(Namespace(mode="toy", model_dir=None, window=4096), trimmed=True)
    original = bindings.loop_hidden
    bindings.loop_hidden = lambda anchor, batch, depth, suppressed: original(anchor, batch, depth, False)
    ce, kl = [], []
    for path in sorted((root / "anchors").glob("*.safetensors")):
        (kl if load_file(path)["retention_mask"].any() else ce).append(path)
    with pytest.raises(RuntimeError, match="Carry gate failed before LoRA unlock"):
        s1.fit_loop(bindings, ce[:1], kl, ce[1:], 5)
    assert all(not p.requires_grad and p.grad is None for p in bindings.lora)


@torch.no_grad()
def collect_block(directory, snapshot, arm, depth, cursor, *, audited=False):
    """Sample with cached CPU decoding. The trainer independently replays full prefixes with gradients."""
    wrapper = s1.load_model("toy", None, s1.renderer_id("toy")).eval()
    profile = wrapper.load_adapters(snapshot)
    policy = snapshot_id(snapshot)
    model = f"pi-{policy}-t{depth}"
    sampler = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }
    generator = torch.Generator().manual_seed(416 + cursor)
    prompts = [[1, 9, 4], [1, 9, 4]]
    events = [[], []]
    result_paths = []
    for j in range(2):
        requests = [
            dict(model=model, messages=[{"role": "user", "content": "Read the fixture."}], **sampler)
            for _ in prompts
        ]
        actions, likelihoods, greedy = [[], []], [[], []], [[], []]
        out = wrapper(torch.tensor(prompts), num_passes=depth, use_cache=True, logits_to_keep=1)
        for token in range(64):
            dist = out.logits[:, -1].float().log_softmax(-1)
            nxt = torch.multinomial(dist.exp(), 1, generator=generator)
            for i in range(2):
                actions[i].append(nxt[i, 0].item())
                likelihoods[i].append(dist[i, nxt[i, 0]].item())
                greedy[i].append(dist[i].argmax().item())
            if token < 63:
                out = wrapper(nxt, cache=out.cache, num_passes=depth, use_cache=True, logits_to_keep=1)
        for i in range(2):
            events[i].extend(
                [
                    {"event": "request", "index": j, "policy": policy, "request": requests[i]},
                    {
                        "event": "turn",
                        "index": j,
                        "policy": policy,
                        "request": requests[i],
                        "sampling": sampler,
                        "replay_ready": True,
                        "prompt_token_ids": prompts[i],
                        "sampled_token_ids": actions[i],
                        "chosen_logprobs": likelihoods[i],
                        "greedy_ids": greedy[i],
                        "usage": {"prompt_tokens": len(prompts[i]), "completion_tokens": 64},
                    },
                ]
            )
        prompts = [prefix + output + [2, 12, 4] for prefix, output in zip(prompts, actions)]
    for i, turns in enumerate(events):
        dest = directory / "group-0-try-0" / str(i)
        dest.mkdir(parents=True)
        trace = dest / "trajectory.jsonl"
        trace.write_text("\n".join(map(json.dumps, turns)) + "\n")
        result = {
            "task_id": "cpu-feature",
            "seed": i,
            "base_commit": "abc",
            "image": "fixture",
            "effort": "off",
            "policy": policy,
            "model": model,
            "turns": 2,
            "output_tokens": 128,
            "primitive_ops": i + 1,
            "trajectory": trace.name,
            "classification": "solve" if i else "test_fail",
            "reward": i,
            "budget": {"max_episode_tokens": 256},
            "metadata": {"depth": depth, "renderer_hash": profile.renderer_hash},
            "sampling": sampler,
            "patch_sha256": "fixture-patch",
        }
        path = dest / "result.json"
        dump(path, result)
        if audited:
            dump(
                dest / "training_audit.json",
                {
                    "task_id": result["task_id"],
                    "admitted": True,
                    "benchmark_revision": DEEPSWE_REVISION,
                    "candidate_sha256": CANDIDATE_HASH,
                    "result_sha256": sha(path),
                    "trajectory_sha256": sha(trace),
                    "patch_sha256": result["patch_sha256"],
                },
            )
            dump(
                directory / "receipts/cpu-feature/qualified.json",
                _qualification("cpu-feature", "fixture", "abc", "pool"),
            )
        result_paths.append(str(Path("/xdlink/rollouts/block") / path.relative_to(directory)))
    dump(
        directory / "batch.json",
        {
            "policy": policy,
            "arm": arm,
            "start_cursor": cursor,
            "next_cursor": cursor + 1,
            "groups": [result_paths],
            "discarded_infrastructure_groups": [],
            "renderer_hash": profile.renderer_hash,
        },
    )


@pytest.fixture(scope="module")
def replayed(supervised):
    root, sft_dir, _ = supervised
    start = sft_dir / "joint_s1_warmup"
    protocol = root / "protocol.json"
    dump(protocol, {"train_pool": ["cpu-feature"], "training_pool_sha256": "pool"})
    records = []
    for arm, objective, depth, cursor in [("P", "grpo", 1, 0), ("LP", "gspo", 2, 0), ("LP", "gspo", 3, 1)]:
        batch = root / f"rollouts-{arm}-{cursor}"
        source = records[-1][1] if cursor else start
        collect_block(batch, source, arm, depth, cursor, audited=(arm == "LP"))
        archive = batch.with_suffix(".tar.gz")
        if arm == "LP":
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(batch, arcname="transferred-block")
        output = root / f"updated-{arm}-{cursor}"
        stats = cli(
            S2,
            "--mode",
            "toy",
            "--batch",
            archive if arm == "LP" else batch,
            "--protocol",
            protocol,
            "--snapshot",
            source,
            "--objective",
            objective,
            "--arm",
            arm,
            "--out-dir",
            output,
            *(["--efficiency-shaping"] if arm == "LP" else []),
        )
        records.append((batch, output, stats))
    return records


def test_grpo_gspo_parity_resume_and_atomic_snapshots(supervised, replayed):
    _, sft_dir, _ = supervised
    seed = load_file(sft_dir / "joint_s1_warmup" / "adapter_model.safetensors")
    for i, (_, output, stats) in enumerate(replayed):
        parity = stats["parity"]
        assert parity["tokens"] == 256 and parity["mean_abs_nats"] <= 0.1 and parity["p95_abs_nats"] <= 0.25
        assert parity["greedy_agreement"] >= 0.99
        assert (
            stats["updated"]
            and stats["attempts"] == 2
            and stats["groups"] == stats["mixed_groups"] == stats["solves"] == 1
        )
        assert stats["gradient_norm"] > 0 and stats["gradient_norms_after_clip"]["pi"] > 0
        assert stats["objective"] == ("grpo" if i == 0 else "gspo") and stats["efficiency_shaping"] == (i > 0)
        assert stats["provenance"] == (["recorded_result"] if i == 0 else ["qualified_and_audited"])
        assert math.isfinite(stats["loss"]) and stats["peak_vram_bytes"] == 0 and stats["wall_seconds"] > 0
        assert stats["policy"] == snapshot_id(output)
        state = torch.load(output / "trainer.pt", weights_only=True)
        assert state["cursor"] == state["step"] == (2 if i == 2 else 1)
        assert state["stats"]["parity"] == parity == json.loads((output / "stats.json").read_text())["parity"]
        assert state["parent_policy"] == stats["parent_policy"] and state["optimizer"]["state"]
        pi, loop = (load_file(output / f"{name}_adapter.safetensors") for name in ("pi", "loop"))
        assert any(not torch.equal(v, seed[k]) for k, v in pi.items())
        assert any(not torch.equal(v, seed[k]) for k, v in loop.items()) == (i == 2)
        assert (stats["gradient_norms_after_clip"]["loop"] > 0) == (i == 2)


def test_replay_rejects_bad_behavior_probabilities_even_with_tied_rewards(supervised, replayed):
    root, sft_dir, _ = supervised
    batch, _, _ = replayed[0]
    damaged = root / "damaged"
    shutil.copytree(batch, damaged)
    for result in damaged.rglob("result.json"):
        record = json.loads(result.read_text())
        dump(result, {**record, "reward": 0, "classification": "test_fail"})
        trajectory = result.parent / "trajectory.jsonl"
        events = [json.loads(line) for line in trajectory.read_text().splitlines()]
        for event in events:
            if event["event"] == "turn":
                event["chosen_logprobs"] = [p - 0.6 for p in event["chosen_logprobs"]]
        trajectory.write_text("\n".join(map(json.dumps, events)) + "\n")
    output = root / "failed-replay"
    cli(
        S2,
        "--mode",
        "toy",
        "--batch",
        damaged,
        "--snapshot",
        sft_dir / "joint_s1_warmup",
        "--protocol",
        root / "protocol.json",
        "--arm",
        "P",
        "--out-dir",
        output,
        error="Likelihood parity failed",
    )
    assert not output.exists()


def test_stale_policy_and_tampered_audit_leave_no_snapshot(supervised, replayed):
    root, sft_dir, _ = supervised
    _, previous_update, _ = replayed[0]
    original, _, _ = replayed[1]
    damaged = root / "bad-audit"
    shutil.copytree(original, damaged)
    output = root / "unpublished"
    args = (
        "--mode",
        "toy",
        "--batch",
        damaged,
        "--protocol",
        root / "protocol.json",
        "--arm",
        "LP",
        "--objective",
        "gspo",
        "--out-dir",
        output,
    )
    cli(S2, *args, "--snapshot", previous_update, error="must agree on policy")
    assert not output.exists()
    with next(damaged.rglob("trajectory.jsonl")).open("a") as stream:
        stream.write("\n")
    cli(S2, *args, "--snapshot", sft_dir / "joint_s1_warmup", error="stale, or quarantined training trace")
    assert not output.exists()


def test_publication_peft_folded_sidecars_and_checksums(supervised, replayed):
    from peft import PeftModel

    root, _, _ = supervised
    _, snapshot, _ = replayed[-1]
    release = root / "release"
    summary = cli(EXPORT, "--snapshot", snapshot, "--out-dir", release)
    manifest = json.loads((release / "manifest.json").read_text())
    all_names = {p.relative_to(release).as_posix() for p in release.rglob("*") if p.is_file()}
    sums = {}
    for line in (release / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest
    assert set(sums) == all_names - {"SHA256SUMS"}
    assert set(manifest["files"]) == all_names - {"SHA256SUMS", "manifest.json"}
    assert all(sha(release / k) == d for k, d in sums.items()) and len(sums) == summary["checksummed_files"]
    for name, info in manifest["files"].items():
        assert info["sha256"] == sums[name] and info["bytes"] == (release / name).stat().st_size
        tensors = load_file(release / name) if name.endswith(".safetensors") else {}
        assert info["parameters"] == sum(t.numel() for t in tensors.values()) and info["tensors"] == len(
            tensors
        )
    raw = load_file(release / "ckpt_final.safetensors")
    counts = manifest["parameters"]
    assert counts == summary["parameters"]
    assert counts["joint"] == counts["pi"] + counts["loop"] == sum(v.numel() for v in raw.values())
    source = s1.load_model("toy", None, s1.renderer_id("toy")).eval()
    source.load_adapters(snapshot)
    for k, v in source._adapter_tensors().items():
        assert torch.equal(raw[k], v)
    for name, t, cd in (("t2", 2, 0.0), ("t3", 3, 0.0), ("t2_cd015", 2, 0.15)):
        path = release / f"profile_{name}.json"
        profile = ProfileManifest.from_json(path)
        assert profile.num_passes == profile.loop_config["num_passes"] == t
        assert profile.pi_enabled and profile.loop_cd_omega == profile.loop_config["loop_cd_omega"] == cd
        assert (
            profile.adapter_sha256
            == profile.pi_sha256
            == sums["ckpt_final.safetensors"]
            == sums["adapter.safetensors"]
        )
        source.load_adapters(path)
    for name, t in (("default_t2", 2), ("default_t3", 3), ("pi_only_t1", 1)):
        folder = release / "mlx" / name
        meta = sidecar_metadata(folder)
        assert (
            meta["T"] == t
            and meta["pi_enabled"]
            and meta["source_sha256"]["adapter"] == sums["ckpt_final.safetensors"]
        )
        actual = load_file(folder / "loop_adapter_mlx.safetensors")
        expected = folded_tensors(raw, Policy(t, True))
        assert expected.keys() == actual.keys() and meta["tensor_count"] == len(expected)
        assert all(torch.equal(actual[k], v.bfloat16()) for k, v in expected.items())
    mlx_pi = release / "mlx/pi_only_t1"
    assert json.loads((mlx_pi / "adapter_config.json").read_text())["lora_parameters"]["rank"] == 32
    assert sum(v.numel() for v in load_file(mlx_pi / "adapters.safetensors").values()) == counts["pi"]
    config = json.loads((release / "pi_only_peft/adapter_config.json").read_text())
    assert (config["r"], config["lora_alpha"], config["layers_to_transform"]) == (
        32,
        64,
        [15, 19, 23, 27, 31],
    )
    peft = PeftModel.from_pretrained(
        s1.load_model("toy", None, "").base_model, str(release / "pi_only_peft")
    ).eval()
    with torch.no_grad():
        ids = torch.tensor([[1, 8, 24, 5]])
        torch.testing.assert_close(
            peft(ids, use_cache=False).logits,
            source(ids, num_passes=1, use_cache=False).logits,
            rtol=1e-5,
            atol=2e-6,
        )


def test_release_rejects_a_damaged_snapshot(supervised, replayed):
    root, _, _ = supervised
    _, snapshot, _ = replayed[-1]
    damaged = root / "bad-weights"
    shutil.copytree(snapshot, damaged)
    with (damaged / "pi_adapter.safetensors").open("ab") as stream:
        stream.write(b"changed")
    output = root / "failed-release"
    cli(EXPORT, "--snapshot", damaged, "--out-dir", output, error="SHA-256 mismatch")
    assert not output.exists()
