"""Fresh Pi rollouts and one grouped policy update per snapshot, alternating serving and training."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib import request

import torch
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from .colab_ledger import atomic_json
from .data_pipeline import (
    PROTOCOL,
    TrainingTraceAudit,
    checked_training_result,
    file_sha,
    materialize_external,
    training_records,
)
from .pi_pier_agent import EpisodeBudget, PiDeepSWEHarness, TaskSpec
from .training_sft import atomic_torch, load_factory, load_wrapper


class ParityError(RuntimeError):
    pass


@dataclass
class ReplayBindings:
    model: torch.nn.Module
    hidden: Callable
    head: Callable
    pi: tuple
    loop: tuple
    renderer_hash: str


def bind_replay(wrapper):
    def hidden(ids, depth):
        return wrapper(
            input_ids=ids,
            num_passes=depth,
            pi_enabled=True,
            loop_cd_omega=0.0,
            use_cache=False,
            return_logits=False,
        ).last_hidden_state

    return ReplayBindings(
        wrapper,
        hidden,
        wrapper.lm_head,
        tuple(wrapper.pi.parameters()),
        tuple(wrapper.loop.parameters()),
        wrapper.renderer_hash,
    )


def parity_gate(current, behavior, greedy, old_greedy):
    current, behavior = (
        torch.as_tensor(a, dtype=torch.float64).detach().cpu().flatten() for a in (current, behavior)
    )
    greedy, old_greedy = (torch.as_tensor(a).detach().cpu().flatten() for a in (greedy, old_greedy))
    if current.numel() < 256 or not (current.shape == behavior.shape == greedy.shape == old_greedy.shape):
        raise ParityError("Require at least 256 aligned chosen-token likelihoods and greedy IDs")
    error = (current - behavior).abs()
    mean, p95 = float(error.mean()), float(torch.quantile(error, 0.95))
    agreement = float((greedy == old_greedy).double().mean())
    if not torch.isfinite(error).all() or mean > 0.10 or p95 > 0.25 or agreement < 0.99:
        raise ParityError(f"Likelihood parity failed: mean={mean:.6f}, p95={p95:.6f}, greedy={agreement:.6f}")
    return dict(tokens=current.numel(), mean_abs_nats=mean, p95_abs_nats=p95, greedy_agreement=agreement)


def relative_advantages(episodes, efficiency_shaping=False):
    successes = [e["reward"] for e in episodes]
    if any(type(s) not in (int, float) or s not in (0, 1) for s in successes):
        raise ValueError("Verifier rewards must be binary")
    rewards = torch.tensor(successes, dtype=torch.float64)
    if len(set(successes)) < 2:
        return torch.zeros_like(rewards)
    if efficiency_shaping:
        for i, e in enumerate(episodes):
            cap = e["budget"]["max_episode_tokens"]
            if not cap:
                raise ValueError("Efficiency shaping requires a predeclared finite generation cap")
            rewards[i] += successes[i] * (
                0.05 * max(0.0, min(1.0, 1 - e["primitive_ops"] / 30))
                - 0.05 * min(1.0, e["output_tokens"] / cap)
            )
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)


def clipped_policy_loss(new, old, advantage, objective="grpo"):
    log_ratio = new - old
    if objective == "gspo":
        log_ratio = log_ratio.mean()
    elif objective != "grpo":
        raise ValueError("Unknown policy objective")
    ratio = log_ratio.exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()


def sampled_distribution(logits, sampled, start, sampling):
    """vLLM presence penalty on previous output tokens of this turn, temperature, then top-k/top-p."""
    scores = logits.float()
    temperature, k, p = sampling["temperature"], sampling["top_k"], sampling["top_p"]
    if (
        temperature <= 0
        or not 0 < p <= 1
        or not isinstance(k, int)
        or k < -1
        or sampling.get("repetition_penalty", 1.0) != 1.0
        or sampling.get("frequency_penalty", 0.0) != 0.0
    ):
        raise ValueError("Unsupported behavior sampling transform")
    if sampling["presence_penalty"]:
        first = torch.full((scores.shape[-1],), len(sampled), device=scores.device, dtype=torch.long)
        first.scatter_reduce_(0, sampled, torch.arange(len(sampled), device=scores.device), reduce="amin")
        seen = first.unsqueeze(0) < torch.arange(start, start + len(scores), device=scores.device).unsqueeze(
            1
        )
        scores = scores - sampling["presence_penalty"] * seen
    scores = scores / temperature
    if 0 < k < scores.shape[-1]:
        threshold = scores.topk(k, dim=-1).values[:, -1:]
        scores = scores.masked_fill(scores < threshold, -math.inf)
    if p < 1.0:
        ordered, order = scores.sort(dim=-1)
        discard = ordered.softmax(-1).cumsum(-1) <= 1.0 - p
        discard[:, -1] = False
        scores = torch.empty_like(scores).scatter(1, order, ordered.masked_fill(discard, -math.inf))
    return scores.log_softmax(-1)


def replay_turn(bindings, turn, depth, head_chunk=128):
    ids, old, prefix = turn["sampled_token_ids"], turn["chosen_logprobs"], turn["prompt_token_ids"]
    if (
        not turn.get("replay_ready")
        or not prefix
        or not ids
        or len(ids) != len(old)
        or len(ids) != turn["usage"]["completion_tokens"]
        or len(prefix) != turn["usage"]["prompt_tokens"]
    ):
        raise ParityError("Incomplete behavior likelihoods or conditioning prefix")
    device = next(iter(bindings.pi)).device
    actions = torch.tensor(ids, dtype=torch.long, device=device)
    inputs = torch.tensor([prefix + ids[:-1]], dtype=torch.long, device=device)
    states = bindings.hidden(inputs, depth)[0, len(prefix) - 1 :]
    if len(states) != len(actions):
        raise ValueError("Policy replay trimmed or padded the action positions")
    logps, greedy = [], []
    for start in range(0, len(ids), head_chunk):

        def project(hidden, offset=start):
            dist = sampled_distribution(bindings.head(hidden), actions, offset, turn["sampling"])
            return dist.gather(1, actions[offset : offset + len(hidden), None]).flatten(), dist.argmax(-1)

        block = states[start : start + head_chunk]
        lp, top = (
            checkpoint(project, block, use_reentrant=False) if torch.is_grad_enabled() else project(block)
        )
        logps.append(lp)
        greedy.append(top)
    return torch.cat(logps), torch.cat(greedy)


def read_episode(result_path, *, pool, receipts, renderer_hash):
    path = Path(result_path)
    episode = checked_training_result(path, receipts, pool)
    if not renderer_hash or episode["metadata"]["renderer_hash"] != renderer_hash:
        raise ParityError("Renderer does not match the behavior-policy trace")
    with (path.parent / episode["trajectory"]).open() as f:
        episode["samples"] = [r for line in f if (r := json.loads(line)).get("event") == "turn"]
    if (
        len(episode["samples"]) != episode["turns"]
        or sum(t["usage"]["completion_tokens"] for t in episode["samples"]) != episode["output_tokens"]
        or any(
            t["policy"] != episode["policy"] or t["request"]["model"] != episode["model"]
            for t in episode["samples"]
        )
    ):
        raise ParityError("Trajectory differs from its trial receipt")
    return episode


def _check_groups(groups, policy, arm):
    allowed = {"P0": {1}, "P": {1, 2}, "LP": {2, 3}}[arm]
    if not groups:
        raise ValueError("No rollout groups")
    for group in groups:
        keys = {
            (
                e["task_id"],
                e["image"],
                e["base_commit"],
                e["effort"],
                e["metadata"]["depth"],
                e["policy"],
                e["model"],
                json.dumps(e["budget"], sort_keys=True),
                json.dumps(e["sampling"], sort_keys=True),
            )
            for e in group
        }
        if len(group) < 2 or len(keys) != 1 or len({e["seed"] for e in group}) != len(group):
            raise ValueError(
                "Reward group needs independent replicates of one task, snapshot, depth and effort"
            )
        for e in group:
            if (
                e["policy"] != policy
                or e["metadata"]["depth"] not in allowed
                or not e["samples"]
                or e["classification"] == "transport_error"
                or e["reward"] not in (0, 1)
            ):
                raise ParityError("Stale policy, wrong depth or incomplete collection group")


def train_rlvr_update(
    bindings, groups, optimizer, *, policy, arm="P", step=0, objective="grpo", efficiency_shaping=False
):
    """One on-policy epoch. Calibrate all complete turns on the actual differentiable training path first."""
    if objective not in ("grpo", "gspo"):
        raise ValueError("Unknown policy objective")
    _check_groups(groups, policy, arm)
    bindings.model.train()
    bindings.model.requires_grad_(False)
    joint = arm == "LP" and step > 0
    for p in bindings.pi:
        p.requires_grad_(True)
    for p in bindings.loop:
        p.requires_grad_(joint)
    optimizer.zero_grad(set_to_none=True)
    stats = dict(
        objective=objective,
        arm=arm,
        efficiency_shaping=efficiency_shaping,
        attempts=sum(map(len, groups)),
        solves=sum(e["reward"] for g in groups for e in g),
        groups=len(groups),
        updated=False,
    )
    signals = [(g, relative_advantages(g, efficiency_shaping)) for g in groups]
    mixed = [(g, a) for g, a in signals if bool(a.any())]
    stats["mixed_groups"] = len(mixed)
    if not mixed:
        return stats
    all_new, all_old, all_greedy, all_behavior_greedy = [], [], [], []
    sequence_logratios = {}
    for group in groups:
        for episode in group:
            sequence_deltas = []
            for t in episode["samples"]:
                lp, top = replay_turn(bindings, t, episode["metadata"]["depth"])
                current = lp.detach().cpu().double()
                old = torch.as_tensor(t["chosen_logprobs"], dtype=torch.float64)
                if len(t["greedy_ids"]) != len(old) or any(type(i) is not int for i in t["greedy_ids"]):
                    raise ParityError("Missing pre-parser greedy token IDs")
                all_new.append(current)
                all_old.append(old)
                all_greedy.append(top.detach().cpu())
                all_behavior_greedy.extend(t["greedy_ids"])
                sequence_deltas.append(current - old)
                del lp, top
            sequence_logratios[id(episode)] = float(torch.cat(sequence_deltas).mean())
    stats["parity"] = parity_gate(
        torch.cat(all_new), torch.cat(all_old), torch.cat(all_greedy), all_behavior_greedy
    )
    total_loss = 0.0
    for group, advantages in mixed:
        for episode, adv in zip(group, advantages.tolist()):
            n = sum(len(t["chosen_logprobs"]) for t in episode["samples"])
            weight = 1 / (len(mixed) * len(group))
            if objective == "gspo":
                # dL/d(mean log ratio) weights each turn. Release each full-prefix graph after backward.
                mean_ratio = torch.tensor(
                    sequence_logratios[id(episode)], requires_grad=True, dtype=torch.float64
                )
                loss = clipped_policy_loss(mean_ratio, 0.0, adv, "gspo")
                (slope,) = torch.autograd.grad(loss, mean_ratio)
                total_loss += weight * float(loss.detach())
            for t in episode["samples"]:
                lp, _ = replay_turn(bindings, t, episode["metadata"]["depth"])
                old = lp.new_tensor(t["chosen_logprobs"])
                if objective == "grpo":
                    loss = clipped_policy_loss(lp, old, adv) * len(lp) / n
                    total_loss += weight * float(loss.detach())
                else:
                    loss = lp.sum() * (float(slope) / n)
                (weight * loss).backward()
    params = [*bindings.pi, *(bindings.loop if joint else ())]
    for name, group in [("Pi", bindings.pi), ("loop", bindings.loop if joint else ())]:
        if group and not any(p.grad is not None and torch.count_nonzero(p.grad) for p in group):
            raise FloatingPointError(f"No policy gradient reached {name}")
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    if not math.isfinite(total_loss):
        raise FloatingPointError("Nonfinite grouped policy loss")
    optimizer.step()
    stats.update(updated=True, loss=total_loss, gradient_norm=norm)
    return stats


def _rng_state():
    import numpy as np

    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        numpy=(name, keys.tolist(), pos, has_gauss, cached),
    )


def restore_rng(state):
    import numpy as np

    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype="uint32"), pos, has_gauss, cached))


def save_checkpoint(path, bindings, optim, *, cursor, step, policy, stats, arm):
    """Publish a whole directory by rename. The existence of a snapshot means all files landed."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".snapshot-"))
    try:
        if hasattr(bindings.model, "save_adapters"):
            bindings.model.save_adapters(tmp)
        else:
            ids = {id(p) for p in (*bindings.pi, *bindings.loop)}
            save_file(
                {
                    k: p.detach().cpu().contiguous()
                    for k, p in bindings.model.named_parameters()
                    if id(p) in ids
                },
                tmp / "adapter.safetensors",
            )
        atomic_torch(
            tmp / "trainer.pt",
            dict(
                optimizer=optim.state_dict(),
                rng=_rng_state(),
                cursor=cursor,
                step=step,
                parent_policy=policy,
                arm=arm,
                stats=stats,
                renderer_hash=bindings.renderer_hash,
            ),
        )
        atomic_json(tmp / "stats.json", stats)
        # A concurrent publisher of the same version cannot replace a nonempty directory.
        os.rename(tmp, dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def snapshot_id(path):
    path = Path(path)
    h = hashlib.sha256()
    for f in sorted([*path.glob("*.safetensors"), *path.glob("profile.json")]):
        h.update(f.name.encode() + bytes.fromhex(file_sha(f)))
    if not list(path.glob("*.safetensors")):
        raise ValueError("Serving requires a materialized adapter snapshot")
    return h.hexdigest()


def update_from_disk(
    factory, snapshot, output, batch_path, receipts, protocol=PROTOCOL, *, arm, objective, efficiency_shaping
):
    registered = json.loads(Path(protocol).read_text())
    pool = dict.fromkeys(registered["train_pool"], registered["training_pool_sha256"])
    batch = json.loads(Path(batch_path).read_text())
    policy = snapshot_id(snapshot)
    if batch["policy"] != policy or batch["arm"] != arm:
        raise ParityError("Batch and trainer do not use the same snapshot and arm")
    bindings = factory()
    if hasattr(bindings.model, "load_adapters"):
        bindings.model.load_adapters(snapshot)
    else:
        bindings.model.load_state_dict(load_file(Path(snapshot) / "adapter.safetensors"), strict=False)
    pi_lr = 2e-5 if arm == "LP" else 1e-5
    optimizer = torch.optim.AdamW(
        [{"params": bindings.pi, "lr": pi_lr}, {"params": bindings.loop, "lr": 3e-6}], weight_decay=0
    )
    state_path = Path(snapshot) / "trainer.pt"
    step = 0
    if state_path.exists():
        state = torch.load(state_path, weights_only=True, map_location="cpu")
        if state["arm"] == arm:
            if state["cursor"] != batch["start_cursor"]:
                raise ParityError("Batch task cursor differs from resume checkpoint")
            if (state["stats"]["objective"], state["stats"]["efficiency_shaping"]) != (
                objective,
                efficiency_shaping,
            ):
                raise ValueError("Resume requires the same preregistered objective and reward")
            step = state["step"]
            optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    groups = [
        [read_episode(p, pool=pool, receipts=receipts, renderer_hash=bindings.renderer_hash) for p in g]
        for g in batch["groups"]
    ]
    stats = train_rlvr_update(
        bindings,
        groups,
        optimizer,
        policy=policy,
        arm=arm,
        step=step,
        objective=objective,
        efficiency_shaping=efficiency_shaping,
    )
    save_checkpoint(
        output,
        bindings,
        optimizer,
        cursor=batch["next_cursor"],
        step=step + int(stats["updated"]),
        policy=policy,
        stats=stats,
        arm=arm,
    )
    return stats


@contextmanager
def command_server(command, endpoint, model, log, *, startup_seconds=600):
    """Run vLLM as the foreground process of an isolated process group for this snapshot/depth."""
    with Path(log).open("ab") as out:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            until = time.monotonic() + startup_seconds
            while proc.poll() is None and time.monotonic() < until:
                try:
                    with request.urlopen(endpoint.rstrip("/") + "/models", timeout=2) as r:
                        if model in {entry["id"] for entry in json.load(r)["data"]}:
                            break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"Serving snapshot failed its model identity check, see {log}")
            yield
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
            # The frontend can exit before a worker. Finish the group before creating the trainer.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def collect_batch(
    snapshot,
    output,
    tasks,
    *,
    cursor,
    arm,
    renderer_hash,
    server_command,
    endpoint,
    group_size=4,
    groups_per_update=2,
    workers=2,
    effort="off",
    token_cap=8192,
    seed=1,
    max_replacements=2,
    protocol=PROTOCOL,
):
    if not tasks or group_size < 2 or workers not in (2, 3) or groups_per_update < 1 or token_cap < 1:
        raise ValueError("Collection needs qualified tasks, positive caps, and 2 or 3 CPU workers")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    policy = snapshot_id(snapshot)
    depths = {"P0": (1,), "P": (1, 2), "LP": (2, 3)}[arm]
    groups, failures, start_cursor = [], [], cursor
    auditor = TrainingTraceAudit(protocol=protocol)
    for group_idx in range(groups_per_update):
        depth = depths[(start_cursor + group_idx) % len(depths)]
        model = f"pi-{policy}-t{depth}"
        mapping = dict(
            checkpoint=str(Path(snapshot).resolve()), depth=depth, policy=policy, model=model, arm=arm
        )
        command = [arg.format(**mapping) for arg in server_command]
        with command_server(command, endpoint, model, output / f"serving-{group_idx}.log"):
            harness = PiDeepSWEHarness(endpoint, model)
            for attempt in range(max_replacements + 1):
                row = tasks[cursor % len(tasks)]
                cursor += 1
                with tempfile.TemporaryDirectory(prefix="pi-train-grader-") as private:
                    task_dir = materialize_external(row["instance_id"], Path(private) / row["instance_id"])
                    spec = TaskSpec.load(task_dir, base_commit=row["base_commit"])
                    if spec.deep or spec.image != row["image_name"]:
                        raise ValueError("Unexpected training environment")

                    def trial(replicate):
                        dest = output / f"group-{group_idx}-try-{attempt}" / str(replicate)
                        rng_seed = (
                            int.from_bytes(
                                hashlib.sha256(f"{seed}|{cursor}|{replicate}".encode()).digest()[:4], "big"
                            )
                            % 2**31
                        )
                        try:
                            result = harness.run(
                                spec,
                                dest,
                                effort=effort,
                                budget=EpisodeBudget(
                                    max_episode_tokens=token_cap,
                                    max_output_tokens_per_call=min(8192, token_cap),
                                ),
                                sampling={
                                    "temperature": 1.0,
                                    "top_k": -1,
                                    "top_p": 1.0,
                                    "presence_penalty": 0.0,
                                },
                                seed=rng_seed,
                                policy=policy,
                                metadata={"depth": depth, "renderer_hash": renderer_hash},
                            )
                        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                            result = dict(
                                task_id=spec.task_id,
                                policy=policy,
                                turns=0,
                                output_tokens=0,
                                classification="transport_error",
                                detail=str(exc),
                                seed=rng_seed,
                                reward=None,
                            )
                            atomic_json(dest / "result.json", result)
                        return result, str(dest / "result.json")

                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        results = list(pool.map(trial, range(group_size)))
                if all(
                    r["turns"] and r["output_tokens"] and r["classification"] != "transport_error"
                    for r, _ in results
                ):
                    audits = [auditor.screen(path) for _, path in results]
                    if all(a["admitted"] for a in audits):
                        groups.append([path for _, path in results])
                        break
                failures.append([path for _, path in results])
            else:
                raise RuntimeError("No complete group after infrastructure replacements")
    manifest = dict(
        policy=policy,
        arm=arm,
        start_cursor=start_cursor,
        next_cursor=cursor,
        groups=groups,
        discarded_infrastructure_groups=failures,
        renderer_hash=renderer_hash,
    )
    atomic_json(output / "batch.json", manifest)
    return output / "batch.json"


def main():
    import sys

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--objective", choices=("grpo", "gspo"), default="grpo")
    p.add_argument("--efficiency-shaping", action="store_true")
    p.add_argument("--arm", choices=("P0", "P", "LP"), default="P0")
    p.add_argument("--factory", help="Optional module:function returning ReplayBindings on the training GPU")
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    p.add_argument("--receipts", type=Path, required=True)
    p.add_argument(
        "--snapshot",
        type=Path,
        required=True,
        help="Frozen adapter directory from Stage 1 or a previous update",
    )
    p.add_argument("--device", default="cuda")
    commands = p.add_subparsers(dest="operation", required=True)
    update = commands.add_parser("update")
    update.add_argument("--batch", type=Path, required=True)
    update.add_argument("--output", type=Path, required=True)
    run = commands.add_parser(
        "run", help="Alternate a foreground serving process and a fresh trainer subprocess"
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--server-command-json",
        required=True,
        help="Foreground argv with {model}, {depth}, {checkpoint}, {arm}, {policy} fields",
    )
    run.add_argument(
        "--drain-command-json", help="Optional GPU-host command which waits for server VRAM release"
    )
    run.add_argument(
        "--trainer-command-json",
        help="Optional remote command prefix for the update CLI on a shared filesystem",
    )
    run.add_argument("--endpoint", required=True, help="Loopback /v1 endpoint, normally the SSH tunnel")
    run.add_argument("--parquet-dir", type=Path)
    run.add_argument("--updates", type=int, required=True)
    run.add_argument("--workers", type=int, choices=(2, 3), default=2)
    run.add_argument("--token-cap", type=int, default=8192)
    run.add_argument("--renderer-hash", required=True)
    run.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="off")
    args = p.parse_args()
    if args.operation == "update":

        def factory():
            if args.factory:
                return load_factory(args.factory)()
            profile = json.loads((args.snapshot / "profile.json").read_text())
            model_id = profile.get("quantized_checkpoint") or profile["base_model"]
            revision = (
                profile.get("quantized_checkpoint_revision")
                if profile.get("quantized_checkpoint")
                else profile["base_revision"]
            ) or profile["base_revision"]
            return bind_replay(
                load_wrapper(
                    model_id, revision, profile["renderer_hash"], args.device
                )
            )

        stats = update_from_disk(
            factory,
            args.snapshot,
            args.output,
            args.batch,
            args.receipts,
            args.protocol,
            arm=args.arm,
            objective=args.objective,
            efficiency_shaping=args.efficiency_shaping,
        )
        print(json.dumps(stats))
        return
    if args.updates < 1:
        p.error("--updates must be positive")
    tasks = list(training_records(args.receipts, protocol=args.protocol, parquet_dir=args.parquet_dir))
    snapshot = args.snapshot.resolve()
    cursor = 0
    if (snapshot / "trainer.pt").is_file():
        state = torch.load(snapshot / "trainer.pt", map_location="cpu", weights_only=True)
        if state["arm"] == args.arm:
            cursor = state["cursor"]
    completed, stalled, block = 0, 0, 0
    while completed < args.updates:
        dest = args.output.resolve() / f"block-{block:04d}"
        next_snapshot = dest / "snapshot"
        batch = dest / "rollouts/batch.json"
        if not batch.is_file():
            if next_snapshot.exists():
                raise RuntimeError("Published snapshot is missing its source rollout manifest")
            partial = dest / "rollouts"
            if partial.exists():
                os.rename(partial, dest / f"interrupted-rollouts-{time.time_ns()}")
            batch = collect_batch(
                snapshot,
                partial,
                tasks,
                cursor=cursor,
                arm=args.arm,
                renderer_hash=args.renderer_hash,
                server_command=json.loads(args.server_command_json),
                endpoint=args.endpoint,
                workers=args.workers,
                effort=args.effort,
                token_cap=args.token_cap,
                protocol=args.protocol,
            )
        recorded = json.loads(batch.read_text())
        if (
            recorded["policy"] != snapshot_id(snapshot)
            or recorded["start_cursor"] != cursor
            or recorded["arm"] != args.arm
        ):
            raise ParityError("Existing batch belongs to another snapshot, arm or task cursor")
        if not next_snapshot.exists():
            if args.drain_command_json:
                subprocess.run(json.loads(args.drain_command_json), check=True, timeout=300)
            command = (
                json.loads(args.trainer_command_json)
                if args.trainer_command_json
                else [sys.executable, "-m", "qwen4_looped_pi.training_rlvr"]
            )
            command += [
                "--snapshot",
                str(snapshot),
                "--protocol",
                str(args.protocol.resolve()),
                "--device",
                args.device,
                "--receipts",
                str(args.receipts.resolve()),
                "--arm",
                args.arm,
                "--objective",
                args.objective,
            ]
            if args.factory:
                command += ["--factory", args.factory]
            if args.efficiency_shaping:
                command += ["--efficiency-shaping"]
            subprocess.run(
                command + ["update", "--batch", str(batch), "--output", str(next_snapshot)], check=True
            )
        stats = json.loads((next_snapshot / "stats.json").read_text())
        if (stats["arm"], stats["objective"], stats["efficiency_shaping"]) != (
            args.arm,
            args.objective,
            args.efficiency_shaping,
        ):
            raise ValueError("Existing checkpoint uses a different training arm")
        completed += int(stats["updated"])
        stalled = 0 if stats["updated"] else stalled + 1
        snapshot, cursor, block = next_snapshot, json.loads(batch.read_text())["next_cursor"], block + 1
        print(json.dumps(dict(snapshot=str(snapshot), updates=completed, **stats)), flush=True)
        if stalled >= 2:
            raise RuntimeError("Two consecutive blocks produced no policy update")


if __name__ == "__main__":
    main()
