"""Fresh Pi rollouts and one grouped policy update per snapshot, alternating serving and training."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib import request

import torch
import torch.nn.functional as F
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
    hidden_with_exits: Callable | None = None
    coda_from_exit: Callable | None = None


def bind_replay(wrapper):
    def hidden(ids, depth):
        return wrapper(
            input_ids=ids,
            num_passes=depth,
            pi_enabled=True,
            loop_cd_omega=0.0,
            anchor_dropout=0.0,
            use_cache=False,
            return_logits=False,
        ).last_hidden_state

    def hidden_with_exits(ids, depth):
        out = wrapper(
            input_ids=ids,
            num_passes=depth,
            pi_enabled=True,
            loop_cd_omega=0.0,
            anchor_dropout=0.0,
            use_cache=False,
            return_logits=False,
            return_core_exits=True,
        )
        return out.last_hidden_state, out.core_exits

    def coda_from_exit(core_exit, ids):
        return wrapper.run_coda_from_exit(core_exit.detach(), pi_enabled=True, apply_coda_lora=False)

    return ReplayBindings(
        wrapper,
        hidden,
        wrapper.lm_head,
        tuple(wrapper.pi.parameters()),
        tuple(wrapper.loop.parameters()),
        wrapper.renderer_hash,
        hidden_with_exits=hidden_with_exits if hasattr(wrapper, "run_coda_from_exit") else None,
        coda_from_exit=coda_from_exit if hasattr(wrapper, "run_coda_from_exit") else None,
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
    if not torch.isfinite(error).all() or mean > 0.10 or p95 > 0.25 or agreement < 0.92:
        raise ParityError(f"Likelihood parity failed: mean={mean:.6f}, p95={p95:.6f}, greedy={agreement:.6f}")
    return dict(tokens=current.numel(), mean_abs_nats=mean, p95_abs_nats=p95, greedy_agreement=agreement)


def _peak_context_tokens(episode):
    if episode.get("peak_context_tokens") is not None:
        return int(episode["peak_context_tokens"])
    samples = episode.get("samples") or []
    if not samples:
        return 0
    return max(
        int(t["usage"]["prompt_tokens"])
        if isinstance(t.get("usage"), dict) and t["usage"].get("prompt_tokens") is not None
        else len(t.get("prompt_token_ids") or ())
        for t in samples
    )


_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

_CD_PREFIX_RE = re.compile(r"^\s*cd\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s*(?:&&|;)\s*")
_TAIL_PIPE_RE = re.compile(r"\s*\|\s*(?:head|tail|wc|sort|uniq)\b.*$")
_SED_RANGE_RE = re.compile(r"\b\d+(?:,\d+)?p\b")
_NUM_ARG_RE = re.compile(r"(?<=[\s,:=-])\d+(?=\b)")
_PATH_TOKEN_RE = re.compile(
    r"(?:^|(?<=[\s'\"=]))(?:"
    r"\.{0,2}/[^\s'\"|;&)]+"
    r"|[^\s'\"|;&)]+/[^\s'\"|;&)]*"
    r"|[A-Za-z0-9_.*-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs|rs|go|c|cc|cpp|h|hpp|java|kt|rb|php|cs|swift|sh|json|ya?ml|toml|xml|md|txt|sql|css|scss|html|cfg|ini)(?=$|[\s'\"|;&)])"
    r")"
)
_VERIFY_CMD_RE = re.compile(
    r"(?i)(?:^|&&|\|\||;|\||\(|\n)\s*"
    r"(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|\"[^\"]*\"|\S+)\s+)*"
    r"(?:(?:env|time|nice|xvfb-run|npx|poetry\s+run|uv\s+run|pipenv\s+run|bundle\s+exec)\s+"
    r"|timeout\s+(?:-[^\s]+\s+)*\S+\s+)*"
    r"(?:[^\s;&|()\"']*/)?(?:"
    r"pytest|py\.test"
    r"|cargo(?:\s+(?:test|check|build|clippy|nextest))?"
    r"|go\s+(?:test|build|vet)"
    r"|(?:npm|yarn|pnpm|bun)\s+(?:test|run\s+(?:test|build|check|lint|typecheck|tsc))"
    r"|vitest|jest|mocha|tsc|ava|tap|uvu|playwright"
    r"|python(?:3(?:\.\d+)?)?\s+-m\s+(?:pytest|unittest|mypy|py_compile)"
    r"|make\s+(?:test|check|build|lint)"
    r"|tox|nox|ctest|ninja|rspec|phpunit|mix\s+test|deno\s+test"
    r"|mvn\s+(?:test|compile|verify)|gradlew?\s+(?:test|check|build)|dotnet\s+(?:test|build)"
    r")(?=$|[\s;&|()\"'])"
)


def _extract_bash_command(args) -> str:
    if isinstance(args, dict):
        return str(args.get("command", ""))
    if isinstance(args, str):
        s = args.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and "command" in obj:
                    return str(obj["command"])
            except Exception:
                pass
        return s
    return str(args)


def normalize_bash_prefix(command: str) -> str:
    """Normalize a bash command into a <=40-char skeleton prefix for near-duplicate loop detection."""
    cmd = str(command or "").strip()
    if not cmd:
        return ""
    while True:
        m = _CD_PREFIX_RE.match(cmd)
        if not m:
            break
        cmd = cmd[m.end() :]
    primary = re.split(r"\s*;\s*", cmd, maxsplit=1)[0]
    primary = _TAIL_PIPE_RE.sub("", primary)
    primary = re.sub(r"\s*2>&1\b", "", primary)
    primary = _SED_RANGE_RE.sub("<L>p", primary)
    primary = _NUM_ARG_RE.sub("<N>", primary)
    primary = _PATH_TOKEN_RE.sub("<PATH>", primary)
    compact = re.sub(r"\s+", "", primary)
    compact = re.sub(r"(?:<PATH>)+", "<PATH>", compact)
    return compact[:40]


def is_verify_bash_command(command: str) -> bool:
    """Return True if a bash command invokes a build, typecheck, lint, or test verifier."""
    return bool(_VERIFY_CMD_RE.search(str(command or "")))


def episode_behavior_metrics(episode):
    """Extract behavioral progress stats (patch_bytes, edits, nf_txt_ratio, dup_bash_ratio,
    prefix_dup_bash_ratio, verified_after_edit).
    """
    samples = episode.get("samples") or []
    edits = episode.get("edits")
    if edits is None:
        edits = 0
        for turn in samples:
            for tc in turn.get("tool_calls") or ():
                fn = (tc.get("function") or {}).get("name")
                if fn in ("edit", "write"):
                    edits += 1
    patch_bytes = episode.get("patch_bytes")
    if patch_bytes is None:
        if isinstance(episode.get("patch"), str):
            patch_bytes = len(episode["patch"].encode("utf-8"))
        else:
            psha = episode.get("patch_sha256") or ""
            patch_bytes = 1 if (psha and psha != _EMPTY_SHA256) else 0

    nf_txt_ratio = episode.get("nf_txt_ratio")
    if nf_txt_ratio is None:
        nf_total = 0
        nf_with_txt = 0
        for idx, turn in enumerate(samples):
            if idx < len(samples) - 1 and (turn.get("tool_calls") or ()):
                nf_total += 1
                if (turn.get("text") or "").strip():
                    nf_with_txt += 1
        nf_txt_ratio = (nf_with_txt / nf_total) if nf_total > 0 else 1.0

    dup_bash_ratio = episode.get("dup_bash_ratio")
    prefix_dup_bash_ratio = episode.get("prefix_dup_bash_ratio")
    verified_after_edit = episode.get("verified_after_edit")
    if dup_bash_ratio is None or prefix_dup_bash_ratio is None or verified_after_edit is None:
        seen_bash = set()
        seen_prefix = set()
        total_bash = 0
        dup_bash = 0
        prefix_dup_bash = 0
        saw_edit = False
        saw_verify_after_edit = False
        for turn in samples:
            for tc in turn.get("tool_calls") or ():
                fn = (tc.get("function") or {}).get("name")
                if fn in ("edit", "write"):
                    saw_edit = True
                    # Re-running a build/test verifier after a new edit is healthy iteration, not spinning.
                    seen_prefix = {k for k in seen_prefix if not k.startswith("VERIFY:")}
                elif fn == "bash":
                    total_bash += 1
                    args = (tc.get("function") or {}).get("arguments", "")
                    key = " ".join(str(args).split())
                    if key in seen_bash:
                        dup_bash += 1
                    seen_bash.add(key)

                    cmd = _extract_bash_command(args)
                    is_verify = is_verify_bash_command(cmd)
                    if saw_edit and is_verify:
                        saw_verify_after_edit = True
                    pkey = normalize_bash_prefix(cmd)
                    if pkey:
                        tagged_pkey = f"VERIFY:{pkey}" if is_verify else pkey
                        if tagged_pkey in seen_prefix:
                            prefix_dup_bash += 1
                        seen_prefix.add(tagged_pkey)
        if dup_bash_ratio is None:
            dup_bash_ratio = (dup_bash / total_bash) if total_bash > 0 else 0.0
        if prefix_dup_bash_ratio is None:
            prefix_dup_bash_ratio = (prefix_dup_bash / total_bash) if total_bash > 0 else 0.0
        if verified_after_edit is None:
            verified_after_edit = saw_verify_after_edit

    return {
        "patch_bytes": int(patch_bytes),
        "edits": int(edits),
        "nf_txt_ratio": float(nf_txt_ratio),
        "dup_bash_ratio": float(dup_bash_ratio),
        "prefix_dup_bash_ratio": float(prefix_dup_bash_ratio),
        "verified_after_edit": bool(verified_after_edit),
    }


def shaped_reward(episode, efficiency_shaping=False, *, behavioral_shaping=False, v42b_shaping=False):
    """Reward shaping.

    - `v42b_shaping=True` (v4.2b-Pi): `out_pen=0.0`, prefix-dup bash penalty, edit-then-verify
      (+0.03), and solved-only op-efficiency (+0.05 * max(0, 1 - ops / max_ops)), strictly
      bounded inside `[-0.14, +0.10]` so binary verifier reward `R in {0, 1}` always dominates.
    - `behavioral_shaping=True` (v4.2-Pi): `out_pen=0.0`, bounded progress/anti-silence/anti-dup
      shaping strictly inside `[-0.12, +0.08]` so binary verifier reward `R in {0, 1}` dominates.
    - `efficiency_shaping=True` (v1): strictly verifier-gated efficiency bonus (0.0 when reward == 0).
    """
    s = episode["reward"]
    if type(s) not in (int, float) or s not in (0, 1):
        raise ValueError("Verifier rewards must be binary")
    if v42b_shaping:
        m = episode_behavior_metrics(episode)
        budget = episode.get("budget") or {}
        max_ops = float(
            budget.get("max_primitive_ops")
            or budget.get("max_ops")
            or budget.get("max_turns")
            or 56
        )
        ops = float(episode.get("primitive_ops", episode.get("turns", 0)))
        op_eff = (0.05 * max(0.0, min(1.0, 1.0 - ops / max(1.0, max_ops)))) if s == 1 else 0.0
        eff_dup = max(m["dup_bash_ratio"], m["prefix_dup_bash_ratio"])
        r_shape = (
            (0.02 if (m["patch_bytes"] > 0 and m["edits"] >= 1) else 0.0)
            + (0.03 if (m["edits"] >= 1 and m["verified_after_edit"]) else 0.0)
            + op_eff
            - (0.06 if (m["nf_txt_ratio"] < 0.20 and m["edits"] == 0) else 0.0)
            - 0.08 * min(1.0, 3.0 * eff_dup)
        )
        r_shape = max(-0.14, min(0.10, r_shape))
        return float(s) + r_shape
    if behavioral_shaping:
        m = episode_behavior_metrics(episode)
        r_shape = (
            (0.05 if (m["patch_bytes"] > 0 and m["edits"] >= 1) else 0.0)
            - (0.06 if (m["nf_txt_ratio"] < 0.20 and m["edits"] == 0) else 0.0)
            - 0.06 * min(1.0, 3.0 * m["dup_bash_ratio"])
        )
        r_shape = max(-0.12, min(0.08, r_shape))
        return float(s) + r_shape
    if not efficiency_shaping or s == 0:
        return float(s)
    cap = episode["budget"]["max_episode_tokens"]
    if not cap:
        raise ValueError("Efficiency shaping requires a predeclared finite generation cap")
    ops = episode["primitive_ops"]
    out_tok = episode["output_tokens"]
    peak_ctx = _peak_context_tokens(episode)
    ops_bonus = 0.12 * max(0.0, min(1.0, 1.0 - ops / 40.0))
    out_pen = 0.02 * min(1.0, out_tok / cap)
    ctx_pen = 0.08 * min(1.0, max(0.0, peak_ctx - 20000.0) / 45536.0)
    return float(s) * (1.0 + ops_bonus - out_pen - ctx_pen)


def relative_advantages(episodes, efficiency_shaping=False, *, behavioral_shaping=False, v42b_shaping=False):
    successes = [e["reward"] for e in episodes]
    if any(type(s) not in (int, float) or s not in (0, 1) for s in successes):
        raise ValueError("Verifier rewards must be binary")
    n = len(episodes)
    n_solved = sum(1 for s in successes if s == 1)
    if behavioral_shaping or v42b_shaping:
        rewards = torch.tensor(
            [
                shaped_reward(e, False, behavioral_shaping=behavioral_shaping, v42b_shaping=v42b_shaping)
                for e in episodes
            ],
            dtype=torch.float64,
        )
        centered = rewards - rewards.mean()
        if float(centered.abs().max()) == 0.0:
            return torch.zeros(n, dtype=torch.float64)
        if n_solved == 0:
            # Shaping-only 0/k contrast; caller scales this group by 0.25x relative to solve groups.
            denom = max(float(rewards.std(unbiased=False)), 0.08)
            return (centered / denom).clamp(-1.0, 1.0)
        if n_solved == n:
            # Dr. GRPO fixed-denom clamping prevents all-solved over-compression shocks.
            return (centered / 0.50).clamp(-0.25, 0.25)
        denom = max(float(rewards.std(unbiased=False)), 0.25)
        return centered / denom
    if n_solved == 0:
        return torch.zeros(n, dtype=torch.float64)
    if not efficiency_shaping:
        if n_solved == n:
            return torch.zeros(n, dtype=torch.float64)
        rewards = torch.tensor(successes, dtype=torch.float64)
        return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)
    rewards = torch.tensor([shaped_reward(e, True) for e in episodes], dtype=torch.float64)
    centered = rewards - rewards.mean()
    if n_solved == n:
        if float(centered.abs().max()) == 0.0:
            return torch.zeros_like(rewards)
        # Dr. GRPO gentle efficiency advantage on all-solved groups: fixed denom=0.50, |A| <= 0.25.
        return (centered / 0.50).clamp(-0.25, 0.25)
    # Mixed group: floor-clamped std prevents tiny-std gradient blowup while preserving dominance.
    denom = max(float(rewards.std(unbiased=False)), 0.25)
    return centered / denom


def clipped_policy_loss(
    new,
    old,
    advantage,
    objective="grpo",
    *,
    clip_low=None,
    clip_high=None,
    return_stats=False,
):
    log_ratio = new - old
    if objective == "gspo":
        log_ratio = log_ratio.mean()
        lo = 0.85 if clip_low is None else float(clip_low)
        hi = 1.15 if clip_high is None else float(clip_high)
    elif objective == "grpo":
        lo = 0.8 if clip_low is None else float(clip_low)
        hi = 1.2 if clip_high is None else float(clip_high)
    else:
        raise ValueError("Unknown policy objective")
    if not (0.0 < lo <= 1.0 <= hi):
        raise ValueError(f"Invalid clip bounds [{lo}, {hi}]")
    ratio = log_ratio.exp()
    unclipped = ratio * advantage
    clipped = ratio.clamp(lo, hi) * advantage
    loss = -torch.minimum(unclipped, clipped).mean()
    if not return_stats:
        return loss
    is_clipped = ((advantage > 0) & (ratio > hi)) | ((advantage < 0) & (ratio < lo))
    return loss, dict(clip_fraction=float(is_clipped.detach().float().mean()), mean_ratio=float(ratio.detach().mean()))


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


def _validate_turn(turn):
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
    return ids, old, prefix


def coalesce_prefix_chains(turns):
    """Partition replayable turns into minimal contiguous prefix chains.

    Turn k+1 extends the current chain iff turn[k].prompt_token_ids + turn[k].sampled_token_ids
    is a bit-exact prefix of turn[k+1].prompt_token_ids.
    """
    if not turns:
        return []
    chains = []
    current = []
    prev_full = None
    for turn in turns:
        ids, _, prefix = _validate_turn(turn)
        if prev_full is not None and len(prefix) >= len(prev_full) and prefix[: len(prev_full)] == prev_full:
            current.append(turn)
        else:
            if current:
                chains.append(current)
            current = [turn]
        prev_full = prefix + ids
    if current:
        chains.append(current)
    return chains


def chain_input_ids(chain):
    """Exact token prefix fed to the causal backbone for a coalesced chain."""
    if not chain:
        raise ValueError("Prefix chain must be nonempty")
    last = chain[-1]
    return last["prompt_token_ids"] + last["sampled_token_ids"][:-1]


def _ids_key(ids):
    if isinstance(ids, torch.Tensor):
        flat = ids.detach().cpu().reshape(-1).to(torch.int64).contiguous()
        raw = flat.numpy().tobytes()
    else:
        raw = torch.tensor(ids, dtype=torch.int64).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def extract_chain_anchors(wrapper, groups, *, anchor_dir=None, anchor_dtype=None):
    """Extract frozen Prelude anchors once per unique coalesced chain under no_grad."""
    anchor_map = {}
    device = next(wrapper.text_model.layers[0].parameters()).device
    if anchor_dir is not None:
        Path(anchor_dir).mkdir(parents=True, exist_ok=True)
    was_training = wrapper.training
    wrapper.eval()
    try:
        with torch.no_grad():
            for group in groups:
                for episode in group:
                    for chain in coalesce_prefix_chains(episode["samples"]):
                        ids = chain_input_ids(chain)
                        key = _ids_key(ids)
                        if key in anchor_map:
                            continue
                        ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)
                        anchors = wrapper.extract_prelude_anchors(ids_tensor)
                        hidden = anchors.hidden_states.detach().cpu()
                        if anchor_dtype is not None:
                            hidden = hidden.to(dtype=anchor_dtype)
                        hidden = hidden.contiguous()
                        if anchor_dir is not None:
                            path = Path(anchor_dir) / f"{key}.pt"
                            atomic_torch(path, hidden)
                            anchor_map[key] = path
                        else:
                            anchor_map[key] = hidden
                        del anchors, ids_tensor
    finally:
        wrapper.train(was_training)
    return anchor_map


def unload_prelude(wrapper):
    """Free frozen Prelude layers (0..core_start-1) and embed_tokens after anchor extraction."""
    text = wrapper.text_model
    core_start = wrapper.loop_config.core_start
    text.embed_tokens = None
    for i in range(core_start):
        text.layers[i] = None
    wrapper._anchor_trimmed = True


def bind_anchor_replay(wrapper, anchor_map):
    """Bind RLVR replay to pre-extracted Prelude anchors via wrapper.forward_from_anchors."""

    def _load_anchor(ids):
        key = _ids_key(ids)
        if key not in anchor_map:
            raise KeyError(f"Missing precomputed Prelude anchor for sequence key {key}")
        entry = anchor_map[key]
        anchor = torch.load(entry, map_location="cpu", weights_only=True) if isinstance(entry, Path) else entry
        pi_params = list(wrapper.pi.parameters())
        device = pi_params[0].device if pi_params else next(wrapper.parameters()).device
        dtype = wrapper.lm_head.weight.dtype
        return anchor.to(device=device, dtype=dtype)

    def hidden(ids, depth):
        return wrapper.forward_from_anchors(
            _load_anchor(ids),
            num_passes=depth,
            pi_enabled=True,
            loop_cd_omega=0.0,
            anchor_dropout=0.0,
            use_cache=False,
            return_logits=False,
        ).last_hidden_state

    def hidden_with_exits(ids, depth):
        out = wrapper.forward_from_anchors(
            _load_anchor(ids),
            num_passes=depth,
            pi_enabled=True,
            loop_cd_omega=0.0,
            anchor_dropout=0.0,
            use_cache=False,
            return_logits=False,
            return_core_exits=True,
        )
        return out.last_hidden_state, out.core_exits

    def coda_from_exit(core_exit, ids):
        return wrapper.run_coda_from_exit(core_exit.detach(), pi_enabled=True, apply_coda_lora=False)

    return ReplayBindings(
        wrapper,
        hidden,
        wrapper.lm_head,
        tuple(wrapper.pi.parameters()),
        tuple(wrapper.loop.parameters()),
        wrapper.renderer_hash,
        hidden_with_exits=hidden_with_exits if hasattr(wrapper, "run_coda_from_exit") else None,
        coda_from_exit=coda_from_exit if hasattr(wrapper, "run_coda_from_exit") else None,
    )


def _project_turn_states(bindings, turn_states, turn, head_chunk=128):
    ids = turn["sampled_token_ids"]
    device = turn_states.device
    actions = torch.tensor(ids, dtype=torch.long, device=device)
    if len(turn_states) != len(actions):
        raise ValueError("Policy replay trimmed or padded the action positions")
    logps, greedy = [], []
    for start in range(0, len(ids), head_chunk):

        def project(hidden, offset=start):
            dist = sampled_distribution(bindings.head(hidden), actions, offset, turn["sampling"])
            return dist.gather(1, actions[offset : offset + len(hidden), None]).flatten(), dist.argmax(-1)

        block = turn_states[start : start + head_chunk]
        lp, top = (
            checkpoint(project, block, use_reentrant=False) if torch.is_grad_enabled() else project(block)
        )
        logps.append(lp)
        greedy.append(top)
    return torch.cat(logps), torch.cat(greedy)


def replay_chain(bindings, chain, depth, head_chunk=128):
    """Run one causal forward over a coalesced prefix chain and slice hidden states per turn."""
    if not chain:
        raise ValueError("Prefix chain must be nonempty")
    prev_full = None
    for turn in chain:
        ids, _, prefix = _validate_turn(turn)
        if prev_full is not None and (len(prefix) < len(prev_full) or prefix[: len(prev_full)] != prev_full):
            raise ValueError("Turns do not form a contiguous prefix chain")
        prev_full = prefix + ids
    device = next(iter(bindings.pi)).device if bindings.pi else next(iter(bindings.loop)).device
    full_inputs = chain_input_ids(chain)
    inputs = torch.tensor([full_inputs], dtype=torch.long, device=device)
    states = bindings.hidden(inputs, depth)[0]
    if len(states) != len(full_inputs):
        raise ValueError("Policy replay trimmed or padded the chain hidden states")
    results = []
    for turn in chain:
        p_len = len(turn["prompt_token_ids"])
        c_len = len(turn["sampled_token_ids"])
        turn_states = states[p_len - 1 : p_len - 1 + c_len]
        results.append(_project_turn_states(bindings, turn_states, turn, head_chunk=head_chunk))
    return results


def replay_chain_with_t2_baseline(bindings, chain, depth, head_chunk=128):
    """Run one `T=3` chain forward and compute free-Coda `s_2.detach()` baseline NLL under `no_grad`.

    Zero extra Core passes and zero extra activation checkpoints.
    """
    if not chain:
        raise ValueError("Prefix chain must be nonempty")
    prev_full = None
    for turn in chain:
        ids, _, prefix = _validate_turn(turn)
        if prev_full is not None and (len(prefix) < len(prev_full) or prefix[: len(prev_full)] != prev_full):
            raise ValueError("Turns do not form a contiguous prefix chain")
        prev_full = prefix + ids
    device = next(iter(bindings.pi)).device if bindings.pi else next(iter(bindings.loop)).device
    full_inputs = chain_input_ids(chain)
    inputs = torch.tensor([full_inputs], dtype=torch.long, device=device)
    states_b, core_exits = bindings.hidden_with_exits(inputs, depth)
    states = states_b[0]
    if len(states) != len(full_inputs):
        raise ValueError("Policy replay trimmed or padded the chain hidden states")

    t2_mean_nll = None
    if depth >= 3 and core_exits is not None and len(core_exits) >= 2 and bindings.coda_from_exit is not None:
        with torch.no_grad():
            h_t2 = bindings.coda_from_exit(core_exits[1].detach(), inputs)[0]
            t2_lps = []
            for turn in chain:
                p_len = len(turn["prompt_token_ids"])
                c_len = len(turn["sampled_token_ids"])
                t2_turn = h_t2[p_len - 1 : p_len - 1 + c_len]
                lp2, _ = _project_turn_states(bindings, t2_turn, turn, head_chunk=head_chunk)
                t2_lps.append(lp2.detach().float())
            t2_mean_nll = float((-torch.cat(t2_lps).mean()).item())
            del h_t2, t2_lps

    results = []
    for turn in chain:
        p_len = len(turn["prompt_token_ids"])
        c_len = len(turn["sampled_token_ids"])
        turn_states = states[p_len - 1 : p_len - 1 + c_len]
        results.append(_project_turn_states(bindings, turn_states, turn, head_chunk=head_chunk))
    return results, t2_mean_nll


def replay_turn(bindings, turn, depth, head_chunk=128):
    ids, _, prefix = _validate_turn(turn)
    device = next(iter(bindings.pi)).device
    inputs = torch.tensor([prefix + ids[:-1]], dtype=torch.long, device=device)
    states = bindings.hidden(inputs, depth)[0, len(prefix) - 1 :]
    return _project_turn_states(bindings, states, turn, head_chunk=head_chunk)


@torch.no_grad()
def compute_reference_logprobs(wrapper, bindings, groups, *, ref_snapshot=None, head_chunk=128):
    """Compute reference chain log-probabilities with zero extra VRAM via CPU adapter swap."""
    saved = None
    was_training = wrapper.training
    if ref_snapshot is not None:
        saved = {k: v.detach().cpu().clone() for k, v in wrapper._adapter_tensors().items()}
        ref_path = Path(ref_snapshot)
        named = ref_path / "adapter_model.safetensors"
        if named.exists() and not (ref_path / "adapter.safetensors").exists() and not (ref_path / "pi_adapter.safetensors").exists():
            wrapper.load_adapters(named)
        else:
            wrapper.load_adapters(ref_path)
    wrapper.eval()
    ref_map = {}
    try:
        for gi, group in enumerate(groups):
            for ei, episode in enumerate(group):
                depth = episode["metadata"]["depth"]
                for ci, chain in enumerate(coalesce_prefix_chains(episode["samples"])):
                    outs = replay_chain(bindings, chain, depth, head_chunk=head_chunk)
                    ref_map[(gi, ei, ci)] = torch.cat([lp.detach().cpu().float() for lp, _ in outs])
    finally:
        if saved is not None:
            target = wrapper._adapter_tensors()
            for k, v in saved.items():
                target[k].copy_(v.to(device=target[k].device, dtype=target[k].dtype))
            wrapper._cache_owner = object()
            wrapper._zero_versions.clear()
        wrapper.train(was_training)
    return ref_map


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


def _kl_penalty_k3(lp, ref_lp):
    """Clipped non-negative Schulman k3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1.

    Clamping log_ratio to [-2.5, 2.5] (exp(2.5) ~= 12.18) preserves exact k3 behavior across normal
    RL drift while preventing single rare-token log-prob shifts from triggering exp(20) gradient spikes.
    """
    log_ratio = (ref_lp.to(device=lp.device, dtype=lp.dtype) - lp).clamp(-2.5, 2.5)
    return (log_ratio.exp() - log_ratio - 1.0).mean()


def _resolve_group_weights(groups, explicit_weights, *, use_behavioral, shaping_only_group_weight):
    if explicit_weights is not None:
        if len(explicit_weights) != len(groups):
            raise ValueError(
                f"group_weights length ({len(explicit_weights)}) must match groups length ({len(groups)})"
            )
    resolved = []
    for gi, group in enumerate(groups):
        if explicit_weights is not None:
            w = float(explicit_weights[gi])
        else:
            ep_weights = [
                e["group_weight"] for e in group if "group_weight" in e and e["group_weight"] is not None
            ]
            if ep_weights:
                if len({float(v) for v in ep_weights}) != 1:
                    raise ValueError(f"Inconsistent per-episode group_weight within group {gi}")
                w = float(ep_weights[0])
            elif use_behavioral and all(e["reward"] == 0 for e in group):
                w = float(shaping_only_group_weight)
            else:
                w = 1.0
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"Group weight for group {gi} must be finite and positive, got {w!r}")
        resolved.append(w)
    return resolved


def train_rlvr_update(
    bindings,
    groups,
    optimizer,
    *,
    policy,
    arm="P",
    step=0,
    objective="grpo",
    efficiency_shaping=False,
    behavioral_shaping=False,
    v42b_shaping=False,
    shaping_only_group_weight=0.25,
    group_weights=None,
    mini_batches=1,
    clip_low=None,
    clip_high=None,
    kl_beta=0.0,
    ref_logprobs=None,
    head_chunk=128,
    lam_prog_rl=0.0,
    margin_prog_rl=0.002,
    clip_groups=None,
    max_grad_norm=1.0,
    unlock_loop_step0=False,
):
    """One coalesced on-policy block update with single-pass parity gate, optional Depth-Contrastive
    GSPO, v4.2/v4.2b behavioral shaping, per-group weights, multi-mini-batch stepping, and rollback.
    """
    if objective not in ("grpo", "gspo"):
        raise ValueError("Unknown policy objective")
    if kl_beta < 0 or lam_prog_rl < 0:
        raise ValueError("kl_beta and lam_prog_rl must be non-negative")
    if isinstance(mini_batches, bool) or int(mini_batches) < 1:
        raise ValueError("mini_batches must be an integer >= 1")
    mini_batches = int(mini_batches)
    lo = (0.85 if objective == "gspo" else 0.8) if clip_low is None else float(clip_low)
    hi = (1.15 if objective == "gspo" else 1.2) if clip_high is None else float(clip_high)
    if not (0.0 < lo <= 1.0 <= hi):
        raise ValueError(f"Invalid clip bounds [{lo}, {hi}]")
    _check_groups(groups, policy, arm)
    bindings.model.train()
    bindings.model.requires_grad_(False)
    joint = arm == "LP" and (step > 0 or bool(unlock_loop_step0))
    for p in bindings.pi:
        p.requires_grad_(True)
    for p in bindings.loop:
        p.requires_grad_(joint)
    optimizer.zero_grad(set_to_none=True)

    use_behavioral = bool(behavioral_shaping or v42b_shaping)
    signals = [
        (
            g,
            relative_advantages(
                g,
                efficiency_shaping,
                behavioral_shaping=behavioral_shaping,
                v42b_shaping=v42b_shaping,
            ),
        )
        for g in groups
    ]
    active_group_indices = {gi for gi, (_, a) in enumerate(signals) if bool(a.any())}
    mixed_groups = sum(1 for g, _ in signals if 0 < sum(e["reward"] for e in g) < len(g))
    all_solved_active = sum(
        1 for gi in active_group_indices if all(e["reward"] == 1 for e in groups[gi])
    )
    shaping_only_zero_groups = sum(
        1 for gi in active_group_indices if all(e["reward"] == 0 for e in groups[gi])
    )
    resolved_weights = _resolve_group_weights(
        groups,
        group_weights,
        use_behavioral=use_behavioral,
        shaping_only_group_weight=shaping_only_group_weight,
    )

    stats = dict(
        objective=objective,
        arm=arm,
        efficiency_shaping=efficiency_shaping,
        behavioral_shaping=behavioral_shaping,
        v42b_shaping=bool(v42b_shaping),
        attempts=sum(map(len, groups)),
        solves=sum(e["reward"] for g in groups for e in g),
        groups=len(groups),
        mixed_groups=mixed_groups,
        active_groups=len(active_group_indices),
        all_solved_efficiency_groups=all_solved_active,
        shaping_only_zero_groups=shaping_only_zero_groups,
        group_weights=resolved_weights,
        mini_batches=mini_batches,
        mini_batches_executed=0,
        optimizer_steps=0,
        clip_bounds=[lo, hi],
        kl_beta=float(kl_beta),
        lam_prog_rl=float(lam_prog_rl),
        updated=False,
    )
    if not active_group_indices:
        return stats

    ep_chains = {}
    turns_replayed = 0
    chains_replayed = 0
    for gi, group in enumerate(groups):
        for ei, episode in enumerate(group):
            chains = coalesce_prefix_chains(episode["samples"])
            for chain in chains:
                for t in chain:
                    old = t["chosen_logprobs"]
                    if len(t["greedy_ids"]) != len(old) or any(type(i) is not int for i in t["greedy_ids"]):
                        raise ParityError("Missing pre-parser greedy token IDs")
                    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in old):
                        raise ParityError("Nonfinite recorded behavior log-probabilities")
            ep_chains[(gi, ei)] = chains
            turns_replayed += len(episode["samples"])
            chains_replayed += len(chains)

    active_order = [gi for gi in range(len(groups)) if gi in active_group_indices]
    inactive_order = [gi for gi in range(len(groups)) if gi not in active_group_indices]
    effective_mini_batches = min(mini_batches, len(active_order))
    # Interleaved strided split balances mixed, all-solved, and 0/k contrast groups across mini-batches.
    mb_active_splits = [active_order[mb::effective_mini_batches] for mb in range(effective_mini_batches)]
    mb_group_lists = [
        sorted(mb_active_splits[0] + inactive_order),
        *mb_active_splits[1:],
    ]

    can_depth_contrast = (
        float(lam_prog_rl) > 0.0
        and bindings.hidden_with_exits is not None
        and bindings.coda_from_exit is not None
    )
    params = [*bindings.pi, *(bindings.loop if joint else ())]

    saved_params = None
    saved_opt_state = None
    if effective_mini_batches > 1:
        saved_params = [p.detach().cpu().clone() for p in params]
        raw_opt = optimizer.state_dict()
        saved_opt_state = {
            "state": {
                k: {
                    sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
                for k, v in raw_opt["state"].items()
            },
            "param_groups": [dict(pg) for pg in raw_opt["param_groups"]],
        }

    clip_weighted_sum = 0.0
    clip_weight_total = 0.0
    kl_weighted_sum = 0.0
    kl_token_total = 0
    prog_loss_sum = 0.0
    prog_gain_sum = 0.0
    prog_count = 0
    mb_losses = []
    mb_norms = []
    per_mini_batch = []
    last_group_grad_norms = None
    steps_taken = 0

    try:
        for mb_idx, mb_groups in enumerate(mb_group_lists):
            optimizer.zero_grad(set_to_none=True)
            mb_active = [gi for gi in mb_groups if gi in active_group_indices]
            mb_total_group_weight = sum(resolved_weights[gi] for gi in mb_active)

            all_new, all_old, all_greedy, all_behavior_greedy = [], [], [], []
            mb_loss = 0.0
            mb_clip_sum = 0.0
            mb_clip_wt = 0.0
            mb_ratio_sum = 0.0

            def record_parity(chain, chain_outputs, label=""):
                t_new, t_old = [], []
                for t, (lp_t, top_t) in zip(chain, chain_outputs, strict=True):
                    n_t = lp_t.detach().cpu().double()
                    o_t = torch.as_tensor(t["chosen_logprobs"], dtype=torch.float64)
                    all_new.append(n_t)
                    all_old.append(o_t)
                    all_greedy.append(top_t.detach().cpu())
                    all_behavior_greedy.extend(t["greedy_ids"])
                    t_new.append(n_t)
                    t_old.append(o_t)
                if t_new:
                    diff = torch.cat(t_new) - torch.cat(t_old)
                    peak_gb = (torch.cuda.max_memory_allocated() / 1024**3) if torch.cuda.is_available() else 0.0
                    print(
                        f"[RLVR {label}] S={len(chain_input_ids(chain)):5d} tok={len(diff):5d} "
                        f"mean_abs={float(diff.abs().mean()):.4f} bias={float(diff.mean()):+.4f} peak={peak_gb:.1f}GiB",
                        file=sys.stderr,
                        flush=True,
                    )

            for gi in mb_groups:
                group, advantages = signals[gi]
                is_active = gi in active_group_indices
                weight = (resolved_weights[gi] / (mb_total_group_weight * len(group))) if is_active else 0.0
                for ei, (episode, adv) in enumerate(zip(group, advantages.tolist())):
                    chains = ep_chains[(gi, ei)]
                    depth = episode["metadata"]["depth"]
                    n = sum(len(t["chosen_logprobs"]) for t in episode["samples"])
                    if not is_active or (adv == 0.0 and kl_beta == 0.0):
                        with torch.no_grad():
                            for ci, chain in enumerate(chains):
                                outs = replay_chain(bindings, chain, depth, head_chunk=head_chunk)
                                record_parity(chain, outs, f"mb{mb_idx}g{gi}e{ei}c{ci}-skip")
                                del outs
                        continue
                    use_prog = can_depth_contrast and depth >= 3 and adv > 0.0
                    if objective == "gspo" and len(chains) == 1:
                        chain = chains[0]
                        t2_nll = None
                        if use_prog:
                            outs, t2_nll = replay_chain_with_t2_baseline(
                                bindings, chain, depth, head_chunk=head_chunk
                            )
                        else:
                            outs = replay_chain(bindings, chain, depth, head_chunk=head_chunk)
                        record_parity(chain, outs, f"mb{mb_idx}g{gi}e{ei}c0-adv{adv:+.2f}")
                        lp = torch.cat([x[0] for x in outs])
                        old = lp.new_tensor([v for t in chain for v in t["chosen_logprobs"]])
                        loss, cstats = clipped_policy_loss(
                            lp, old, adv, "gspo", clip_low=lo, clip_high=hi, return_stats=True
                        )
                        clip_weighted_sum += cstats["clip_fraction"]
                        clip_weight_total += 1.0
                        mb_clip_sum += cstats["clip_fraction"]
                        mb_clip_wt += 1.0
                        mb_ratio_sum += cstats["mean_ratio"]
                        if t2_nll is not None:
                            nll_t3 = -lp.mean()
                            prog_term = F.relu(nll_t3 - t2_nll + float(margin_prog_rl))
                            prog_loss_sum += float(prog_term.detach())
                            prog_gain_sum += float(t2_nll - float(nll_t3.detach()))
                            prog_count += 1
                            loss = loss + float(lam_prog_rl) * prog_term
                        if kl_beta > 0.0:
                            ref_lp = (
                                ref_logprobs[(gi, ei, 0)]
                                if ref_logprobs is not None and (gi, ei, 0) in ref_logprobs
                                else old
                            )
                            kl = _kl_penalty_k3(lp, ref_lp)
                            kl_weighted_sum += float(kl.detach()) * len(lp)
                            kl_token_total += len(lp)
                            loss = loss + kl_beta * kl
                        mb_loss += weight * float(loss.detach())
                        (weight * loss).backward()
                        del outs, lp, old, loss
                    elif objective == "gspo":
                        with torch.no_grad():
                            seq_deltas = []
                            for chain in chains:
                                outs = replay_chain(bindings, chain, depth, head_chunk=head_chunk)
                                for t, (lp_t, _) in zip(chain, outs, strict=True):
                                    seq_deltas.append(
                                        lp_t.detach().cpu().double()
                                        - torch.as_tensor(t["chosen_logprobs"], dtype=torch.float64)
                                    )
                                del outs
                        mean_ratio = torch.tensor(
                            float(torch.cat(seq_deltas).mean()), requires_grad=True, dtype=torch.float64
                        )
                        seq_loss, cstats = clipped_policy_loss(
                            mean_ratio, 0.0, adv, "gspo", clip_low=lo, clip_high=hi, return_stats=True
                        )
                        (slope,) = torch.autograd.grad(seq_loss, mean_ratio)
                        mb_loss += weight * float(seq_loss.detach())
                        clip_weighted_sum += cstats["clip_fraction"]
                        clip_weight_total += 1.0
                        mb_clip_sum += cstats["clip_fraction"]
                        mb_clip_wt += 1.0
                        mb_ratio_sum += cstats["mean_ratio"]
                        for ci, chain in enumerate(chains):
                            t2_nll = None
                            if use_prog:
                                outs, t2_nll = replay_chain_with_t2_baseline(
                                    bindings, chain, depth, head_chunk=head_chunk
                                )
                            else:
                                outs = replay_chain(bindings, chain, depth, head_chunk=head_chunk)
                            record_parity(chain, outs, f"mb{mb_idx}g{gi}e{ei}c{ci}-adv{adv:+.2f}")
                            lp = torch.cat([x[0] for x in outs])
                            loss_c = lp.sum() * (float(slope) / n)
                            if t2_nll is not None:
                                nll_t3 = -lp.mean()
                                prog_term = F.relu(nll_t3 - t2_nll + float(margin_prog_rl)) * (len(lp) / n)
                                prog_loss_sum += float(prog_term.detach())
                                prog_gain_sum += float(t2_nll - float(nll_t3.detach()))
                                prog_count += 1
                                loss_c = loss_c + float(lam_prog_rl) * prog_term
                                mb_loss += weight * float(lam_prog_rl) * float(prog_term.detach())
                            if kl_beta > 0.0:
                                old = lp.new_tensor([v for t in chain for v in t["chosen_logprobs"]])
                                ref_lp = (
                                    ref_logprobs[(gi, ei, ci)]
                                    if ref_logprobs is not None and (gi, ei, ci) in ref_logprobs
                                    else old
                                )
                                kl = _kl_penalty_k3(lp, ref_lp)
                                kl_weighted_sum += float(kl.detach()) * len(lp)
                                kl_token_total += len(lp)
                                kl_term = kl_beta * kl * (len(lp) / n)
                                mb_loss += weight * float(kl_term.detach())
                                loss_c = loss_c + kl_term
                            (weight * loss_c).backward()
                            del outs, lp, loss_c
                    else:
                        for ci, chain in enumerate(chains):
                            t2_nll = None
                            if use_prog:
                                outs, t2_nll = replay_chain_with_t2_baseline(
                                    bindings, chain, depth, head_chunk=head_chunk
                                )
                            else:
                                outs = replay_chain(bindings, chain, depth, head_chunk=head_chunk)
                            record_parity(chain, outs, f"mb{mb_idx}g{gi}e{ei}c{ci}-adv{adv:+.2f}")
                            lp = torch.cat([x[0] for x in outs])
                            old = lp.new_tensor([v for t in chain for v in t["chosen_logprobs"]])
                            loss_c, cstats = clipped_policy_loss(
                                lp, old, adv, "grpo", clip_low=lo, clip_high=hi, return_stats=True
                            )
                            clip_weighted_sum += cstats["clip_fraction"] * len(lp)
                            clip_weight_total += float(len(lp))
                            mb_clip_sum += cstats["clip_fraction"] * len(lp)
                            mb_clip_wt += float(len(lp))
                            mb_ratio_sum += cstats["mean_ratio"] * len(lp)
                            if t2_nll is not None:
                                nll_t3 = -lp.mean()
                                prog_term = F.relu(nll_t3 - t2_nll + float(margin_prog_rl))
                                prog_loss_sum += float(prog_term.detach())
                                prog_gain_sum += float(t2_nll - float(nll_t3.detach()))
                                prog_count += 1
                                loss_c = loss_c + float(lam_prog_rl) * prog_term
                            if kl_beta > 0.0:
                                ref_lp = (
                                    ref_logprobs[(gi, ei, ci)]
                                    if ref_logprobs is not None and (gi, ei, ci) in ref_logprobs
                                    else old
                                )
                                kl = _kl_penalty_k3(lp, ref_lp)
                                kl_weighted_sum += float(kl.detach()) * len(lp)
                                kl_token_total += len(lp)
                                loss_c = loss_c + kl_beta * kl
                            scaled = loss_c * (len(lp) / n)
                            mb_loss += weight * float(scaled.detach())
                            (weight * scaled).backward()
                            del outs, lp, old, loss_c, scaled

            if mb_idx == 0:
                all_new_t = torch.cat(all_new)
                all_old_t = torch.cat(all_old)
                all_greedy_t = torch.cat(all_greedy)
                mean_logp_bias = float((all_new_t - all_old_t).mean())
                stats["mean_logp_bias"] = mean_logp_bias
                diff_abs = (all_new_t - all_old_t).abs()
                g_agree = float((all_greedy_t == torch.as_tensor(all_behavior_greedy)).double().mean())
                print(
                    f"[RLVR TOTAL PARITY] n={len(all_new_t)} mean_abs={float(diff_abs.mean()):.4f} "
                    f"p95={float(torch.quantile(diff_abs, 0.95)):.4f} bias={mean_logp_bias:+.4f} greedy={g_agree:.4f}",
                    file=sys.stderr,
                    flush=True,
                )
                stats["parity"] = parity_gate(all_new_t, all_old_t, all_greedy_t, all_behavior_greedy)

            mb_clip_frac = (mb_clip_sum / mb_clip_wt) if mb_clip_wt > 0 else 0.0
            mb_mean_ratio = (mb_ratio_sum / mb_clip_wt) if mb_clip_wt > 0 else 1.0
            if not math.isfinite(mb_loss):
                raise FloatingPointError("Nonfinite grouped policy loss")

            has_any_grad = any(p.grad is not None and torch.count_nonzero(p.grad) for p in params)
            if mb_idx == 0:
                for name, group in [("Pi", bindings.pi), ("loop", bindings.loop if joint else ())]:
                    if group and not any(p.grad is not None and torch.count_nonzero(p.grad) for p in group):
                        raise FloatingPointError(f"No policy gradient reached {name}")

            max_gn = float(max_grad_norm)
            if clip_groups:
                group_norms = {}
                for gname, gparams in clip_groups.items():
                    active_p = [p for p in gparams if p.requires_grad and p.grad is not None]
                    group_norms[gname] = (
                        float(torch.nn.utils.clip_grad_norm_(active_p, max_gn, error_if_nonfinite=True))
                        if active_p
                        else 0.0
                    )
                mb_norm = math.sqrt(sum(v * v for v in group_norms.values()))
                last_group_grad_norms = group_norms
            else:
                active_p = [p for p in params if p.requires_grad and p.grad is not None]
                mb_norm = (
                    float(torch.nn.utils.clip_grad_norm_(active_p, max_gn, error_if_nonfinite=True))
                    if active_p
                    else 0.0
                )

            stepped = False
            if mb_idx == 0 or has_any_grad:
                optimizer.step()
                steps_taken += 1
                stepped = True

            mb_losses.append(mb_loss)
            mb_norms.append(mb_norm)
            per_mini_batch.append(
                dict(
                    mini_batch=mb_idx,
                    group_indices=list(mb_groups),
                    active_group_indices=list(mb_active),
                    loss=mb_loss,
                    grad_norm=mb_norm,
                    clip_fraction=mb_clip_frac,
                    mean_ratio=mb_mean_ratio,
                    stepped=stepped,
                )
            )
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        if saved_params is not None and steps_taken > 0:
            with torch.no_grad():
                for p, old_val in zip(params, saved_params, strict=True):
                    p.copy_(old_val.to(device=p.device, dtype=p.dtype))
            optimizer.load_state_dict(saved_opt_state)
            if hasattr(bindings.model, "_cache_owner"):
                bindings.model._cache_owner = object()
            if hasattr(bindings.model, "_zero_versions"):
                bindings.model._zero_versions.clear()
        raise

    if last_group_grad_norms is not None:
        stats["group_grad_norms"] = last_group_grad_norms
    clip_fraction = (clip_weighted_sum / clip_weight_total) if clip_weight_total > 0 else 0.0
    mean_kl = (kl_weighted_sum / kl_token_total) if kl_token_total > 0 else 0.0
    mean_loss = sum(mb_losses) / len(mb_losses)
    mean_norm = sum(mb_norms) / len(mb_norms)
    stats.update(
        updated=steps_taken > 0,
        mini_batches_executed=steps_taken,
        optimizer_steps=steps_taken,
        loss=mean_loss,
        gradient_norm=mean_norm,
        grad_norm=mean_norm,
        clip_fraction=clip_fraction,
        mean_kl=mean_kl,
        mean_prog_loss=(prog_loss_sum / prog_count) if prog_count > 0 else 0.0,
        mean_prog_gain_rl=(prog_gain_sum / prog_count) if prog_count > 0 else 0.0,
        turns_replayed=turns_replayed,
        chains_replayed=chains_replayed,
    )
    if effective_mini_batches > 1:
        stats["per_mini_batch"] = per_mini_batch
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
                    model_id, revision, profile["renderer_hash"], args.device, adapters=args.snapshot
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
