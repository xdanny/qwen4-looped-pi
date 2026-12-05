#!/usr/bin/env python3
"""Deterministic 0-CU concise-plan SFT corpus builder for Open-Channel v4.2-Pi.

Harvests ALL verified solved (`reward == 1`) `train_pool` trajectories across
`results/stage1_demo_collection`, `results/rlvr`, and `results/rlvr_p2b` (strictly
excluding `external_dev_24`, `external_gate_16`, and `deepswe_113`), extracts concise
1-2 sentence visible pre-tool plans (`20-65` tokens) from `<think>` traces or prior
observation + exact tool calls on blank turns, filters silent bash loops, splits out
5 language-balanced held-out dev tasks, and prints exact corpus statistics.

Examples:
    python scripts/build_v42_concise_plan_corpus.py --dry-run
    python scripts/build_v42_concise_plan_corpus.py --out-dir results/v42_corpus
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from qwen4_looped_pi.data_pipeline import PROTOCOL, iter_candidates


THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])")
FILLER_PREFIX_RE = re.compile(
    r"^(?:okay[,!.\s]+|ok[,!.\s]+|hmm[,!.\s]+|wait[,!.\s]+|alright[,!.\s]+|"
    r"well[,!.\s]+|let'?s see[,!.\s]+|so[,!.\s]+|now[,!.\s]+|actually[,!.\s]+)+",
    re.IGNORECASE,
)

DEFAULT_ROOTS = (
    ROOT / "results/stage1_demo_collection",
    ROOT / "results/rlvr",
    ROOT / "results/rlvr_p2b",
)

TARGET_LANGUAGES = ("python", "go", "ts", "js", "rust")


def _extract_protocol_ids(items: list[Any]) -> set[str]:
    out: set[str] = set()
    for item in items:
        if isinstance(item, str):
            out.add(item)
        elif isinstance(item, dict):
            tid = item.get("task_id") or item.get("instance_id") or item.get("id")
            if tid:
                out.add(str(tid))
    return out


def _load_protocol_sets(protocol_path: Path) -> tuple[set[str], set[str], dict[str, set[str]]]:
    proto = json.loads(protocol_path.read_text(encoding="utf-8"))
    train_pool = _extract_protocol_ids(proto["train_pool"])
    forbidden_groups = {
        "external_dev_24": _extract_protocol_ids(proto.get("external_dev_24", [])),
        "external_gate_16": _extract_protocol_ids(proto.get("external_gate_16", [])),
        "deepswe_113": _extract_protocol_ids(proto.get("deepswe_113", [])),
    }
    forbidden = set().union(*forbidden_groups.values())
    if train_pool & forbidden:
        raise RuntimeError(f"Protocol invariant violated: train_pool overlaps forbidden sets: {train_pool & forbidden}")
    return train_pool, forbidden, forbidden_groups


def _load_language_map() -> dict[str, str]:
    data_dir = ROOT / "data/swe_rebench_v21/data"
    if not data_dir.is_dir():
        return {}
    return {r["instance_id"]: str(r.get("language", "unknown")).lower() for r in iter_candidates(data_dir)}


def _build_token_counter():
    """Use the exact Qwen4 native tokenizer if cached locally, else a deterministic subword estimator."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from mlx_qwen4_loop.serve_mlx import TOKENIZER_FILES, NativeChat
        from qwen4_looped_pi.config import BASE_REVISION

        cached = try_to_load_from_cache("Qwen/Qwen4-35B-A3B", "encoding_qwen4.py", revision=BASE_REVISION)
        if isinstance(cached, str) and all((Path(cached).parent / k).is_file() for k in TOKENIZER_FILES):
            renderer = NativeChat(Path(cached).parent)
            return lambda s: len(renderer.tokenize_segment(s)) if s else 0, "qwen4_native"
    except Exception:
        pass
    # Deterministic BPE-like fallback (~1.3 tokens per whitespace/punct chunk).
    word_re = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
    return lambda s: max(1, len(word_re.findall(s))) if s.strip() else 0, "regex_fallback"


def _clean_text(text: str) -> str:
    text = THINK_RE.sub("", text or "")
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def _short_path(path: str) -> str:
    if not path:
        return "the repository"
    parts = [p for p in str(path).strip().split("/") if p]
    if len(parts) <= 2:
        return "/".join(parts)
    return "/".join(parts[-2:])


def _parse_tool_args(tc: dict) -> tuple[str, dict]:
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "tool")
    raw_args = fn.get("arguments") or "{}"
    if isinstance(raw_args, dict):
        return name, raw_args
    try:
        parsed = json.loads(raw_args)
        return name, parsed if isinstance(parsed, dict) else {}
    except Exception:
        return name, {}


def _summarize_tool_calls(tool_calls: list[dict]) -> str:
    """Build a crisp, concrete action clause describing the exact tool call(s)."""
    clauses: list[str] = []
    for tc in tool_calls[:2]:
        name, args = _parse_tool_args(tc)
        if name == "read":
            p = _short_path(args.get("path", ""))
            offset = args.get("offset")
            limit = args.get("limit")
            if offset is not None and limit is not None:
                clauses.append(f"read `{p}` around lines {offset}-{int(offset) + int(limit)}")
            elif offset is not None:
                clauses.append(f"read `{p}` starting at line {offset}")
            else:
                clauses.append(f"read `{p}` to inspect its implementation")
        elif name == "edit":
            p = _short_path(args.get("path", ""))
            new_text = str(args.get("newText") or args.get("new_text") or "").strip()
            first_line = new_text.splitlines()[0].strip()[:48] if new_text else ""
            if first_line and not first_line.startswith(("{", "}", ")", "]")):
                clauses.append(f"edit `{p}` to update `{first_line}`")
            else:
                clauses.append(f"apply a targeted edit to `{p}`")
        elif name == "write":
            p = _short_path(args.get("path", ""))
            clauses.append(f"write the updated implementation to `{p}`")
        elif name == "bash":
            cmd = WHITESPACE_RE.sub(" ", str(args.get("command") or "")).strip()
            lower = cmd.lower()
            if any(k in lower for k in ("pytest", "go test", "cargo test", "npm test", "vitest", "jest", "mocha", "unittest")):
                short_cmd = cmd[:64].rstrip(";&| ")
                clauses.append(f"run the test suite (`{short_cmd}`) to verify the behavior")
            elif any(k in lower for k in ("grep", "rg ", "find ")):
                patterns = [
                    m.group(1).strip()
                    for m in re.finditer(r'["\']([^"\']{2,40})["\']', cmd)
                    if not m.group(1).strip().startswith(("-", "*.", "/"))
                    and " --" not in m.group(1)
                ]
                if patterns:
                    clauses.append(f"search the codebase for `{patterns[0]}`")
                else:
                    clauses.append("search the repository for relevant source and test files")
            elif "git diff" in lower or "git status" in lower:
                clauses.append("check `git status` and `git diff` to verify the patch is clean and minimal")
            elif cmd.startswith(("ls ", "ls")):
                clauses.append("list the workspace files to map the module and test layout")
            else:
                short_cmd = cmd[:56].rstrip(";&| ")
                clauses.append(f"run `{short_cmd}` to inspect the repository state")
        else:
            clauses.append(f"invoke `{name}` for the next verification step")

    if len(tool_calls) > 2:
        clauses.append(f"run {len(tool_calls) - 2} additional related lookup(s)")

    if not clauses:
        return "I will inspect the relevant files and verify the next step."
    if len(clauses) == 1:
        return f"Next, I will {clauses[0]}."
    return f"Next, I will {clauses[0]} and {clauses[1]}."


def _summarize_prior_observation(prior_role: str | None, prior_content: str, turn_idx: int) -> str:
    """Extract a concise observation lead-in grounded in the prior message."""
    clean = _clean_text(prior_content)
    if turn_idx == 0 or prior_role == "user":
        # Pull a brief concrete phrase from the user's feature/bug request.
        first_line = ""
        for raw_line in (prior_content or "").splitlines():
            s = raw_line.strip().lstrip("#*- ").strip()
            if len(s) >= 18 and not s.lower().startswith(("you are", "important", "note:")):
                first_line = s
                break
        if first_line:
            snippet = first_line[:90].rstrip(" ,;:")
            if len(first_line) > 90:
                snippet = snippet.rsplit(" ", 1)[0]
            return f"To address the request ({snippet}), I need to locate the entry points and existing tests."
        return "To understand the requested feature and existing conventions, I will start by mapping the codebase and test suite."

    lower = clean.lower()
    if any(k in lower for k in ("failed", "failure", "error:", "traceback", "assertionerror", "panic:")):
        # Grab a compact error clue if available.
        err_match = re.search(
            r"((?:assertionerror|typeerror|valueerror|error|failed|panic)[^.\n]{0,65})",
            clean,
            re.IGNORECASE,
        )
        if err_match:
            clue = err_match.group(1).strip().rstrip(",;:")
            return f"The previous output reported `{clue}`, narrowing down what still needs adjustment."
        return "The previous command reported a failure that points to the remaining edge case to fix."
    if any(k in lower for k in ("passed", "ok ", "0 failed", "test result: ok")):
        return "The previous check passed, confirming the current behavior works as expected so far."
    if "successfully replaced" in lower or "updated" in lower or "wrote " in lower:
        return "The file edit succeeded cleanly and needs to be verified against the tests and surrounding code."
    if clean:
        # Look for a mentioned filename or symbol in the previous observation.
        file_m = re.search(r"([A-Za-z0-9_.-]+\.(?:py|go|ts|tsx|js|jsx|rs|json|toml|md))", clean)
        if file_m:
            return f"Based on the previous output referencing `{file_m.group(1)}`, I have enough context for the next step."
    return "Based on the previous tool output, I can now proceed to the next targeted step."


def _trim_to_token_window(text: str, count_tokens, min_toks: int = 20, max_toks: int = 65) -> str:
    """Trim text cleanly at sentence/clause boundaries to stay <= max_toks."""
    text = WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return text
    if count_tokens(text) <= max_toks:
        return text
    # Try sentence-level truncation first.
    sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sents) >= 2:
        # Prefer the last 1-2 sentences if they fit (usually the sharpest conclusion).
        for candidate in (f"{sents[-2]} {sents[-1]}", sents[-1], f"{sents[0]} {sents[1]}", sents[0]):
            c_tok = count_tokens(candidate)
            if min_toks <= c_tok <= max_toks:
                return candidate
    # Word-boundary trim cleanly ending with a period.
    words = text.split()
    lo, hi = 1, len(words)
    best = words[0]
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid]).rstrip(" ,;:-") + "."
        if count_tokens(cand) <= max_toks:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def extract_concise_plan_from_reasoning(
    reasoning: str,
    tool_calls: list[dict],
    prior_role: str | None,
    prior_content: str,
    turn_idx: int,
    count_tokens,
    *,
    min_tokens: int = 20,
    max_tokens: int = 65,
) -> str:
    """Extract a crisp 1-2 sentence visible plan (`20-65` tokens) from a `<think>` trace."""
    cleaned = _clean_text(reasoning)
    raw_sents = [FILLER_PREFIX_RE.sub("", s).strip() for s in SENTENCE_SPLIT_RE.split(cleaned)]
    sents = [s for s in raw_sents if len(s) >= 12]

    # Take the terminal 1-2 decision/conclusion sentences from reasoning.
    chosen = ""
    if len(sents) >= 2:
        tail2 = f"{sents[-2]} {sents[-1]}"
        if min_tokens <= count_tokens(tail2) <= max_tokens:
            chosen = tail2
    if not chosen and sents:
        tail1 = sents[-1]
        if min_tokens <= count_tokens(tail1) <= max_tokens:
            chosen = tail1
        elif count_tokens(tail1) > max_tokens:
            chosen = _trim_to_token_window(tail1, count_tokens, min_tokens, max_tokens)
        elif len(sents) >= 2:
            combined = f"{sents[-2]} {tail1}"
            chosen = _trim_to_token_window(combined, count_tokens, min_tokens, max_tokens)
        else:
            chosen = tail1

    if chosen and not chosen.endswith((".", "!", "?")):
        chosen = chosen.rstrip(" ,;:") + "."

    # Ensure the plan stays in [min_tokens, max_tokens] by pairing with concrete tool action if short.
    action = _summarize_tool_calls(tool_calls)
    if not chosen:
        return synthesize_concise_plan(
            tool_calls, prior_role, prior_content, turn_idx, count_tokens, min_tokens=min_tokens, max_tokens=max_tokens
        )
    if count_tokens(chosen) < min_tokens:
        merged = f"{chosen} {action}"
        chosen = _trim_to_token_window(merged, count_tokens, min_tokens, max_tokens)
    if count_tokens(chosen) < min_tokens:
        lead = _summarize_prior_observation(prior_role, prior_content, turn_idx)
        chosen = _trim_to_token_window(f"{lead} {action}", count_tokens, min_tokens, max_tokens)
    return chosen


def synthesize_concise_plan(
    tool_calls: list[dict],
    prior_role: str | None,
    prior_content: str,
    turn_idx: int,
    count_tokens,
    *,
    min_tokens: int = 20,
    max_tokens: int = 65,
) -> str:
    """Synthesize a grounded 1-2 sentence visible plan (`20-65` tokens) from prior observation + tool calls."""
    lead = _summarize_prior_observation(prior_role, prior_content, turn_idx)
    action = _summarize_tool_calls(tool_calls)
    plan = f"{lead} {action}"
    if count_tokens(plan) > max_tokens:
        plan = _trim_to_token_window(plan, count_tokens, min_tokens, max_tokens)
    if count_tokens(plan) < min_tokens:
        plan = f"{plan} This will confirm the exact changes required before running the verification suite."
        plan = _trim_to_token_window(plan, count_tokens, min_tokens, max_tokens)
    return plan


def _analyze_episode_raw(turns: list[dict]) -> dict[str, Any]:
    edits = 0
    seen_bash: set[str] = set()
    total_bash = 0
    dup_bash = 0
    nf_total = 0
    nf_with_txt = 0
    for idx, t in enumerate(turns):
        tcs = t.get("tool_calls") or []
        for tc in tcs:
            name, args = _parse_tool_args(tc)
            if name in ("edit", "write"):
                edits += 1
            elif name == "bash":
                total_bash += 1
                key = WHITESPACE_RE.sub(" ", json.dumps(args, sort_keys=True))
                if key in seen_bash:
                    dup_bash += 1
                seen_bash.add(key)
        if idx < len(turns) - 1 and tcs:
            nf_total += 1
            if _clean_text(t.get("text") or ""):
                nf_with_txt += 1
    return {
        "num_turns": len(turns),
        "edits": edits,
        "total_bash": total_bash,
        "dup_bash_ratio": (dup_bash / total_bash) if total_bash > 0 else 0.0,
        "nf_total": nf_total,
        "nf_with_txt": nf_with_txt,
        "raw_nf_txt_ratio": (nf_with_txt / nf_total) if nf_total > 0 else 1.0,
    }


def _reconstruct_episode_record(
    task_id: str,
    language: str,
    source_name: str,
    result_data: dict,
    traj_path: Path,
    count_tokens,
    *,
    min_plan_tokens: int = 20,
    max_plan_tokens: int = 65,
    max_dup_bash: float = 0.15,
    allow_synthetic_plans: bool = True,
    min_after_plan_ratio: float = 0.0,
) -> tuple[dict | None, dict[str, Any]]:
    """Build a single clean effort=off concise-plan training record preserving all tool_calls byte-for-byte."""
    lines = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reqs = [x for x in lines if x.get("event") == "request"]
    turns = [x for x in lines if x.get("event") == "turn"]
    if not reqs or not turns:
        return None, {"status": "empty_trajectory"}

    raw_stats = _analyze_episode_raw(turns)
    # Filter silent bash loops: excessive duplicate bash commands or completely silent marathon with 0 edits.
    if raw_stats["dup_bash_ratio"] > max_dup_bash:
        return None, {"status": "filtered_dup_bash", **raw_stats}
    if raw_stats["raw_nf_txt_ratio"] == 0.0 and raw_stats["edits"] == 0 and raw_stats["num_turns"] > 25:
        return None, {"status": "filtered_silent_loop", **raw_stats}

    final_msgs = json.loads(json.dumps(reqs[-1]["request"]["messages"]))
    last_t = turns[-1]
    final_asst: dict[str, Any] = {
        "role": "assistant",
        "content": _clean_text(last_t.get("text") or ""),
    }
    if last_t.get("tool_calls"):
        final_asst["tool_calls"] = copy_tool_calls(last_t["tool_calls"])
    all_msgs = [*final_msgs, final_asst]

    # Map assistant message index -> corresponding turn event (for exact reasoning traces).
    asst_indices = [idx for idx, m in enumerate(all_msgs) if m.get("role") == "assistant"]
    if not asst_indices:
        return None, {"status": "no_assistant_messages"}

    cleaned_msgs: list[dict[str, Any]] = []
    plan_token_lengths: list[int] = []
    nf_after_total = 0
    nf_after_with_plan = 0
    plans_from_reasoning = 0
    plans_from_obs_tool = 0
    plans_kept_original = 0

    asst_ordinal = 0
    for msg_idx, msg in enumerate(all_msgs):
        mc = dict(msg)
        role = mc.get("role")
        if role == "system" and isinstance(mc.get("content"), str):
            mc["content"] = mc["content"].replace(
                "Reasoning effort is set to high.", "Reasoning effort is set to off."
            )
            cleaned_msgs.append(mc)
            continue
        if role != "assistant":
            cleaned_msgs.append(mc)
            continue

        turn_evt = turns[asst_ordinal] if asst_ordinal < len(turns) else {}
        is_final_asst = msg_idx == asst_indices[-1]
        reasoning_raw = (
            mc.pop("reasoning_content", None)
            or mc.pop("reasoning", None)
            or turn_evt.get("reasoning")
            or turn_evt.get("reasoning_content")
            or ""
        )
        mc.pop("reasoning_content", None)
        mc.pop("reasoning", None)

        orig_content = mc.get("content") if isinstance(mc.get("content"), str) else ""
        # Extract inline <think>...</think> if reasoning field was empty.
        if not reasoning_raw and "<think>" in orig_content:
            think_m = re.search(r"<think>(.*?)</think>", orig_content, re.DOTALL)
            if think_m:
                reasoning_raw = think_m.group(1)

        visible = _clean_text(orig_content)
        tool_calls = mc.get("tool_calls") or []

        if not is_final_asst and tool_calls:
            nf_after_total += 1
            prior_msg = cleaned_msgs[-1] if cleaned_msgs else {}
            prior_role = prior_msg.get("role")
            prior_content = str(prior_msg.get("content") or "")
            if visible:
                plans_kept_original += 1
            elif reasoning_raw and str(reasoning_raw).strip():
                visible = extract_concise_plan_from_reasoning(
                    str(reasoning_raw),
                    tool_calls,
                    prior_role,
                    prior_content,
                    asst_ordinal,
                    count_tokens,
                    min_tokens=min_plan_tokens,
                    max_tokens=max_plan_tokens,
                )
                plans_from_reasoning += 1
            elif allow_synthetic_plans:
                visible = synthesize_concise_plan(
                    tool_calls,
                    prior_role,
                    prior_content,
                    asst_ordinal,
                    count_tokens,
                    min_tokens=min_plan_tokens,
                    max_tokens=max_plan_tokens,
                )
                plans_from_obs_tool += 1
            if visible:
                nf_after_with_plan += 1
                plan_token_lengths.append(count_tokens(visible))

        mc["content"] = visible
        cleaned_msgs.append(mc)
        asst_ordinal += 1

    ep_after_ratio = (nf_after_with_plan / nf_after_total) if nf_after_total > 0 else 1.0
    if ep_after_ratio < min_after_plan_ratio:
        return None, {"status": "filtered_low_natural_plan_ratio", **raw_stats}

    # Strict safety verification: zero remaining reasoning fields or <think> tags!
    for m in cleaned_msgs:
        if m.get("role") == "assistant":
            assert "reasoning" not in m and "reasoning_content" not in m
            assert "<think>" not in (m.get("content") or "")

    est_tokens = sum(count_tokens(str(m.get("content") or "")) for m in cleaned_msgs)
    record = {
        "task_id": task_id,
        "language": language,
        "source": source_name,
        "effort": "off",
        "reward": 1,
        "num_turns": len(turns),
        "tools": reqs[-1]["request"].get("tools"),
        "messages": cleaned_msgs,
        "metadata": {
            "source_effort": result_data.get("effort"),
            "source_policy": result_data.get("policy"),
            "source_path": str(traj_path.relative_to(ROOT)) if traj_path.is_relative_to(ROOT) else str(traj_path),
            "raw_nonfinal_txt_ratio": round(raw_stats["raw_nf_txt_ratio"], 4),
            "after_nonfinal_plan_ratio": round(
                (nf_after_with_plan / nf_after_total) if nf_after_total > 0 else 1.0, 4
            ),
            "edits": raw_stats["edits"],
            "dup_bash_ratio": round(raw_stats["dup_bash_ratio"], 4),
        },
    }
    ep_stats = {
        "status": "kept",
        **raw_stats,
        "nf_after_total": nf_after_total,
        "nf_after_with_plan": nf_after_with_plan,
        "plans_kept_original": plans_kept_original,
        "plans_from_reasoning": plans_from_reasoning,
        "plans_from_obs_tool": plans_from_obs_tool,
        "plan_token_lengths": plan_token_lengths,
        "est_tokens": est_tokens,
    }
    return record, ep_stats


def copy_tool_calls(tool_calls: list[dict]) -> list[dict]:
    return json.loads(json.dumps(tool_calls))


def select_balanced_dev_tasks(
    task_to_lang: dict[str, str],
    *,
    num_dev_tasks: int = 5,
    seed: int = 73,
) -> set[str]:
    """Deterministically pick `num_dev_tasks` language-balanced held-out dev tasks (1 per language first)."""
    by_lang: dict[str, list[str]] = defaultdict(list)
    for tid, lang in task_to_lang.items():
        by_lang[lang].append(tid)
    for lang in by_lang:
        by_lang[lang].sort(key=lambda t: hashlib.sha256(f"{seed}:{t}".encode()).hexdigest())

    chosen: list[str] = []
    # First pass: pick 1 from each target DeepSWE language in deterministic order.
    for lang in TARGET_LANGUAGES:
        if len(chosen) >= num_dev_tasks:
            break
        if by_lang.get(lang):
            chosen.append(by_lang[lang].pop(0))
    # Fill remaining slots round-robin across any remaining languages.
    remaining_langs = sorted(k for k, v in by_lang.items() if v)
    idx = 0
    while len(chosen) < num_dev_tasks and remaining_langs:
        lang = remaining_langs[idx % len(remaining_langs)]
        if by_lang[lang]:
            chosen.append(by_lang[lang].pop(0))
        else:
            remaining_langs.remove(lang)
            continue
        idx += 1
    return set(chosen)


def build_corpus(
    roots: list[Path],
    *,
    protocol_path: Path = PROTOCOL,
    out_dir: Path | None = None,
    dry_run: bool = False,
    dev_tasks_count: int = 5,
    seed: int = 73,
    min_plan_tokens: int = 20,
    max_plan_tokens: int = 65,
    max_dup_bash: float = 0.15,
    allow_synthetic_plans: bool = True,
    min_after_plan_ratio: float = 0.0,
) -> dict[str, Any]:
    train_pool, forbidden, forbidden_groups = _load_protocol_sets(protocol_path)
    lang_map = _load_language_map()
    count_tokens, tokenizer_mode = _build_token_counter()

    records: list[dict] = []
    all_plan_lens: list[int] = []
    by_source = Counter()
    filter_reasons = Counter()
    skipped_forbidden = 0
    skipped_outside_pool = 0
    raw_nf_total = 0
    raw_nf_with_txt = 0
    after_nf_total = 0
    after_nf_with_plan = 0
    plans_kept_orig = 0
    plans_from_reas = 0
    plans_from_obs = 0
    total_est_tokens = 0

    for root in roots:
        if not root.is_dir():
            continue
        source_name = root.name
        for rf in sorted(root.rglob("result.json")):
            try:
                res = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                filter_reasons["corrupt_result_json"] += 1
                continue
            if res.get("reward") != 1 or res.get("classification") == "transport_error":
                continue
            tid = str(res.get("task_id") or "")
            if tid in forbidden:
                skipped_forbidden += 1
                continue
            if tid not in train_pool:
                skipped_outside_pool += 1
                continue
            tp = rf.parent / str(res.get("trajectory") or "trajectory.jsonl")
            if not tp.is_file():
                filter_reasons["missing_trajectory"] += 1
                continue

            lang = lang_map.get(tid, str(res.get("language") or "unknown").lower())
            rec, ep_stats = _reconstruct_episode_record(
                tid,
                lang,
                source_name,
                res,
                tp,
                count_tokens,
                min_plan_tokens=min_plan_tokens,
                max_plan_tokens=max_plan_tokens,
                max_dup_bash=max_dup_bash,
                allow_synthetic_plans=allow_synthetic_plans,
                min_after_plan_ratio=min_after_plan_ratio,
            )
            if rec is None:
                filter_reasons[ep_stats["status"]] += 1
                continue

            records.append(rec)
            by_source[source_name] += 1
            raw_nf_total += ep_stats["nf_total"]
            raw_nf_with_txt += ep_stats["nf_with_txt"]
            after_nf_total += ep_stats["nf_after_total"]
            after_nf_with_plan += ep_stats["nf_after_with_plan"]
            plans_kept_orig += ep_stats["plans_kept_original"]
            plans_from_reas += ep_stats["plans_from_reasoning"]
            plans_from_obs += ep_stats["plans_from_obs_tool"]
            all_plan_lens.extend(ep_stats["plan_token_lengths"])
            total_est_tokens += ep_stats["est_tokens"]

    if not records:
        raise RuntimeError("No verified train_pool solved trajectories found across roots")

    task_to_lang = {r["task_id"]: r["language"] for r in records}
    dev_task_ids = select_balanced_dev_tasks(task_to_lang, num_dev_tasks=dev_tasks_count, seed=seed)
    train_records = [r for r in records if r["task_id"] not in dev_task_ids]
    dev_records = [r for r in records if r["task_id"] in dev_task_ids]

    # For dev split, keep one highest-quality representative episode per held-out dev task
    # (preferring effort=high -> highest raw text ratio -> fewest turns) for crisp deterministic eval.
    best_dev_by_task: dict[str, dict] = {}
    for r in dev_records:
        tid = r["task_id"]
        score = (
            1 if r["metadata"].get("source_effort") == "high" else 0,
            float(r["metadata"].get("raw_nonfinal_txt_ratio", 0.0)),
            -int(r["num_turns"]),
        )
        prev = best_dev_by_task.get(tid)
        if prev is None or score > prev[0]:
            best_dev_by_task[tid] = (score, r)
    dev_eval_records = [best_dev_by_task[tid][1] for tid in sorted(best_dev_by_task)]

    # Hard zero-leak assertions!
    all_tids = {r["task_id"] for r in records}
    train_tids = {r["task_id"] for r in train_records}
    dev_tids = {r["task_id"] for r in dev_eval_records}
    overlaps = {name: len(all_tids & ids) for name, ids in forbidden_groups.items()}
    overlaps["train_vs_dev"] = len(train_tids & dev_tids)
    if any(v > 0 for v in overlaps.values()):
        raise RuntimeError(f"Leakage check failed: {overlaps}")

    after_ratio = (after_nf_with_plan / after_nf_total) if after_nf_total > 0 else 1.0
    raw_ratio = (raw_nf_with_txt / raw_nf_total) if raw_nf_total > 0 else 1.0
    if allow_synthetic_plans and after_ratio < 0.80:
        raise RuntimeError(f"Non-final plan ratio {after_ratio:.4f} fell below 0.80 gate")

    sorted_lens = sorted(all_plan_lens)
    in_window = sum(1 for x in sorted_lens if min_plan_tokens <= x <= max_plan_tokens)

    def _pct(p: float) -> int:
        if not sorted_lens:
            return 0
        return sorted_lens[min(len(sorted_lens) - 1, int(round(p * (len(sorted_lens) - 1))))]

    summary = {
        "dry_run": dry_run,
        "tokenizer_mode": tokenizer_mode,
        "roots": [str(r) for r in roots],
        "episodes_total": len(records),
        "episodes_by_source": dict(sorted(by_source.items())),
        "unique_tasks_total": len(all_tids),
        "train_episodes": len(train_records),
        "train_unique_tasks": len(train_tids),
        "dev_episodes": len(dev_eval_records),
        "dev_unique_tasks": len(dev_tids),
        "dev_task_ids": sorted(dev_tids),
        "dev_languages": dict(sorted(Counter(r["language"] for r in dev_eval_records).items())),
        "train_task_languages": dict(sorted(Counter(task_to_lang[t] for t in train_tids).items())),
        "skipped_forbidden_wins": skipped_forbidden,
        "skipped_outside_train_pool": skipped_outside_pool,
        "filtered_episodes": dict(sorted(filter_reasons.items())),
        "leak_overlaps": overlaps,
        "nonfinal_tool_turns": after_nf_total,
        "raw_nonfinal_txt_turns": raw_nf_with_txt,
        "raw_nonfinal_txt_ratio": round(raw_ratio, 4),
        "after_nonfinal_plan_turns": after_nf_with_plan,
        "after_nonfinal_plan_ratio": round(after_ratio, 4),
        "plan_sources": {
            "kept_original": plans_kept_orig,
            "extracted_from_reasoning": plans_from_reas,
            "synthesized_from_obs_and_tool": plans_from_obs,
        },
        "plan_token_stats": {
            "count": len(sorted_lens),
            "mean": round(sum(sorted_lens) / max(1, len(sorted_lens)), 2),
            "p10": _pct(0.10),
            "p50": _pct(0.50),
            "p90": _pct(0.90),
            "in_20_65_ratio": round(in_window / max(1, len(sorted_lens)), 4),
        },
        "estimated_total_tokens": total_est_tokens,
    }

    if not dry_run and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        train_path = out_dir / "v42_concise_plan_train.jsonl"
        dev_path = out_dir / "v42_concise_plan_dev.jsonl"
        summary_path = out_dir / "corpus_summary.json"
        with train_path.open("w", encoding="utf-8") as f:
            for rec in train_records:
                f.write(json.dumps(rec, allow_nan=False) + "\n")
        with dev_path.open("w", encoding="utf-8") as f:
            for rec in dev_eval_records:
                f.write(json.dumps(rec, allow_nan=False) + "\n")
        summary["train_jsonl"] = str(train_path)
        summary["dev_jsonl"] = str(dev_path)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["summary_json"] = str(summary_path)

    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        default=list(DEFAULT_ROOTS),
        help="Directories to scan for solved result.json + trajectory.jsonl",
    )
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for train/dev JSONL & summary")
    p.add_argument("--dry-run", action="store_true", help="Compute and print exact stats without writing files")
    p.add_argument("--dev-tasks", type=int, default=5, help="Number of balanced held-out dev tasks (default: 5)")
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--min-plan-tokens", type=int, default=20)
    p.add_argument("--max-plan-tokens", type=int, default=65)
    p.add_argument("--max-dup-bash", type=float, default=0.15)
    p.add_argument("--no-synthetic-plans", action="store_true", help="Disable synthetic fallback templates (100% on-policy Qwen4 text only)")
    p.add_argument("--min-after-plan-ratio", type=float, default=0.0, help="Filter episodes below this natural plan ratio")
    args = p.parse_args(argv)

    if not args.dry_run and args.out_dir is None:
        p.error("Supply --out-dir or pass --dry-run")

    summary = build_corpus(
        args.roots,
        protocol_path=args.protocol,
        out_dir=args.out_dir,
        dry_run=args.dry_run,
        dev_tasks_count=args.dev_tasks,
        seed=args.seed,
        min_plan_tokens=args.min_plan_tokens,
        max_plan_tokens=args.max_plan_tokens,
        max_dup_bash=args.max_dup_bash,
        allow_synthetic_plans=not args.no_synthetic_plans,
        min_after_plan_ratio=args.min_after_plan_ratio,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
