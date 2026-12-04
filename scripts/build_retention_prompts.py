#!/usr/bin/env python3
"""Build a 50-example 5-language Stage 1 KL retention JSONL for Qwen4-35B-A3B Looped Pi.

Composition (strictly zero overlap with dev_demos, stage1_demo_collection, external_dev_24,
external_gate_16, and deepswe_113; NO raw Turn-1 issue-report prompts):
  - 30 multi-turn coding/tool prefixes from unused train_pool tasks (6 each: TS, Go, Python, JS, Rust)
  - 15 direct non-agentic coding/algorithmic/debugging prompts (3 each across all 5 languages)
  - 5 clean Pi 1.8.0 tool-call syntax examples (read, multi-hunk edit, write, compound bash, parallel read+edit)

Verifies every example renders cleanly through NativeChat + token_windows(..., retention=True).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from qwen4_looped_pi.data_pipeline import LANG, PROTOCOL, iter_candidates

LANGUAGES = ("typescript", "go", "python", "javascript", "rust")

PI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). "
                "Images are sent as attachments. For text files, output is truncated to 2000 lines or 50KB "
                "(whichever is hit first). Use offset/limit for large files. When you need the full file, "
                "continue with offset until complete."
            ),
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
                    "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
                    "limit": {"type": "number", "description": "Maximum number of lines to read"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command in the current working directory. Returns stdout and stderr. "
                "Output is truncated to last 2000 lines or 50KB (whichever is hit first). "
                "If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds."
            ),
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "number", "description": "Timeout in seconds (optional, no default timeout)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
                "non-overlapping region of the original file. If two changes affect the same block or nearby "
                "lines, merge them into one edit instead of emitting overlapping edits. Do not include large "
                "unchanged regions just to connect distant changes."
            ),
            "parameters": {
                "type": "object",
                "required": ["path", "edits"],
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["oldText", "newText"],
                            "properties": {
                                "oldText": {
                                    "type": "string",
                                    "description": (
                                        "Exact text for one targeted replacement. It must be unique in the "
                                        "original file and must not overlap with any other edits[].oldText "
                                        "in the same call."
                                    ),
                                },
                                "newText": {
                                    "type": "string",
                                    "description": "Replacement text for this targeted edit.",
                                },
                            },
                        },
                        "description": (
                            "One or more targeted replacements. Each edit is matched against the original "
                            "file, not incrementally. Do not include overlapping or nested edits."
                        ),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": (
                "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. "
                "Automatically creates parent directories."
            ),
            "parameters": {
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write (relative or absolute)"},
                    "content": {"type": "string", "description": "Content to write to the file"},
                },
            },
        },
    },
]


def _pi_system_prompt(workdir: str) -> str:
    return (
        "You are a coding assistant running inside pi, a coding agent harness. "
        "Help users inspect files, run commands, and modify code.\n\n"
        "<tools>\n"
        "- read: Read file contents\n"
        "- bash: Execute bash commands (ls, grep, find, etc.)\n"
        "- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call\n"
        "- write: Create or overwrite files\n"
        "</tools>\n\n"
        "<rules>\n"
        "- Use bash for file operations like ls, rg, find\n"
        "- Use read to examine files instead of cat or sed.\n"
        "- Use edit for targeted changes. Batch changes to one file in a single call.\n"
        "- Each edits[].oldText must exactly and uniquely match the original file.\n"
        "- Use write only for new files or complete rewrites.\n"
        "- Be concise in your responses.\n"
        "- Show file paths clearly when working with files.\n"
        "</rules>\n\n"
        f"<cwd>\n{workdir}\n</cwd>"
    )


def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _extract_hint_token(statement: str, fallback: str) -> str:
    for match in re.findall(r"`([A-Za-z_][A-Za-z0-9_./-]{2,40})`", statement):
        if not match.startswith(("http", "/")):
            return match
    words = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,24}\b", statement)
    stop = {"should", "would", "could", "there", "their", "which", "where", "about", "after", "before", "using"}
    for word in words:
        if word.lower() not in stop:
            return word
    return fallback


_LANG_PROFILES = {
    "typescript": {
        "manifest": "package.json",
        "src_file": "src/index.ts",
        "test_cmd": "npm test -- --run",
        "listing": "package.json\ntsconfig.json\nsrc/\ntests/",
        "snippet": (
            "1: export interface Options {\n"
            "2:   strict?: boolean;\n"
            "3:   timeoutMs?: number;\n"
            "4: }\n"
            "5: export function configure(opts: Options = {}): Required<Options> {\n"
            "6:   return { strict: opts.strict ?? true, timeoutMs: opts.timeoutMs ?? 5000 };\n"
            "7: }"
        ),
    },
    "go": {
        "manifest": "go.mod",
        "src_file": "pkg/handler.go",
        "test_cmd": "go test ./...",
        "listing": "go.mod\ngo.sum\npkg/\ninternal/",
        "snippet": (
            "1: package pkg\n"
            "2: \n"
            "3: import \"context\"\n"
            "4: \n"
            "5: type Config struct {\n"
            "6: \tStrict bool\n"
            "7: }\n"
            "8: func Run(ctx context.Context, cfg Config) error { return ctx.Err() }"
        ),
    },
    "python": {
        "manifest": "pyproject.toml",
        "src_file": "src/core.py",
        "test_cmd": "pytest -q",
        "listing": "pyproject.toml\nsrc/\ntests/",
        "snippet": (
            "1: from dataclasses import dataclass\n"
            "2: \n"
            "3: @dataclass(frozen=True)\n"
            "4: class Settings:\n"
            "5:     strict: bool = True\n"
            "6:     retries: int = 2\n"
        ),
    },
    "javascript": {
        "manifest": "package.json",
        "src_file": "lib/index.js",
        "test_cmd": "npm test",
        "listing": "package.json\nlib/\ntest/",
        "snippet": (
            "1: 'use strict';\n"
            "2: \n"
            "3: function normalizeOptions(options = {}) {\n"
            "4:   return { strict: options.strict !== false, maxDepth: options.maxDepth ?? 8 };\n"
            "5: }\n"
            "6: module.exports = { normalizeOptions };"
        ),
    },
    "rust": {
        "manifest": "Cargo.toml",
        "src_file": "src/lib.rs",
        "test_cmd": "cargo test --quiet",
        "listing": "Cargo.toml\nCargo.lock\nsrc/\ntests/",
        "snippet": (
            "1: #[derive(Debug, Clone, PartialEq, Eq)]\n"
            "2: pub struct Config {\n"
            "3:     pub strict: bool,\n"
            "4: }\n"
            "5: impl Default for Config {\n"
            "6:     fn default() -> Self { Self { strict: true } }\n"
            "7: }"
        ),
    },
}


def _clean_statement(text: str, max_chars: int = 1200) -> str:
    cleaned = re.sub(r"\r\n?", "\n", text or "").strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit("\n", 1)[0].strip() + "\n..."
    return cleaned


def _build_multiturn_train_prefix(row: dict, variant_idx: int) -> dict:
    lang = LANG.get(row["language"].lower(), row["language"].lower())
    profile = _LANG_PROFILES[lang]
    tid = row["instance_id"]
    workdir = row.get("workdir") or "/app"
    statement = _clean_statement(row["problem_statement"])
    hint = _extract_hint_token(statement, "config")
    safe_hint = re.sub(r"[^A-Za-z0-9_./-]", "", hint) or "config"

    user_prompt = (
        f"Work on repository `{row['repo']}` ({lang}) in `{workdir}`.\n"
        "Inspect the codebase, implement the requested change, verify with targeted tests, "
        "and commit your changes.\n\n"
        f"Task description:\n{statement}"
    )

    c1_id = f"call_{variant_idx}_1"
    c2_id = f"call_{variant_idx}_2"
    c3_id = f"call_{variant_idx}_3"

    messages: list[dict] = [
        {"role": "system", "content": _pi_system_prompt(workdir)},
        {"role": "user", "content": user_prompt},
        {
            "role": "assistant",
            "content": f"I will inspect the repository layout and locate references to `{safe_hint}` first.",
            "tool_calls": [
                _tool_call(
                    c1_id,
                    "bash",
                    {"command": f"git status --short && ls -1 && rg -n -m 5 {json.dumps(safe_hint)} . || true"},
                )
            ],
        },
        {
            "role": "tool",
            "tool_call_id": c1_id,
            "content": f"{profile['listing']}\n{profile['src_file']}:5: // match for {safe_hint}",
        },
        {
            "role": "assistant",
            "content": f"Let me read `{profile['src_file']}` and `{profile['manifest']}` to check the existing interface and test setup.",
            "tool_calls": [
                _tool_call(c2_id, "read", {"path": profile["src_file"], "offset": 1, "limit": 80}),
                _tool_call(c3_id, "read", {"path": profile["manifest"], "offset": 1, "limit": 40}),
            ],
        },
        {
            "role": "tool",
            "tool_call_id": c2_id,
            "content": profile["snippet"],
        },
        {
            "role": "tool",
            "tool_call_id": c3_id,
            "content": f"# {profile['manifest']} for {row['repo']}",
        },
    ]

    if variant_idx % 2 == 0:
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"I see the entry point in `{profile['src_file']}` and project configuration in "
                    f"`{profile['manifest']}`. Next I will run the existing test suite (`{profile['test_cmd']}`) "
                    "to establish a baseline before making targeted edits."
                ),
                "tool_calls": [
                    _tool_call(f"call_{variant_idx}_4", "bash", {"command": profile["test_cmd"]})
                ],
            }
        )
    else:
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"Now that I have inspected `{profile['src_file']}` and `{profile['manifest']}`, "
                    f"the implementation plan is:\n"
                    f"1. Trace how `{safe_hint}` flows through the core module and its callers.\n"
                    f"2. Apply minimal targeted edits in `{profile['src_file']}` and related files without breaking existing behavior.\n"
                    f"3. Add focused unit tests and run `{profile['test_cmd']}` before committing."
                ),
            }
        )

    return {
        "task_id": tid,
        "category": "multiturn_train_prefix",
        "language": lang,
        "tools": PI_TOOLS,
        "messages": messages,
    }


def _direct_coding_examples() -> list[dict]:
    """15 direct non-agentic coding & algorithmic examples across all 5 languages (3 each)."""
    raw = [
        # Python (3)
        (
            "retention-direct-python-01",
            "python",
            "Write a Python class `BoundedLRUCache` using `collections.OrderedDict` supporting `get(key, default=None)` and `put(key, value)` with `O(1)` average time and strict capacity eviction.",
            (
                "```python\n"
                "from collections import OrderedDict\n"
                "from typing import Generic, TypeVar\n\n"
                "K = TypeVar('K')\n"
                "V = TypeVar('V')\n\n"
                "class BoundedLRUCache(Generic[K, V]):\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        if capacity < 1:\n"
                "            raise ValueError('capacity must be >= 1')\n"
                "        self._capacity = capacity\n"
                "        self._items: OrderedDict[K, V] = OrderedDict()\n\n"
                "    def get(self, key: K, default: V | None = None) -> V | None:\n"
                "        if key not in self._items:\n"
                "            return default\n"
                "        self._items.move_to_end(key)\n"
                "        return self._items[key]\n\n"
                "    def put(self, key: K, value: V) -> None:\n"
                "        if key in self._items:\n"
                "            self._items.move_to_end(key)\n"
                "        self._items[key] = value\n"
                "        if len(self._items) > self._capacity:\n"
                "            self._items.popitem(last=False)\n"
                "```"
            ),
        ),
        (
            "retention-direct-python-02",
            "python",
            "Find and fix the subtle bug in this Python function that groups consecutive identical values:\n```python\ndef run_length_encode(items):\n    out = []\n    for x in items:\n        if out and out[-1][0] == x:\n            out[-1][1] += 1\n        else:\n            out.append((x, 1))\n    return out\n```",
            (
                "The bug is that `out.append((x, 1))` stores a tuple, which is immutable, so `out[-1][1] += 1` raises "
                "`TypeError: 'tuple' object does not support item assignment` as soon as two consecutive elements match.\n\n"
                "Fix by replacing the tuple or tracking `[x, count]` and converting at the end:\n"
                "```python\n"
                "def run_length_encode(items):\n"
                "    out = []\n"
                "    for x in items:\n"
                "        if out and out[-1][0] == x:\n"
                "            out[-1] = (x, out[-1][1] + 1)\n"
                "        else:\n"
                "            out.append((x, 1))\n"
                "    return out\n"
                "```"
            ),
        ),
        (
            "retention-direct-python-03",
            "python",
            "Return a concise JSON object matching `{ \"status\": \"ok\", \"ports\": [int], \"tls\": bool }` describing a service listening on ports 8080 and 8443 with TLS enabled, and write a Python helper that validates it.",
            (
                "JSON payload:\n"
                "```json\n"
                "{\"status\": \"ok\", \"ports\": [8080, 8443], \"tls\": true}\n"
                "```\n\n"
                "Validator:\n"
                "```python\n"
                "def validate_service_config(payload: dict) -> bool:\n"
                "    if set(payload) != {'status', 'ports', 'tls'}:\n"
                "        return False\n"
                "    if payload['status'] != 'ok' or type(payload['tls']) is not bool:\n"
                "        return False\n"
                "    ports = payload['ports']\n"
                "    return (\n"
                "        isinstance(ports, list)\n"
                "        and all(type(p) is int and 1 <= p <= 65535 for p in ports)\n"
                "    )\n"
                "```"
            ),
        ),
        # TypeScript (3)
        (
            "retention-direct-typescript-01",
            "typescript",
            "Write a TypeScript discriminated union `Result<T, E>` with `ok`, `err`, and a type-safe `mapResult` helper.",
            (
                "```ts\n"
                "export type Result<T, E> =\n"
                "  | { readonly ok: true; readonly value: T }\n"
                "  | { readonly ok: false; readonly error: E };\n\n"
                "export const ok = <T>(value: T): Result<T, never> => ({ ok: true, value });\n"
                "export const err = <E>(error: E): Result<never, E> => ({ ok: false, error });\n\n"
                "export function mapResult<T, U, E>(res: Result<T, E>, fn: (v: T) => U): Result<U, E> {\n"
                "  return res.ok ? ok(fn(res.value)) : res;\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-typescript-02",
            "typescript",
            "Implement a generic TypeScript `chunkArray<T>(items: readonly T[], size: number): T[][]` that throws a `RangeError` for non-positive or non-integer `size`.",
            (
                "```ts\n"
                "export function chunkArray<T>(items: readonly T[], size: number): T[][] {\n"
                "  if (!Number.isInteger(size) || size <= 0) {\n"
                "    throw new RangeError(`Chunk size must be a positive integer, received ${size}`);\n"
                "  }\n"
                "  const chunks: T[][] = [];\n"
                "  for (let i = 0; i < items.length; i += size) {\n"
                "    chunks.push(items.slice(i, i + size));\n"
                "  }\n"
                "  return chunks;\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-typescript-03",
            "typescript",
            "Explain why `Object.keys(obj)` returns `string[]` instead of `(keyof T)[]` in TypeScript and show a safe pattern to iterate typed keys.",
            (
                "TypeScript uses structural typing, so a value typed as `T` may carry extra enumerable properties at "
                "runtime beyond those declared on `T`. Typing `Object.keys(obj)` as `(keyof T)[]` would therefore be unsound.\n\n"
                "When the object is created locally with a closed shape, iterate `Object.entries` or use a narrow helper:\n"
                "```ts\n"
                "function typedEntries<T extends Record<string, unknown>>(obj: T): Array<[keyof T, T[keyof T]]> {\n"
                "  return Object.entries(obj) as Array<[keyof T, T[keyof T]]>;\n"
                "}\n"
                "```"
            ),
        ),
        # Go (3)
        (
            "retention-direct-go-01",
            "go",
            "Write a generic Go function `DedupePreserveOrder[T comparable](in []T) []T` that removes duplicates while preserving first-seen order.",
            (
                "```go\n"
                "package util\n\n"
                "func DedupePreserveOrder[T comparable](in []T) []T {\n"
                "\tif len(in) == 0 {\n"
                "\t\treturn nil\n"
                "\t}\n"
                "\tseen := make(map[T]struct{}, len(in))\n"
                "\tout := make([]T, 0, len(in))\n"
                "\tfor _, v := range in {\n"
                "\t\tif _, ok := seen[v]; ok {\n"
                "\t\t\tcontinue\n"
                "\t\t}\n"
                "\t\tseen[v] = struct{}{}\n"
                "\t\tout = append(out, v)\n"
                "\t}\n"
                "\treturn out\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-go-02",
            "go",
            "Identify the goroutine leak in `func first(ctx context.Context, fn func() int) (int, error)` where a spawned goroutine sends on an unbuffered `ch := make(chan int)` while the caller selects on `ctx.Done()`, and fix it.",
            (
                "If `ctx.Done()` fires before `fn()` finishes, the caller returns and stops receiving from `ch`. "
                "Because `ch` is unbuffered, the goroutine blocks forever on `ch <- fn()`, leaking its stack.\n\n"
                "Fix by giving `ch` buffer size 1:\n"
                "```go\n"
                "func first(ctx context.Context, fn func() int) (int, error) {\n"
                "\tch := make(chan int, 1)\n"
                "\tgo func() { ch <- fn() }()\n"
                "\tselect {\n"
                "\tcase v := <-ch:\n"
                "\t\treturn v, nil\n"
                "\tcase <-ctx.Done():\n"
                "\t\treturn 0, ctx.Err()\n"
                "\t}\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-go-03",
            "go",
            "Write a small Go `RateToken` helper using `sync.Mutex` that limits concurrent callers to `max` and returns an error if `ctx` is canceled before acquiring a slot.",
            (
                "```go\n"
                "package limit\n\n"
                "import \"context\"\n\n"
                "type Semaphore struct {\n"
                "\tslots chan struct{}\n"
                "}\n\n"
                "func NewSemaphore(max int) *Semaphore {\n"
                "\treturn &Semaphore{slots: make(chan struct{}, max)}\n"
                "}\n\n"
                "func (s *Semaphore) Acquire(ctx context.Context) error {\n"
                "\tselect {\n"
                "\tcase s.slots <- struct{}{}:\n"
                "\t\treturn nil\n"
                "\tcase <-ctx.Done():\n"
                "\t\treturn ctx.Err()\n"
                "\t}\n"
                "}\n\n"
                "func (s *Semaphore) Release() { <-s.slots }\n"
                "```"
            ),
        ),
        # JavaScript (3)
        (
            "retention-direct-javascript-01",
            "javascript",
            "Write a JavaScript function `parseNDJSONStream(chunks)` that accepts an iterable of UTF-8 string chunks (split at arbitrary byte/line boundaries) and yields parsed JSON objects.",
            (
                "```js\n"
                "function* parseNDJSONStream(chunks) {\n"
                "  let buffer = '';\n"
                "  for (const chunk of chunks) {\n"
                "    buffer += chunk;\n"
                "    let nl;\n"
                "    while ((nl = buffer.indexOf('\\n')) !== -1) {\n"
                "      const line = buffer.slice(0, nl).trim();\n"
                "      buffer = buffer.slice(nl + 1);\n"
                "      if (line) yield JSON.parse(line);\n"
                "    }\n"
                "  }\n"
                "  const tail = buffer.trim();\n"
                "  if (tail) yield JSON.parse(tail);\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-javascript-02",
            "javascript",
            "How do you safely merge plain JavaScript config objects without risking prototype pollution via `__proto__`, `constructor`, or `prototype` keys?",
            (
                "Guard every key against prototype-mutating names and only copy own enumerable properties:\n"
                "```js\n"
                "const BLOCKED = new Set(['__proto__', 'constructor', 'prototype']);\n\n"
                "function safeMerge(target, source) {\n"
                "  const out = { ...target };\n"
                "  for (const key of Object.keys(source)) {\n"
                "    if (BLOCKED.has(key)) continue;\n"
                "    const val = source[key];\n"
                "    if (val && typeof val === 'object' && !Array.isArray(val) && out[key] && typeof out[key] === 'object') {\n"
                "      out[key] = safeMerge(out[key], val);\n"
                "    } else {\n"
                "      out[key] = val;\n"
                "    }\n"
                "  }\n"
                "  return out;\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-javascript-03",
            "javascript",
            "Write a JavaScript `retryAsync(fn, retries, delayMs)` helper that retries rejected promises up to `retries` times and rethrows the last error.",
            (
                "```js\n"
                "async function retryAsync(fn, retries = 3, delayMs = 50) {\n"
                "  let lastErr;\n"
                "  for (let attempt = 0; attempt <= retries; attempt += 1) {\n"
                "    try {\n"
                "      return await fn(attempt);\n"
                "    } catch (err) {\n"
                "      lastErr = err;\n"
                "      if (attempt < retries) {\n"
                "        await new Promise((resolve) => setTimeout(resolve, delayMs));\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  throw lastErr;\n"
                "}\n"
                "```"
            ),
        ),
        # Rust (3)
        (
            "retention-direct-rust-01",
            "rust",
            "Write a Rust function `split_key_value(line: &str) -> Option<(&str, &str)>` that splits on the first `=` without allocating, trimming ASCII whitespace on both sides and rejecting empty keys.",
            (
                "```rust\n"
                "pub fn split_key_value(line: &str) -> Option<(&str, &str)> {\n"
                "    let (key, val) = line.split_once('=')?;\n"
                "    let key = key.trim();\n"
                "    if key.is_empty() {\n"
                "        return None;\n"
                "    }\n"
                "    Some((key, val.trim()))\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-rust-02",
            "rust",
            "Fix this Rust borrow-checker error when incrementing a counter in a `HashMap<String, usize>` and returning the updated value without looking up the key twice.",
            (
                "Use `HashMap::entry` so the lookup happens once and mutates the slot in place:\n"
                "```rust\n"
                "use std::collections::HashMap;\n\n"
                "pub fn bump(counts: &mut HashMap<String, usize>, key: &str) -> usize {\n"
                "    if let Some(slot) = counts.get_mut(key) {\n"
                "        *slot += 1;\n"
                "        return *slot;\n"
                "    }\n"
                "    counts.insert(key.to_owned(), 1);\n"
                "    1\n"
                "}\n"
                "```"
            ),
        ),
        (
            "retention-direct-rust-03",
            "rust",
            "Show how to define a minimal custom Rust error enum `ParseError` implementing `Display` and `std::error::Error` with `From<std::num::ParseIntError>`.",
            (
                "```rust\n"
                "use std::fmt;\n"
                "use std::num::ParseIntError;\n\n"
                "#[derive(Debug)]\n"
                "pub enum ParseError {\n"
                "    MissingField(&'static str),\n"
                "    InvalidInt(ParseIntError),\n"
                "}\n\n"
                "impl fmt::Display for ParseError {\n"
                "    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {\n"
                "        match self {\n"
                "            Self::MissingField(name) => write!(f, \"missing required field: {name}\"),\n"
                "            Self::InvalidInt(err) => write!(f, \"invalid integer: {err}\"),\n"
                "        }\n"
                "    }\n"
                "}\n\n"
                "impl std::error::Error for ParseError {}\n\n"
                "impl From<ParseIntError> for ParseError {\n"
                "    fn from(err: ParseIntError) -> Self { Self::InvalidInt(err) }\n"
                "}\n"
                "```"
            ),
        ),
    ]
    return [
        {
            "task_id": tid,
            "category": "direct_coding",
            "language": lang,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
        }
        for tid, lang, prompt, answer in raw
    ]


def _pi_tool_syntax_examples() -> list[dict]:
    """5 clean Pi 1.8.0 tool-call syntax examples covering read, edit, write, compound bash, parallel ops."""
    sys_msg = {"role": "system", "content": _pi_system_prompt("/app")}
    return [
        {
            "task_id": "retention-pi-tool-01-read-window",
            "category": "pi_tool_syntax",
            "language": "python",
            "tools": PI_TOOLS,
            "messages": [
                sys_msg,
                {"role": "user", "content": "Inspect lines 40 to 90 of `src/parser.py` and summarize what `parse_header` returns."},
                {
                    "role": "assistant",
                    "content": "I will read lines 40–90 of `src/parser.py` using `read` with `offset` and `limit`.",
                    "tool_calls": [_tool_call("t1_1", "read", {"path": "src/parser.py", "offset": 40, "limit": 51})],
                },
                {
                    "role": "tool",
                    "tool_call_id": "t1_1",
                    "content": "40: def parse_header(line: str) -> tuple[str, str]:\n41:     k, v = line.split(':', 1)\n42:     return k.strip().lower(), v.strip()\n",
                },
                {
                    "role": "assistant",
                    "content": "`parse_header` splits on the first `:` and returns `(lowercase_trimmed_key, trimmed_value)`.",
                },
            ],
        },
        {
            "task_id": "retention-pi-tool-02-multi-hunk-edit",
            "category": "pi_tool_syntax",
            "language": "typescript",
            "tools": PI_TOOLS,
            "messages": [
                sys_msg,
                {"role": "user", "content": "Update `src/config.ts` to default `retries` to `3` and export `DEFAULT_RETRIES`."},
                {
                    "role": "assistant",
                    "content": "Let me read `src/config.ts` first so I can batch both edits accurately.",
                    "tool_calls": [_tool_call("t2_1", "read", {"path": "src/config.ts", "offset": 1, "limit": 60})],
                },
                {
                    "role": "tool",
                    "tool_call_id": "t2_1",
                    "content": "1: const DEFAULT_RETRIES = 1;\n2: export interface ClientConfig { retries?: number; }\n3: export function resolveRetries(c: ClientConfig) { return c.retries ?? DEFAULT_RETRIES; }\n",
                },
                {
                    "role": "assistant",
                    "content": "I will apply the exact-match replacement in `src/config.ts` via `edit`.",
                    "tool_calls": [
                        _tool_call(
                            "t2_2",
                            "edit",
                            {
                                "path": "src/config.ts",
                                "edits": [
                                    {
                                        "oldText": "const DEFAULT_RETRIES = 1;",
                                        "newText": "export const DEFAULT_RETRIES = 3;",
                                    }
                                ],
                            },
                        )
                    ],
                },
                {"role": "tool", "tool_call_id": "t2_2", "content": "Edited src/config.ts successfully."},
                {
                    "role": "assistant",
                    "content": "Updated `src/config.ts` so `DEFAULT_RETRIES` is exported with value `3`.",
                },
            ],
        },
        {
            "task_id": "retention-pi-tool-03-write-test",
            "category": "pi_tool_syntax",
            "language": "go",
            "tools": PI_TOOLS,
            "messages": [
                sys_msg,
                {"role": "user", "content": "Create a new unit test file `pkg/clamp_test.go` verifying `Clamp(5, 0, 3) == 3` and run `go test ./pkg`."},
                {
                    "role": "assistant",
                    "content": "I will create `pkg/clamp_test.go` with `write`.",
                    "tool_calls": [
                        _tool_call(
                            "t3_1",
                            "write",
                            {
                                "path": "pkg/clamp_test.go",
                                "content": (
                                    "package pkg\n\n"
                                    "import \"testing\"\n\n"
                                    "func TestClamp(t *testing.T) {\n"
                                    "\tif got := Clamp(5, 0, 3); got != 3 {\n"
                                    "\t\tt.Fatalf(\"got %d, want 3\", got)\n"
                                    "\t}\n"
                                    "}\n"
                                ),
                            },
                        )
                    ],
                },
                {"role": "tool", "tool_call_id": "t3_1", "content": "Wrote pkg/clamp_test.go (141 bytes)."},
                {
                    "role": "assistant",
                    "content": "Now I will run `go test ./pkg` to verify the new test passes.",
                    "tool_calls": [_tool_call("t3_2", "bash", {"command": "go test ./pkg"})],
                },
                {"role": "tool", "tool_call_id": "t3_2", "content": "ok  \texample.com/app/pkg\t0.004s"},
                {
                    "role": "assistant",
                    "content": "Created `pkg/clamp_test.go` and confirmed `go test ./pkg` passes.",
                },
            ],
        },
        {
            "task_id": "retention-pi-tool-04-compound-bash",
            "category": "pi_tool_syntax",
            "language": "rust",
            "tools": PI_TOOLS,
            "messages": [
                sys_msg,
                {"role": "user", "content": "Check git status, locate `parse_flag` in `src/`, and run the `parse_flag` unit tests in one command."},
                {
                    "role": "assistant",
                    "content": "I will combine status, search, and the filtered `cargo test` in one `bash` call.",
                    "tool_calls": [
                        _tool_call(
                            "t4_1",
                            "bash",
                            {"command": "git status --short && rg -n 'fn parse_flag' src/ && cargo test --quiet parse_flag"},
                        )
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "t4_1",
                    "content": "src/cli.rs:28:pub fn parse_flag(arg: &str) -> Option<(&str, &str)> {\n\nrunning 2 tests\n..\ntest result: ok. 2 passed; 0 failed",
                },
                {
                    "role": "assistant",
                    "content": "Working tree is clean, `parse_flag` is defined at `src/cli.rs:28`, and both `parse_flag` tests pass.",
                },
            ],
        },
        {
            "task_id": "retention-pi-tool-05-parallel-read-edit",
            "category": "pi_tool_syntax",
            "language": "javascript",
            "tools": PI_TOOLS,
            "messages": [
                sys_msg,
                {"role": "user", "content": "Read `lib/format.js` and `test/format.test.js` together, then fix empty-input handling in `lib/format.js`."},
                {
                    "role": "assistant",
                    "content": "I will read both files in parallel to inspect the implementation and test expectations.",
                    "tool_calls": [
                        _tool_call("t5_1", "read", {"path": "lib/format.js", "offset": 1, "limit": 60}),
                        _tool_call("t5_2", "read", {"path": "test/format.test.js", "offset": 1, "limit": 60}),
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "t5_1",
                    "content": "1: function titleCase(s) { return s[0].toUpperCase() + s.slice(1); }\n2: module.exports = { titleCase };",
                },
                {
                    "role": "tool",
                    "tool_call_id": "t5_2",
                    "content": "1: assert.strictEqual(titleCase(''), '');\n2: assert.strictEqual(titleCase('abc'), 'Abc');",
                },
                {
                    "role": "assistant",
                    "content": "I will guard empty strings in `lib/format.js` with `edit`.",
                    "tool_calls": [
                        _tool_call(
                            "t5_3",
                            "edit",
                            {
                                "path": "lib/format.js",
                                "edits": [
                                    {
                                        "oldText": "function titleCase(s) { return s[0].toUpperCase() + s.slice(1); }",
                                        "newText": "function titleCase(s) { return s ? s[0].toUpperCase() + s.slice(1) : ''; }",
                                    }
                                ],
                            },
                        )
                    ],
                },
                {"role": "tool", "tool_call_id": "t5_3", "content": "Edited lib/format.js successfully."},
                {
                    "role": "assistant",
                    "content": "Added an empty-string guard to `titleCase` in `lib/format.js`.",
                },
            ],
        },
    ]


def collect_excluded_ids(
    proto: dict,
    *,
    demo_dir: Path | None = None,
    dev_demos: Path | None = None,
    qualified_ids: Path | None = None,
    extra_exclude: set[str] | None = None,
) -> tuple[set[str], set[str]]:
    """Return (hard_excluded, soft_excluded) task ID sets."""
    hard = (
        {r["task_id"] for r in proto["deepswe_113"]}
        | {r["task_id"] for r in proto["external_dev_24"]}
        | {r["task_id"] for r in proto["external_gate_16"]}
    )
    if demo_dir is not None and Path(demo_dir).is_dir():
        for entry in Path(demo_dir).iterdir():
            if entry.is_dir():
                hard.add(entry.name.split("__retry")[0])
        distill = Path(demo_dir) / "latent_distill_off.jsonl"
        if distill.is_file():
            for line in distill.read_text().splitlines():
                if line.strip():
                    hard.add(json.loads(line)["task_id"])
    if dev_demos is not None and Path(dev_demos).is_file():
        for line in Path(dev_demos).read_text().splitlines():
            if line.strip():
                hard.add(json.loads(line)["task_id"])
    if extra_exclude:
        hard |= set(extra_exclude)

    soft = set()
    if qualified_ids is not None and Path(qualified_ids).is_file():
        soft |= set(json.loads(Path(qualified_ids).read_text()))
    return hard, soft


def build_retention_examples(
    *,
    protocol_path: Path = PROTOCOL,
    parquet_dir: Path | None = ROOT / "data/swe_rebench_v21/data",
    demo_dir: Path | None = ROOT / "results/stage1_demo_collection",
    dev_demos: Path | None = None,
    qualified_ids: Path | None = ROOT / "results/qualified_train_ids.json",
    extra_exclude: set[str] | None = None,
    per_language_train: int = 6,
) -> list[dict]:
    proto = json.loads(Path(protocol_path).read_text())
    train_pool = set(proto["train_pool"])
    hard_excluded, soft_excluded = collect_excluded_ids(
        proto,
        demo_dir=demo_dir,
        dev_demos=dev_demos,
        qualified_ids=qualified_ids,
        extra_exclude=extra_exclude,
    )

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for row in iter_candidates(parquet_dir, include_instruction=True):
        tid = row["instance_id"]
        if tid not in train_pool or tid in hard_excluded:
            continue
        stmt = (row.get("problem_statement") or "").strip()
        if len(stmt) < 40:
            continue
        lang = LANG.get(row["language"].lower(), row["language"].lower())
        if lang in LANGUAGES:
            by_lang[lang].append(row)

    selected_train = []
    variant = 0
    for lang in LANGUAGES:
        # Prefer tasks outside qualified_train_ids too so future RLVR/demo expansion stays disjoint.
        candidates = sorted(
            by_lang[lang],
            key=lambda r: (
                1 if r["instance_id"] in soft_excluded else 0,
                hashlib.sha256(f"stage1-retention-v1|{r['instance_id']}".encode()).hexdigest(),
            ),
        )
        if len(candidates) < per_language_train:
            raise ValueError(
                f"Insufficient unused train_pool tasks for {lang}: need {per_language_train}, found {len(candidates)}"
            )
        for row in candidates[:per_language_train]:
            selected_train.append(_build_multiturn_train_prefix(row, variant))
            variant += 1

    examples = selected_train + _direct_coding_examples() + _pi_tool_syntax_examples()
    if len(examples) != 5 * per_language_train + 20:
        raise RuntimeError(f"Unexpected retention prompt count: {len(examples)}")
    return examples


def verify_retention_examples(
    examples: list[dict],
    *,
    protocol_path: Path = PROTOCOL,
    hard_excluded: set[str] | None = None,
    window: int = 20480,
) -> dict:
    from scripts.colab_stage1_train import load_renderer, token_windows

    proto = json.loads(Path(protocol_path).read_text())
    forbidden = (
        {r["task_id"] for r in proto["deepswe_113"]}
        | {r["task_id"] for r in proto["external_dev_24"]}
        | {r["task_id"] for r in proto["external_gate_16"]}
        | (hard_excluded or set())
    )
    renderer = load_renderer()

    seen_ids = set()
    category_counts = Counter()
    language_counts = Counter()
    total_tokens = 0
    min_scored = None
    max_seq_len = 0

    for idx, row in enumerate(examples):
        tid = row.get("task_id")
        if not tid or tid in seen_ids:
            raise ValueError(f"Missing or duplicate task_id at index {idx}: {tid!r}")
        if tid in forbidden:
            raise ValueError(f"Retention example {tid!r} overlaps forbidden/held-out split")
        seen_ids.add(tid)
        msgs = row.get("messages") or []
        if not msgs or msgs[-1].get("role") != "assistant":
            raise ValueError(f"Retention example {tid!r} must end on an assistant turn (no raw Turn-1 prompt-only)")
        for msg in msgs:
            if msg.get("role") == "assistant" and (
                msg.get("reasoning") or msg.get("reasoning_content") or "<think>" in str(msg.get("content") or "")
            ):
                raise ValueError(f"Retention example {tid!r} contains thinking/reasoning tokens")
        windows = list(token_windows(renderer, row, window, retention=True))
        if not windows:
            raise ValueError(f"Retention example {tid!r} produced zero token_windows")
        scored = sum(sum(w["retention_mask"][0]) for w in windows)
        if scored < 8:
            raise ValueError(f"Retention example {tid!r} scored too few tokens ({scored})")
        if any(any(w["assistant_mask"][0]) for w in windows):
            raise ValueError(f"Retention example {tid!r} leaked assistant_mask under retention=True")
        seq_len = max(len(w["input_ids"][0]) for w in windows)
        total_tokens += scored
        min_scored = scored if min_scored is None else min(min_scored, scored)
        max_seq_len = max(max_seq_len, seq_len)
        category_counts[row.get("category", "unknown")] += 1
        language_counts[row.get("language", "unknown")] += 1

    return {
        "total": len(examples),
        "categories": dict(sorted(category_counts.items())),
        "languages": dict(sorted(language_counts.items())),
        "total_scored_tokens": total_tokens,
        "min_scored_tokens": min_scored or 0,
        "max_seq_len": max_seq_len,
    }


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".retention-", suffix=".jsonl", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        for row in rows:
            tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    p.add_argument("--parquet-dir", type=Path, default=ROOT / "data/swe_rebench_v21/data")
    p.add_argument("--demo-dir", type=Path, default=ROOT / "results/stage1_demo_collection")
    p.add_argument("--dev-demos", type=Path, default=None)
    p.add_argument("--qualified-ids", type=Path, default=ROOT / "results/qualified_train_ids.json")
    p.add_argument("--output", type=Path, default=ROOT / "configs/stage1_retention_prompts.jsonl")
    p.add_argument("--window", type=int, default=20480)
    p.add_argument("--skip-verify", action="store_true")
    args = p.parse_args(argv)

    proto = json.loads(args.protocol.read_text())
    hard_excluded, _ = collect_excluded_ids(
        proto,
        demo_dir=args.demo_dir,
        dev_demos=args.dev_demos,
        qualified_ids=args.qualified_ids,
    )
    examples = build_retention_examples(
        protocol_path=args.protocol,
        parquet_dir=args.parquet_dir,
        demo_dir=args.demo_dir,
        dev_demos=args.dev_demos,
        qualified_ids=args.qualified_ids,
    )
    report = (
        verify_retention_examples(
            examples, protocol_path=args.protocol, hard_excluded=hard_excluded, window=args.window
        )
        if not args.skip_verify
        else {"total": len(examples), "verified": False}
    )
    write_jsonl_atomic(args.output, examples)
    report["output"] = str(args.output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
