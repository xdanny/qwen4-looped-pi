"""Host-side Pi with the four native tools bound to an offline Podman task and a separate verifier."""

import hashlib
import hmac
import json
import math
import os
import secrets
import signal
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import error, parse, request

from .colab_ledger import atomic_json

from .data_pipeline import ROOT

PI = ROOT / ".tools/pi/node_modules/.bin/pi"
TOOLS = {"read", "bash", "edit", "write"}


@dataclass(frozen=True)
class EpisodeBudget:
    max_episode_tokens: int | None = 24576
    max_turns: int | None = 64
    max_output_tokens_per_call: int = 8192
    max_context_tokens: int = 65536
    max_primitive_ops: int | None = 64
    agent_seconds: int = 3600
    verifier_seconds: int = 1800

    def __post_init__(self):
        if any(v is not None and (type(v) is not int or v <= 0) for v in vars(self).values()):
            raise ValueError("Episode limits must be positive integers or None")

    @classmethod
    def for_effort(cls, effort):
        if effort in ("off", "none", "low"):
            return cls()
        if effort in ("high", "xhigh"):
            return cls(None, None, 32768, 131072, None, 10800, 1800)
        raise ValueError(f"Unsupported reasoning effort: {effort}")


def sampling_params(effort):
    if effort not in ("off", "none", "low", "high", "xhigh"):
        raise ValueError("Unsupported reasoning effort")
    thinking = effort not in ("off", "none")
    return dict(
        temperature=1.0 if thinking else 0.7,
        top_p=0.95 if thinking else 0.8,
        top_k=20,
        presence_penalty=0.0 if thinking else 1.5,
        repetition_penalty=1.0,
    )


class EpisodeStop(Exception):
    def __init__(self, kind, detail):
        super().__init__(detail)
        self.kind = kind


def _token_id(logprob):
    token = logprob.get("token", "")
    if token.startswith("token_id:"):
        return int(token.split(":", 1)[1])
    return logprob.get("token_id")


def _parse_completion(raw, streaming):
    if streaming:
        frames = [line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")]
        if not frames or frames[-1] != b"[DONE]":
            raise ValueError("Incomplete upstream event stream")
        chunks = [json.loads(frame) for frame in frames[:-1]]
    else:
        chunks = [json.loads(raw)]
    text, reasoning, logs, ids, greedy, calls = [], [], [], [], [], {}
    prompt_ids, finish, usage = None, None, None
    for chunk in chunks:
        if "error" in chunk:
            raise ValueError(f"Upstream completion error: {chunk['error']}")
        if chunk.get("prompt_token_ids") is not None:
            prompt_ids = chunk["prompt_token_ids"]
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("Only single-completion turns are supported")
            message = choice.get("delta") or choice.get("message") or {}
            text.append(message.get("content") or "")
            reasoning.append(message.get("reasoning_content") or message.get("reasoning") or "")
            for i, call in enumerate(message.get("tool_calls") or []):
                dest = calls.setdefault(
                    call.get("index", i),
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                dest["id"] += call.get("id") or ""
                for key in ("name", "arguments"):
                    dest["function"][key] += (call.get("function") or {}).get(key) or ""
            dist = (choice.get("logprobs") or {}).get("content") or []
            logs.extend(x["logprob"] for x in dist)
            for x in dist:
                alternatives = x.get("top_logprobs") or []
                greedy.append(
                    _token_id(max(alternatives, key=lambda a: a["logprob"])) if alternatives else None
                )
            ids.extend(
                choice.get("token_ids")
                if choice.get("token_ids") is not None
                else [_token_id(x) for x in dist]
            )
            finish = choice.get("finish_reason") or finish
    if not usage or not finish:
        raise ValueError("Upstream response omitted final usage or finish reason")
    n = usage["completion_tokens"]
    if type(n) is not int or n < 0:
        raise ValueError("Invalid completion token count")
    replay = (
        len(logs) == len(ids) == n
        and n > 0
        and all(type(i) is int and i >= 0 for i in ids)
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in logs)
    )
    return dict(
        text="".join(text),
        reasoning="".join(reasoning),
        tool_calls=[calls[k] for k in sorted(calls)],
        prompt_token_ids=prompt_ids,
        sampled_token_ids=ids,
        chosen_logprobs=logs,
        greedy_ids=greedy,
        replay_ready=replay,
        usage=usage,
        finish_reason=finish,
    )


class TrajectoryTapProxy:
    """One loopback listener per episode. Preserve the upstream SSE/JSON bytes provided to Pi."""

    def __init__(
        self,
        upstream,
        model,
        *,
        effort="off",
        budget=None,
        sampling=None,
        seed=0,
        policy="",
        trajectory_path=None,
        api_key=None,
        require_bridge=False,
    ):
        parsed = parse.urlsplit(upstream)
        is_loopback = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        is_auth_tunnel = (
            parsed.scheme == "https"
            and bool(api_key)
            and bool(parsed.hostname)
            and parsed.hostname.endswith(".trycloudflare.com")
        )
        if (
            parsed.scheme not in ("http", "https")
            or not (is_loopback or is_auth_tunnel)
            or parsed.path.rstrip("/") != "/v1"
            or parsed.query
            or parsed.fragment
            or parsed.username
        ):
            raise ValueError("Use the loopback /v1 endpoint of the SSH tunnel or authenticated HTTPS tunnel")
        self.upstream = upstream.rstrip("/")
        self.model, self.effort, self.seed, self.policy = model, effort, seed, policy
        self.budget = budget or EpisodeBudget.for_effort(effort)
        self.sampling = sampling_params(effort)
        if sampling:
            if sampling.keys() - self.sampling.keys():
                raise ValueError("Unknown sampling transform")
            self.sampling.update(sampling)
        self.api_key = api_key
        self.client_key = secrets.token_urlsafe(24)
        self.bridge_key = secrets.token_urlsafe(24) if require_bridge else None
        self.path = Path(trajectory_path) if trajectory_path else None
        self.turns, self.completion_tokens, self.primitive_ops = [], 0, 0
        self.stop_reason = self.stop_detail = None
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.server = None

    def __enter__(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def answer(self, code, body, mime="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path != "/v1/chat/completions" or not hmac.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + proxy.client_key
                ):
                    return self.answer(403, b"{}")
                with proxy.lock:
                    try:
                        if proxy.bridge_key and not hmac.compare_digest(
                            self.headers.get("X-Pi-Bridge", ""), proxy.bridge_key
                        ):
                            raise EpisodeStop("transport_error", "Pi tool bridge did not register")
                        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                        data, mime = proxy._call(body)
                    except Exception as exc:
                        kind = exc.kind if isinstance(exc, EpisodeStop) else "transport_error"
                        proxy.stop_reason = proxy.stop_reason or kind
                        proxy.stop_detail = proxy.stop_detail or str(exc)
                        proxy._log(
                            dict(event="stop", classification=proxy.stop_reason, detail=proxy.stop_detail)
                        )
                        return self.answer(
                            400,
                            json.dumps(
                                {"error": {"message": proxy.stop_detail, "type": proxy.stop_reason}}
                            ).encode(),
                        )
                    self.answer(200, data, mime)

        self.deadline = time.monotonic() + self.budget.agent_seconds
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def _log(self, entry):
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(entry, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def _post(self, url, payload):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise EpisodeStop("timeout", "Agent wall-clock budget expired")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        try:
            with request.urlopen(req, timeout=remaining) as r:
                # A socket timeout applies per read. Enforce the absolute episode deadline on long streams.
                body = bytearray()
                while chunk := r.read1(65536):
                    if self.closed.is_set() or time.monotonic() >= self.deadline:
                        raise EpisodeStop("timeout", "Episode ended before upstream completion")
                    body.extend(chunk)
                return bytes(body), r.headers.get_content_type()
        except TimeoutError as exc:
            raise EpisodeStop("timeout", "Inference deadline expired") from exc
        except error.HTTPError as exc:
            raise EpisodeStop(
                "transport_error", f"Upstream HTTP {exc.code}: {exc.read(1024).decode(errors='replace')}"
            ) from exc

    def _call(self, incoming):
        b = self.budget
        if self.stop_reason:
            raise EpisodeStop(self.stop_reason, self.stop_detail)
        if b.max_turns is not None and len(self.turns) >= b.max_turns:
            raise EpisodeStop("turn_cap", "Maximum model calls reached")
        remaining = b.max_output_tokens_per_call
        if b.max_episode_tokens is not None:
            remaining = min(remaining, b.max_episode_tokens - self.completion_tokens)
        if remaining <= 0:
            raise EpisodeStop("token_cap", "Episode generation budget exhausted")
        if incoming.get("model") != self.model or incoming.get("n", 1) != 1:
            raise ValueError("Unexpected policy or completion count")
        tools = incoming.get("tools", [])
        if self.bridge_key and ({x["function"]["name"] for x in tools} != TOOLS or len(tools) != 4):
            raise ValueError("Pi tool schema differs from the four-tool contract")
        payload = dict(incoming)
        effort = "none" if self.effort in ("none", "off") else self.effort
        native = "off" if effort == "none" else effort
        payload.update(
            self.sampling,
            reasoning_effort=effort,
            seed=(self.seed + len(self.turns)) % 2**31,
            logprobs=True,
            top_logprobs=1,
            return_token_ids=True,
            return_tokens_as_token_ids=True,
            chat_template_kwargs={
                **(payload.get("chat_template_kwargs") or {}),
                "reasoning_effort": native,
                "enable_thinking": native != "off",
                "preserve_thinking": True,
            },
        )
        payload.pop("max_completion_tokens", None)
        if payload.get("stream"):
            payload["stream_options"] = {**(payload.get("stream_options") or {}), "include_usage": True}
        tokenize = {
            k: payload[k]
            for k in (
                "model",
                "messages",
                "tools",
                "chat_template_kwargs",
                "add_generation_prompt",
                "continue_final_message",
                "add_special_tokens",
            )
            if k in payload
        }
        start = time.monotonic()
        prefix = json.loads(self._post(self.upstream[:-3] + "/tokenize", tokenize)[0])["tokens"]
        if not prefix or any(type(i) is not int or i < 0 for i in prefix):
            raise ValueError("Invalid conditioning tokens from /tokenize")
        limit = min(remaining, b.max_context_tokens - len(prefix))
        if limit <= 0:
            raise EpisodeStop("token_cap", "Resident context exhausted")
        payload["max_tokens"] = limit
        self._log(dict(event="request", index=len(self.turns), policy=self.policy, request=payload))
        raw, mime = self._post(self.upstream + "/chat/completions", payload)
        turn = _parse_completion(raw, bool(payload.get("stream")))
        actual_prefix = turn["prompt_token_ids"]
        if (actual_prefix is not None and actual_prefix != prefix) or turn["usage"]["prompt_tokens"] != len(
            prefix
        ):
            raise ValueError("Served prompt differs from /tokenize")
        turn.update(
            index=len(self.turns),
            request=payload,
            prompt_token_ids=prefix,
            latency_s=time.monotonic() - start,
            policy=self.policy,
            sampling=dict(self.sampling),
        )
        self.turns.append(turn)
        self.completion_tokens += turn["usage"]["completion_tokens"]
        self._log(dict(event="turn", **turn))
        if turn["usage"]["completion_tokens"] and not turn["replay_ready"]:
            raise EpisodeStop(
                "transport_error", "Missing aligned sampled token IDs or behavior log-probabilities"
            )
        if turn["usage"]["completion_tokens"] > limit:
            raise EpisodeStop("transport_error", "Upstream exceeded the requested generation limit")
        ops = len(turn["tool_calls"])
        if b.max_primitive_ops is not None and self.primitive_ops + ops > b.max_primitive_ops:
            raise EpisodeStop("turn_cap", "Primitive-operation budget exhausted")
        self.primitive_ops += ops
        if turn["finish_reason"] == "length" and (
            limit == b.max_context_tokens - len(prefix)
            or (b.max_episode_tokens is not None and self.completion_tokens >= b.max_episode_tokens)
        ):
            self.stop_reason, self.stop_detail = (
                "token_cap",
                "Generation reached the episode or context limit",
            )
        return raw, mime


@dataclass(frozen=True)
class TaskSpec:
    path: Path
    task_id: str
    image: str
    base_commit: str
    workdir: str
    cpus: int
    memory_mb: int
    deep: bool
    collector: str | None
    env: dict
    tag: str
    verifier_seconds: int

    @classmethod
    def load(cls, path, *, base_commit=None, image_digest=None):
        path = Path(path).resolve()
        value = tomllib.loads((path / "task.toml").read_text())
        env = value["environment"]
        meta = value["metadata"]
        deep = value["verifier"].get("environment_mode") == "separate"
        tag = env["docker_image"]
        if deep:
            from .data_pipeline import file_sha, tree_sha

            protocol = json.loads((ROOT / "configs/eval_protocol.json").read_text())
            registered = next(r for r in protocol["deepswe_113"] if r["task_id"] == path.name)
            if (
                file_sha(path / "task.toml") != registered["manifest_sha256"]
                or file_sha(path / "instruction.md") != registered["instruction_sha256"]
                or tree_sha(path / "tests") != registered["verifier_sha256"]
                or (image_digest is not None and image_digest != registered["digest"])
            ):
                raise ValueError("DeepSWE task or verifier differs from the frozen release")
            image_digest = registered["digest"]
            image = tag.split("@")[0].rsplit(":", 1)[0] + "@" + image_digest
            collector = value["verifier"]["collect"][0]["command"]
            base_commit = meta["base_commit_hash"]
        else:
            image, collector = tag, None
        if "@sha256:" not in image or not base_commit:
            raise ValueError("The task requires an image digest and base commit")
        return cls(
            path,
            path.name,
            image,
            base_commit,
            env.get("workdir", "/app"),
            int(env["cpus"]),
            int(env["memory_mb"]),
            deep,
            collector,
            env.get("env", {}),
            tag,
            int(value["verifier"]["timeout_sec"]),
        )

    def limits(self):
        return [
            "--network=none",
            "--http-proxy=false",
            "--cpus",
            str(self.cpus),
            "--memory",
            f"{self.memory_mb}m",
        ]


def _podman(*args, **kwargs):
    return subprocess.run(["podman", *map(str, args)], check=True, **kwargs)


def _prepare_image(spec):
    if (
        _podman(
            "info", "--format", "{{.Host.Security.Rootless}}", capture_output=True, text=True
        ).stdout.strip()
        != "true"
    ):
        raise RuntimeError("Task containers require rootless Podman")
    if subprocess.run(["podman", "image", "exists", spec.image]).returncode:
        _podman("pull", spec.image, timeout=1800)


class PodmanTaskSandbox:
    def __init__(self, spec):
        self.spec = spec
        self.name = "pi-task-" + uuid.uuid4().hex

    def __enter__(self):
        s = self.spec
        _prepare_image(s)
        env = [part for k, v in s.env.items() for part in ("--env", f"{k}={v}")]
        try:
            _podman(
                "run",
                "--detach",
                "--pull=never",
                "--name",
                self.name,
                *s.limits(),
                *env,
                "--workdir",
                s.workdir,
                "--entrypoint",
                "sleep",
                s.image,
                "infinity",
                capture_output=True,
                timeout=120,
            )
            head = self.exec("git", "-c", f"safe.directory={s.workdir}", "rev-parse", "HEAD").decode().strip()
            if head != s.base_commit:
                raise ValueError("Task worktree HEAD differs from its pinned base commit")
            if not s.deep:
                # Some distributed images already contain untracked build artifacts. Capture their
                # starting tree without changing the agent's real index or HEAD.
                self.initial_tree = (
                    self.exec(
                        "bash",
                        "-ec",
                        'git config --global --add safe.directory "$PWD"; tmp=$(mktemp -d); '
                        """trap 'rm -rf -- "$tmp"' EXIT; export GIT_INDEX_FILE="$tmp/index"; """
                        "git read-tree HEAD; git add -A; git write-tree",
                    )
                    .decode()
                    .strip()
                )
        except BaseException:
            self.__exit__()
            raise
        return self

    def exec(self, *args, timeout=300):
        return _podman(
            "exec", "-w", self.spec.workdir, self.name, *args, capture_output=True, timeout=timeout
        ).stdout

    def collect(self):
        self.exec(
            "bash",
            "-ec",
            'git config --global --add safe.directory "$PWD" && git add -A && '
            "if ! git diff --cached --quiet; then git -c user.name=Pi -c user.email=pi@localhost "
            '-c core.hooksPath=/dev/null commit -m "Pi submission"; fi',
        )
        head = self.exec("git", "rev-parse", "HEAD").decode().strip()
        if self.spec.collector:
            self.exec("bash", "-ec", self.spec.collector)
            patch = self.exec("cat", "/logs/artifacts/model.patch")
        else:
            patch = self.exec("git", "diff", "--binary", self.initial_tree, "HEAD")
        return head, patch

    def __exit__(self, *_):
        _podman("rm", "-f", "--ignore", self.name, capture_output=True, timeout=120)


def verify_patch(spec, patch, output, timeout=None):
    """Run the untouched release grader after the agent container has been destroyed."""
    out = Path(output).resolve()
    artifacts, logs = out / "artifacts", out / "verifier"
    artifacts.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=False)
    (artifacts / "model.patch").write_bytes(patch)
    _prepare_image(spec)
    mounts = ["-v", f"{artifacts}:/logs/artifacts:ro", "-v", f"{logs}:/logs/verifier:rw"]
    tests = spec.path / "tests"
    image = spec.image
    if spec.deep:
        digest = hashlib.sha256(image.encode())
        for file in sorted(tests.iterdir()):
            digest.update(file.name.encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest())
        tag = "localhost/pi-deepswe-verifier:" + digest.hexdigest()
        if subprocess.run(["podman", "image", "exists", tag]).returncode:
            # The release Dockerfile refers to the distributed tag. Verify the local FROM before the offline build.
            if subprocess.run(["podman", "image", "exists", spec.tag]).returncode:
                _podman("tag", image, spec.tag)
            local = _podman(
                "image", "inspect", spec.tag, "--format", "{{.Digest}}", text=True, capture_output=True
            ).stdout.strip()
            if local != image.split("@")[-1]:
                raise ValueError("Verifier Dockerfile FROM tag differs from the pinned agent image")
            _podman(
                "build",
                "--network=none",
                "--pull=never",
                "-q",
                "-t",
                tag,
                tests,
                capture_output=True,
                timeout=1800,
            )
        image, command = tag, ["bash", "/tests/test.sh"]
    else:
        mounts += ["-v", f"{tests}:/tests:ro"]
        command = [
            "bash",
            "-ec",
            'git config --global --add safe.directory "$PWD"; '
            "if test -s /logs/artifacts/model.patch; then git apply --binary /logs/artifacts/model.patch; fi; "
            "exec bash /tests/test.sh",
        ]
    name = "pi-grade-" + uuid.uuid4().hex
    try:
        with (logs / "test-stdout.txt").open("wb") as stdout:
            _podman(
                "run",
                "--rm",
                "--pull=never",
                "--name",
                name,
                *spec.limits(),
                *mounts,
                "-w",
                spec.workdir,
                image,
                *command,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                timeout=timeout or spec.verifier_seconds,
            )
    finally:
        _podman("rm", "-f", "--ignore", name, capture_output=True, timeout=120)
    if spec.deep:
        result = json.loads((logs / "reward.json").read_text())
    else:
        # The external grader initializes reward.txt to zero even if a runtime dependency fails.
        if not (logs / "report.json").is_file():
            raise ValueError(f"External verifier did not produce its report in {logs}")
        result = {"reward": int((logs / "reward.txt").read_text())}
    if type(result.get("reward")) not in (int, float) or result["reward"] not in (0, 1):
        raise ValueError("Missing binary official verifier reward")
    return result


# Use Pi's installed definitions for argument schemas, exact-match edit semantics, prompts and truncation.
# All filesystem and command operations are Podman exec calls with argv boundaries preserved.
_BRIDGE = r"""
import { spawn } from "node:child_process";
import { createReadToolDefinition, createWriteToolDefinition, createEditToolDefinition,
         createBashToolDefinition } from "@earendil-works/pi-coding-agent";
export default function(pi) {
  const box = process.env.PI_TASK_BOX, cwd = process.env.PI_TASK_CWD;
  function exec(args, { input, onData, signal, checked = true } = {}) {
    return new Promise((resolve, reject) => {
      const child = spawn("podman", ["exec", "-i", "-w", cwd, box, ...args], {
        env: JSON.parse(process.env.PI_PODMAN_ENV), signal,
        stdio: ["pipe", "pipe", "pipe"]
      });
      const chunks = [], errors = [];
      child.stdout.on("data", data => onData ? onData(data) : chunks.push(data));
      child.stderr.on("data", data => onData ? onData(data) : errors.push(data));
      child.stdin.on("error", err => { if (err.code !== "EPIPE") reject(err); });
      child.on("error", reject);
      child.on("close", code => {
        if (checked && code !== 0) reject(new Error(Buffer.concat(errors).toString() || "Podman command failed"));
        else resolve(onData ? {exitCode: code} : Buffer.concat(chunks));
      });
      child.stdin.end(input);
    });
  }
  const readFile = p => exec(["cat", "--", p]);
  const access = p => exec(["test", "-r", p]);
  const writeFile = (p, value) => exec(["sh", "-c", 'cat > "$1"', "pi-write", p], {input: value});
  const read = {readFile, access, detectImageMimeType: async p => {
    try {
      const mime = (await exec(["file", "-b", "--mime-type", "--", p])).toString().trim();
      return ["image/jpeg","image/png","image/webp","image/gif"].includes(mime) ? mime : null;
    } catch { return null; }
  }};
  const bash = {exec: (command, _cwd, {onData, signal, timeout}) => {
    const args = timeout ? ["timeout", "-k", "2", String(timeout), "bash", "-c", command] : ["bash", "-c", command];
    return exec(args, {onData, signal, checked:false});
  }};
  const tools = [
    createReadToolDefinition(cwd, {operations:read}),
    createWriteToolDefinition(cwd, {operations:{writeFile, mkdir:p=>exec(["mkdir","-p","--",p])}}),
    createEditToolDefinition(cwd, {operations:{readFile,writeFile,access}}),
    createBashToolDefinition(cwd, {operations:bash, exposeSessionEnvironment:false})
  ];
  for (const tool of tools) {
    pi.registerTool({...tool, execute:(id, args, signal, update, ctx) =>
      tool.execute(id, args, signal, update, {...ctx, cwd})});
  }
  pi.on("before_provider_headers", event => { event.headers["X-Pi-Bridge"] = process.env.PI_BRIDGE_KEY; });
  pi.on("before_agent_start", event => ({systemPrompt:event.systemPrompt.replaceAll(process.cwd(), cwd)}));
}
"""


class PiDeepSWEHarness:
    def __init__(self, upstream, model, *, pi=PI, api_key=None):
        self.upstream, self.model = upstream, model
        self.pi, self.api_key = Path(pi).absolute(), api_key
        version = subprocess.check_output([self.pi, "--version"], text=True, timeout=30).strip()
        if version != "1.8.0":
            raise ValueError(f"Expected the pinned Pi 1.8.0, found {version}")

    def _invoke(self, box, proxy, instruction, output):
        with tempfile.TemporaryDirectory(prefix="pi-controller-") as tmp:
            root = Path(tmp)
            agent = root / "agent"
            agent.mkdir()
            cwd = root / "cwd"
            cwd.mkdir()
            bridge = root / "podman-tools.ts"
            bridge.write_text(_BRIDGE)
            provider = {
                "baseUrl": proxy.url,
                "apiKey": proxy.client_key,
                "api": "openai-completions",
                "models": [
                    dict(
                        id=self.model,
                        name=self.model,
                        reasoning=True,
                        input=["text"],
                        contextWindow=proxy.budget.max_context_tokens,
                        maxTokens=proxy.budget.max_output_tokens_per_call,
                        thinkingLevelMap={"xhigh": "xhigh"},
                        compat={
                            "supportsDeveloperRole": False,
                            "supportsStore": False,
                            "supportsUsageInStreaming": True,
                            "thinkingFormat": "openai",
                            "requiresReasoningContentOnAssistantMessages": True,
                        },
                    )
                ],
            }
            atomic_json(agent / "models.json", {"providers": {"pi-loopback": provider}})
            atomic_json(
                agent / "settings.json", {"retry": {"enabled": False}, "compaction": {"enabled": False}}
            )
            env = {k: os.environ[k] for k in ("PATH", "XDG_RUNTIME_DIR", "LANG", "TMPDIR") if k in os.environ}
            env.update(
                HOME=tmp,
                PI_CODING_AGENT_DIR=str(agent),
                PI_OFFLINE="1",
                PI_SKIP_VERSION_CHECK="1",
                PI_TASK_BOX=box.name,
                PI_TASK_CWD=box.spec.workdir,
                PI_BRIDGE_KEY=proxy.bridge_key,
                PI_PODMAN_ENV=json.dumps(
                    {
                        k: os.environ[k]
                        for k in (
                            "PATH",
                            "HOME",
                            "XDG_RUNTIME_DIR",
                            "XDG_DATA_HOME",
                            "XDG_CONFIG_HOME",
                            "XDG_STATE_HOME",
                            "CONTAINERS_STORAGE_CONF",
                            "CONTAINERS_CONF",
                        )
                        if k in os.environ
                    }
                ),
            )
            args = [
                self.pi,
                "--print",
                "--mode",
                "json",
                "--no-session",
                "--offline",
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-context-files",
                "--no-prompt-templates",
                "--no-themes",
                "--no-approve",
                "--no-builtin-tools",
                "--tools",
                "read,bash,edit,write",
                "--extension",
                bridge,
                "--provider",
                "pi-loopback",
                "--model",
                self.model,
                "--thinking",
                "off" if proxy.effort == "none" else proxy.effort,
            ]
            with (output / "pi.jsonl").open("wb") as stdout, (output / "pi.stderr").open("wb") as stderr:
                proc = subprocess.Popen(
                    args,
                    stdin=subprocess.PIPE,
                    stdout=stdout,
                    stderr=stderr,
                    cwd=cwd,
                    env=env,
                    start_new_session=True,
                )
                try:
                    proc.communicate(
                        (instruction + "\n\nCommit your final changes in the task repository.").encode(),
                        timeout=max(0.01, proxy.deadline - time.monotonic()),
                    )
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    return "timeout"
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            if proxy.stop_reason:
                return proxy.stop_reason
            if proc.returncode or not proxy.turns or proxy.turns[-1]["finish_reason"] == "tool_calls":
                return "transport_error"
            return None

    def run(
        self, spec, output, *, effort="off", budget=None, sampling=None, seed=0, policy="", metadata=None
    ):
        out = Path(output).resolve()
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(f"Trial directory must be fresh: {out}")
        start = time.monotonic()
        budget = budget or EpisodeBudget.for_effort(effort)
        with PodmanTaskSandbox(spec) as box:
            with TrajectoryTapProxy(
                self.upstream,
                self.model,
                effort=effort,
                budget=budget,
                sampling=sampling,
                seed=seed,
                policy=policy,
                trajectory_path=out / "trajectory.jsonl",
                api_key=self.api_key,
                require_bridge=True,
            ) as tap:
                stop = self._invoke(box, tap, (spec.path / "instruction.md").read_text(), out)
            head, patch = box.collect()
        agent_wall = time.monotonic() - start
        result = dict(
            task_id=spec.task_id,
            model=self.model,
            policy=policy,
            seed=seed,
            effort=effort,
            base_commit=spec.base_commit,
            head=head,
            image=spec.image,
            metadata=metadata or {},
            patch_sha256=hashlib.sha256(patch).hexdigest(),
            budget=vars(budget),
            agent_seconds=agent_wall,
            turns=len(tap.turns),
            primitive_ops=tap.primitive_ops,
            output_tokens=tap.completion_tokens,
            prompt_tokens=sum(t["usage"]["prompt_tokens"] for t in tap.turns),
            sampling=tap.sampling,
            trajectory="trajectory.jsonl",
            stop_detail=tap.stop_detail,
            termination=stop,
        )
        try:
            grade = verify_patch(spec, patch, out, timeout=budget.verifier_seconds)
            result["reward"] = int(grade["reward"])
            result["classification"] = stop or ("solve" if result["reward"] else "test_fail")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            result.update(reward=None, classification="transport_error", verifier_error=str(exc))
        result["wall_seconds"] = time.monotonic() - start
        atomic_json(out / "result.json", result)
        return result
