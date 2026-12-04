import json
import sys
import threading
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error, request

import pytest

from qwen4_looped_pi.colab_ledger import BudgetStop, ColabLedger, Usage
from qwen4_looped_pi.data_pipeline import PROTOCOL, ROOT, PANEL_HASH, roster_sha
from qwen4_looped_pi.pi_pier_agent import EpisodeBudget, PiDeepSWEHarness, TaskSpec, TrajectoryTapProxy


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@contextmanager
def mock_model():
    requests = []
    calls = [
        [("write", {"path": "pi-offline-fixture.txt", "content": "first version\n"})],
        [
            (
                "edit",
                {
                    "path": "pi-offline-fixture.txt",
                    "edits": [{"oldText": "first version", "newText": "verified edit"}],
                },
            )
        ],
        [
            ("read", {"path": "pi-offline-fixture.txt"}),
            (
                "bash",
                {
                    "command": 'test ! -e /tests/test.sh && test "$(ls /sys/class/net)" = lo && cat pi-offline-fixture.txt && echo network-none'
                },
            ),
        ],
        [],
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path == "/tokenize":
                data, kind = json.dumps({"tokens": [7, 8, 9]}).encode(), "application/json"
            elif self.path == "/v1/chat/completions":
                index = len(requests)
                requests.append(payload)
                tools = calls[index] if index < len(calls) else []
                message = {"role": "assistant", "content": None if tools else "Finished."}
                if tools:
                    message["tool_calls"] = [
                        dict(
                            index=i,
                            id=f"call_{index}_{i}",
                            type="function",
                            function=dict(name=name, arguments=json.dumps(args)),
                        )
                        for i, (name, args) in enumerate(tools)
                    ]
                else:
                    message["reasoning_content"] = "Done checking."
                n = min(payload["max_tokens"], 3)
                ids = list(range(10, 10 + n))
                entries = [
                    dict(
                        token=f"token_id:{i}",
                        logprob=-0.125,
                        top_logprobs=[dict(token=f"token_id:{i}", logprob=-0.125)],
                    )
                    for i in ids
                ]
                choice = dict(
                    index=0,
                    finish_reason="tool_calls" if tools else "stop",
                    token_ids=ids,
                    logprobs={"content": entries},
                )
                usage = dict(prompt_tokens=3, completion_tokens=n, total_tokens=n + 3)
                common = dict(id="chatcmpl-fixture", model=payload["model"], created=1000)
                if payload.get("stream"):
                    head = dict(
                        **common,
                        object="chat.completion.chunk",
                        prompt_token_ids=[7, 8, 9],
                        choices=[dict(choice, delta=message)],
                    )
                    tail = dict(**common, object="chat.completion.chunk", choices=[], usage=usage)
                    data = (
                        "data: " + json.dumps(head) + "\n\ndata: " + json.dumps(tail) + "\n\ndata: [DONE]\n\n"
                    ).encode()
                    kind = "text/event-stream"
                else:
                    data = json.dumps(
                        dict(
                            **common,
                            object="chat.completion",
                            usage=usage,
                            prompt_token_ids=[7, 8, 9],
                            choices=[dict(choice, message=message)],
                        )
                    ).encode()
                    kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_real_pi_offline_podman_and_official_verifier(tmp_path):
    spec = TaskSpec.load(ROOT / "refs/deep-swe/tasks/abs-module-cache-flags")
    with mock_model() as (upstream, requests):
        result = PiDeepSWEHarness(upstream, "fixture").run(spec, tmp_path / "trial", policy="fixture-v1")
    trial = tmp_path / "trial"
    stderr = (trial / "pi.stderr").read_text()
    assert result["classification"] == "test_fail", (result, stderr)
    assert result["reward"] == 0 == json.loads((trial / "verifier/reward.json").read_text())["reward"]
    assert result["head"] != spec.base_commit
    patch = (trial / "artifacts/model.patch").read_text()
    assert "diff --git a/pi-offline-fixture.txt b/pi-offline-fixture.txt" in patch
    assert "+verified edit" in patch
    assert result["turns"] == len(requests) == 4
    assert result["output_tokens"] == 12 and result["primitive_ops"] == 4
    assert all(
        {t["function"]["name"] for t in r["tools"]} == {"read", "bash", "edit", "write"} for r in requests
    )
    tool_messages = [m for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert any(
        "network-none" in str(m["content"]) and "verified edit" in str(m["content"]) for m in tool_messages
    )
    turns = [
        r
        for line in (trial / "trajectory.jsonl").read_text().splitlines()
        if (r := json.loads(line))["event"] == "turn"
    ]
    assert all(
        r["prompt_token_ids"] == [7, 8, 9] and r["sampled_token_ids"] == [10, 11, 12] and r["replay_ready"]
        for r in turns
    )
    assert all(r["chosen_logprobs"] == [-0.125] * 3 and r["usage"]["completion_tokens"] == 3 for r in turns)
    assert turns[-1]["reasoning"] == "Done checking."


@pytest.mark.parametrize(
    ("budget", "expected", "limits"),
    [
        (EpisodeBudget(max_episode_tokens=5, max_turns=3, max_output_tokens_per_call=4), "token_cap", [4, 2]),
        (EpisodeBudget(max_turns=1), "turn_cap", [8192]),
    ],
)
def test_proxy_caps_and_sampler(budget, expected, limits):
    with (
        mock_model() as (upstream, requests),
        TrajectoryTapProxy(upstream, "fixture", budget=budget, effort="off") as tap,
    ):

        def post():
            r = request.Request(
                tap.url + "/chat/completions",
                data=json.dumps({"model": "fixture", "messages": []}).encode(),
                headers={"Authorization": "Bearer " + tap.client_key, "Content-Type": "application/json"},
            )
            with request.urlopen(r) as response:
                return json.load(response)

        for _ in limits:
            post()
        with pytest.raises(error.HTTPError):
            post()
        assert tap.stop_reason == expected
        assert [r["max_tokens"] for r in requests] == limits
        assert all(
            r["reasoning_effort"] == "none"
            and r["logprobs"]
            and r["top_k"] == 20
            and r["presence_penalty"] == 1.5
            for r in requests
        )
        assert all(r["chat_template_kwargs"]["reasoning_effort"] == "off" for r in requests)


def test_budget_global_phase_floor_and_reconciliation(tmp_path):
    phase = "phase2_stage1_loop_sft_kl"
    path = tmp_path / "budget.json"
    template = json.loads((ROOT / "configs/budget_ledger.json").read_text())
    template.pop("active_session", None)
    template["entries"] = []
    for allocation in template["phases"].values():
        allocation["spent_cu"] = 0.0
    path.write_text(json.dumps(template))
    balance = [Usage(Decimal("833.05"), Decimal(0), 0)]
    ledger = ColabLedger(path, usage=lambda: balance[0])
    opts = dict(upper_rate=10, next_batch_hours=1, shutdown_lag_hours=0.1)
    with pytest.raises(BudgetStop, match="phase2"):
        ledger.begin_session(phase, **{**opts, "next_batch_hours": 9})
    session = ledger.begin_session(phase, **opts)
    with pytest.raises(BudgetStop, match="open"):
        ledger.begin_session(phase, **opts)
    balance[0] = Usage(Decimal("830.05"), Decimal(12), 1)
    assert ledger.check_batch(session, next_batch_hours=1) == 13.2
    balance[0] = Usage(Decimal("828.05"), Decimal(0), 0)
    assert ledger.end_session(session)["spent_cu"] == 5
    assert json.loads(path.read_text())["phases"][phase]["spent_cu"] == 5
    balance[0] = Usage(Decimal("144.04"), Decimal(0), 0)
    with pytest.raises(BudgetStop, match="Global"):
        ledger.begin_session(phase, **opts)
    marker = tmp_path / "launched"
    with pytest.raises(BudgetStop, match="Global"):
        ledger.run_guarded(
            phase,
            work_command=[sys.executable, "-c", "import sys;open(sys.argv[1],'w').close()", str(marker)],
            shutdown_command=["true"],
            **opts,
        )
    assert not marker.exists()
    balance[0] = Usage(Decimal("144.05"), Decimal(0), 0)
    session = ledger.begin_session(phase, **opts)
    balance[0] = Usage(Decimal("143.0"), Decimal(12), 1)
    with pytest.raises(BudgetStop):
        ledger.check_batch(session, next_batch_hours=1)
    assert json.loads(path.with_suffix(".jsonl").read_text().splitlines()[-1])["event"] == "kill"


def test_locked_protocol():
    p = json.loads(PROTOCOL.read_text())
    assert len(p["deepswe_113"]) == 113
    assert roster_sha(p["deepswe_panel_24"]) == PANEL_HASH
    dev, gate = p["external_dev_24"], p["external_gate_16"]
    assert len({r["family"] for r in dev + gate}) == 40
    assert Counter(r["language"] for r in dev) == {
        "typescript": 7,
        "go": 7,
        "python": 6,
        "javascript": 2,
        "rust": 2,
    }
    assert not {r["family"] for r in dev + gate}.intersection(r["family"] for r in p["deepswe_113"])


def test_paired_statistics_and_charts(tmp_path):
    from qwen4_looped_pi.eval_runner import cluster_bootstrap, comparison_charts, exact_mcnemar, paired_report

    rows = [dict(task_id=str(i), repo="big" if i < 4 else "small", language="go") for i in range(5)]

    def results(grades):
        return {
            str(i): dict(reward=r, output_tokens=5, turns=1, wall_seconds=12, cu=0.2)
            for i, r in enumerate(grades)
        }

    base, adapted = results([0, 0, 0, 1, 1]), results([1, 1, 1, 1, 0])
    report = paired_report(rows, base, adapted)
    assert (report["wins"], report["losses"], report["both_solved"], report["paired_diff_pp"]) == (
        3,
        1,
        1,
        40,
    )
    assert report["exact_mcnemar_p"] == 0.625
    assert exact_mcnemar(5, 0) == 0.0625 and exact_mcnemar(0, 0) == 1
    assert cluster_bootstrap({"big": [1, 1, 1, 0], "small": [-1]}, seed=4) == [-100, 75]
    assert report["efficiency"]["mutually_solved"]["adapter"]["output_tokens"]["per_solve"] == 5
    assert report["efficiency"]["all"]["adapter"]["cu"]["per_solve"] == 0.25
    assert report["per_language"]["go"]["n"] == 5 and report["per_repo"]["small"]["losses"] == 1
    for name in comparison_charts({"LP − B": report}, tmp_path):
        assert (tmp_path / name).stat().st_size > 500
    del adapted["4"]
    partial = paired_report(rows, base, adapted)
    assert partial["n"] == 5 and partial["missing"] == 1 and partial["paired_diff_pp"] is None
    assert partial["attainable_diff_pp"] == [40, 60]


@pytest.mark.parametrize("objective", ["grpo", "gspo"])
def test_on_policy_update_and_fail_closed_parity(objective, tmp_path):
    import torch
    from qwen4_looped_pi.training_rlvr import (
        ParityError,
        ReplayBindings,
        parity_gate,
        replay_turn,
        save_checkpoint,
        train_rlvr_update,
    )

    torch.manual_seed(4)
    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(41, 8)
    model.pi = torch.nn.Linear(8, 8, bias=False)
    model.loop = torch.nn.Linear(8, 8, bias=False)
    model.head = torch.nn.Linear(8, 41, bias=False)

    def forward(ids, depth):
        h = model.embedding(ids)
        return model.pi(h) + (model.loop(h) if depth > 1 else h)

    bindings = ReplayBindings(
        model, forward, model.head, tuple(model.pi.parameters()), tuple(model.loop.parameters()), "tiny"
    )
    opt = torch.optim.AdamW(bindings.pi, lr=0.003)
    group = []
    sampler = {
        "temperature": 1.0,
        "top_k": -1,
        "top_p": 1.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }
    for i in range(4):
        samples = []
        for j in range(2):
            prefix = [1, 2, j + 3]
            actions = [(i + j + 3 + k) % 41 for k in range(32)]
            turn = dict(
                prompt_token_ids=prefix,
                sampled_token_ids=actions,
                usage={"completion_tokens": 32, "prompt_tokens": 3},
                chosen_logprobs=[0.0] * 32,
                sampling=sampler,
                replay_ready=True,
            )
            with torch.no_grad():
                logits, greedy = replay_turn(bindings, turn, 1)
            turn.update(chosen_logprobs=logits.tolist(), greedy_ids=greedy.tolist())
            samples.append(turn)
        group.append(
            dict(
                samples=samples,
                task_id="local-fixture",
                policy="v0",
                base_commit="abc",
                image="fixture",
                effort="off",
                model="fixture",
                sampling=sampler,
                metadata={"depth": 1},
                classification="solve" if i % 2 else "test_fail",
                reward=i % 2,
                seed=i,
                budget={"max_episode_tokens": 256},
                output_tokens=64,
                primitive_ops=2,
            )
        )
    before = [p.detach().clone() for p in bindings.pi]
    tied = [dict(e, reward=0) for e in group]
    skipped = train_rlvr_update(bindings, [tied], opt, policy="v0", arm="P0", objective=objective)
    assert not skipped["updated"] and skipped["mixed_groups"] == 0 and not opt.state
    for e in group:
        for t in e["samples"]:
            t["chosen_logprobs"] = [v + 0.5 for v in t["chosen_logprobs"]]
    with pytest.raises(ParityError):
        train_rlvr_update(bindings, [group], opt, policy="v0", arm="P0", objective=objective)
    assert all(torch.equal(a, b) for a, b in zip(before, bindings.pi)) and not opt.state
    for e in group:
        for t in e["samples"]:
            t["chosen_logprobs"] = [v - 0.5 for v in t["chosen_logprobs"]]
    with pytest.raises(ParityError):
        parity_gate([0] * 255, [0] * 255, [2] * 255, [2] * 255)
    stats = train_rlvr_update(bindings, [group], opt, policy="v0", arm="P0", objective=objective)
    assert stats["updated"] and stats["parity"]["tokens"] == 256 and stats["mixed_groups"] == 1
    assert any(not torch.equal(a, b) for a, b in zip(before, bindings.pi))
    dest = tmp_path / "step-1"
    save_checkpoint(dest, bindings, opt, cursor=2, step=1, policy="v0", stats=stats, arm="P0")
    saved = torch.load(dest / "trainer.pt", weights_only=True)
    assert (
        (saved["cursor"], saved["step"]) == (2, 1)
        and saved["optimizer"]["state"]
        and saved["rng"]["torch"].numel() > 0
    )


def test_stage1_anchors_masks_kl_and_carry(tmp_path):
    import torch
    from safetensors.torch import load_file
    from qwen4_looped_pi.training_sft import Stage1Bindings, produce_prelude_anchors, train_stage1_loop

    torch.manual_seed(8)
    model = torch.nn.Module()
    model.emb = torch.nn.Embedding(48, 8)
    model.bridge = torch.nn.Linear(8, 8, bias=False)
    model.lora = torch.nn.Linear(8, 8, bias=False)
    model.head = torch.nn.Linear(8, 48, bias=False)

    def stock(b):
        hidden = model.emb(b["input_ids"])
        return hidden, hidden

    def loop(anchor, b, depth, suppressed):
        h = anchor.float()
        prev = h
        for _ in range(1, depth):
            prev = h + (0 if suppressed else model.bridge(prev)) + model.lora(h)
        return prev

    b = Stage1Bindings(
        model,
        stock,
        loop,
        model.head,
        tuple(model.bridge.parameters()),
        tuple(model.lora.parameters()),
        dict(base_revision="tiny", quantization="bf16", kernel_revision="cpu", renderer_hash="mock"),
        8,
    )

    def batch(i):
        return dict(
            input_ids=[[1, 4, 5, i, 7, 9]],
            assistant_mask=[[0, 0, 0, 1, 0, 1]],
            retention_mask=[[0, 1, 1, 1, 1, 1]],
        )

    paths = produce_prelude_anchors(b, [batch(i) for i in (12, 13, 14)], tmp_path / "anchors")
    cache = load_file(paths[0])
    assert cache["anchor"].dtype == torch.bfloat16 and cache["anchor"].shape == (1, 6, 8)
    assert cache["teacher_probs"].shape == (5, 33) and cache["teacher_ids"].shape == (5, 32)
    torch.testing.assert_close(cache["teacher_probs"].sum(-1), torch.ones(5))
    metrics = train_stage1_loop(b, paths[:1], paths[1:2], paths[2:], steps=8, output=tmp_path / "stage1.pt")
    assert [r["objective"] for r in metrics].count("kl") == 2
    assert all(r["scored_tokens"] == 2 for r in metrics if r["objective"] == "ce")
    assert [r["depth"] for r in metrics[:2]] == [2, 2]
    assert sorted(r["depth"] for r in metrics[2:]) == [2, 2, 2, 3, 3, 3]
    assert metrics[-1]["carry"]["max_hidden_delta"] > 0 and (tmp_path / "stage1.pt").is_file()


@pytest.mark.parametrize("effort", ["low", "high", "xhigh"])
def test_effort_specific_native_regimes(effort):
    with mock_model() as (upstream, requests), TrajectoryTapProxy(upstream, "fixture", effort=effort) as tap:
        r = request.Request(
            tap.url + "/chat/completions",
            data=json.dumps({"model": "fixture", "messages": []}).encode(),
            headers={"Authorization": "Bearer " + tap.client_key, "Content-Type": "application/json"},
        )
        with request.urlopen(r) as response:
            json.load(response)
        (payload,) = requests
        assert payload["reasoning_effort"] == payload["chat_template_kwargs"]["reasoning_effort"] == effort
        assert payload["chat_template_kwargs"]["preserve_thinking"] and payload["presence_penalty"] == 0
        assert (payload["max_tokens"], tap.budget.max_turns) == (
            (8192, 64) if effort == "low" else (32768, None)
        )
