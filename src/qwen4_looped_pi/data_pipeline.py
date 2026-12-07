"""Reproduce the external splits on an audit host. Only allowlisted row fields cross into training."""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import unicodedata
import shutil
import subprocess
import tempfile
import tomllib
from collections import Counter, defaultdict, deque
from pathlib import Path

from .colab_ledger import atomic_json

_checkout = Path(__file__).resolve().parents[2]
ROOT = Path(
    os.environ.get("QWEN4_LOOPED_PI_ROOT", _checkout if (_checkout / "research").is_dir() else Path.cwd())
).resolve()
SOURCE = "ibragim-bad/SWE-rebench-V2.1"
REVISION = "26c0145ded93168b0d5d095420155901ad2d5a2f"
HARBOR_SOURCE = SOURCE + "-harbor"
HARBOR_REVISION = "0e0ee91c0e8b09472167ed6edc36dd22dd8e4c09"
DEEPSWE_REVISION = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
PANEL_HASH = "2734642bf10f5067a10c7a54a54e740fd8312c6ecb0992ddf32127c50a5770e9"
CANDIDATE_HASH = "32cdf9c1416fcda9dee6dbfe14e01797b595721e3a95c3698ddd8115c24cf591"
SHARDS = (
    "9a4a24b796d29498053380c876d8c1edbbad53d6c302b654b152aaf242f40c61",
    "1a8fb567651234dec268b563a1b2d0ce5667355a25d179b236acf23f0fbf1026",
    "3fc11913c660c2c4ad28b187bf48babf325046c2c81f7bbdb1bbfc5d40aa0020",
    "313b5f447726a1dedc777d63bc21ebece9b7cd3a63a6f6c433c6a6c28172deff",
    "87a3a548168a5fcebc7250561f02a42a9a21d6f1491e0a8abc07d42cc423c34c",
    "4a111acda4b9be5479ffbf0217e5883e92dd43f9fe7e073685e2fb1f1684a897",
)
DEV = {"typescript": 7, "go": 7, "python": 6, "javascript": 2, "rust": 2}
BLOCK = {"typescript": 2, "go": 2, "python": 2, "javascript": 1, "rust": 1}
LANG = {"ts": "typescript", "js": "javascript"}
POLICY_COLUMNS = ["instance_id", "repo", "language", "license", "base_commit", "image_name", "workdir"]
PROTOCOL = ROOT / "configs/eval_protocol.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree_sha(path):
    root = Path(path)
    h = hashlib.sha256()
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(file.relative_to(root).as_posix().encode() + b"\0" + bytes.fromhex(file_sha(file)))
    return h.hexdigest()


def roster_sha(ids):
    return sha(("\n".join(sorted(ids)) + "\n").encode())


def rank(seed, task_id):
    return sha(f"{seed}|{task_id}".encode())


def candidate_ids():
    path = ROOT / "research/astra_pi_deepswe_candidates.txt"
    ids = set(path.read_text().splitlines())
    if file_sha(path) != CANDIDATE_HASH or len(ids) != 2117:
        raise ValueError("Audited candidate roster mismatch")
    return ids


def iter_candidates(parquet_dir=None, *, include_instruction=False):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    ids = candidate_ids()
    columns = POLICY_COLUMNS + (["problem_statement"] if include_instruction else [])
    for i, expected in enumerate(SHARDS):
        name = f"train-{i:05d}-of-00006.parquet"
        path = (
            Path(parquet_dir) / name
            if parquet_dir
            else Path(hf_hub_download(SOURCE, "data/" + name, repo_type="dataset", revision=REVISION))
        )
        if file_sha(path) != expected:
            raise ValueError(f"Shard checksum failed: {name}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
            for row in batch.to_pylist():
                task_id = row["instance_id"]
                if task_id in ids:
                    ids.remove(task_id)
                    yield row
    if ids:
        raise ValueError(f"Missing {len(ids)} audited candidates")


def normalize_repo(name):
    return name.lower().removeprefix("https://github.com/").removesuffix(".git")


def family(snapshot, repo):
    node = snapshot[normalize_repo(repo)]
    while node["isFork"]:
        node = node["parent"]
    return node["id"]


def deepswe_manifest(tasks, snapshot, digests):
    checkout = Path(tasks).resolve().parent
    head = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", checkout, "status", "--porcelain", "--", "tasks"])
    if head != DEEPSWE_REVISION or dirty:
        raise ValueError("DeepSWE must be a clean checkout of the pinned revision")
    rows = []
    for path in sorted(Path(tasks).glob("*/task.toml")):
        spec = tomllib.loads(path.read_text())
        meta = spec["metadata"]
        repo = normalize_repo(meta["repository_url"])
        image = spec["environment"]["docker_image"]
        descriptor = digests[image.rsplit(":", 1)[1]]
        digest = descriptor["digest"] if isinstance(descriptor, dict) else descriptor
        rows.append(
            dict(
                task_id=path.parent.name,
                repo=repo,
                family=family(snapshot, repo),
                language=LANG.get(meta["language"].lower(), meta["language"].lower()),
                base_commit=meta["base_commit_hash"],
                image=image,
                digest=digest,
                manifest_sha256=file_sha(path),
                verifier_sha256=tree_sha(path.parent / "tests"),
                instruction_sha256=file_sha(path.parent / "instruction.md"),
            )
        )
    counts = Counter(x["family"] for x in rows)
    panel = []
    for lang, n in DEV.items():
        subset = [x["task_id"] for x in rows if x["language"] == lang and counts[x["family"]] == 1]
        panel.extend(sorted(subset, key=lambda x: rank("astra-pi-deepswe-v1", x))[:n])
    if len(rows) != 113 or len(counts) != 91 or roster_sha(panel) != PANEL_HASH:
        raise ValueError("DeepSWE inventory or fixed 24-task panel changed")
    return rows, sorted(panel)


def _holdout(rows, quota, seed, excluded):
    selected = []
    for language, n in quota.items():
        used = 0
        for row in sorted(rows, key=lambda r: rank(seed, r["task_id"])):
            if row["language"] != language or row["family"] in excluded:
                continue
            excluded.add(row["family"])
            selected.append(row)
            used += 1
            if used == n:
                break
        if used != n:
            raise ValueError(f"Insufficient independent {language} families")
    return selected


def _balanced_pool(rows, excluded):
    per_lang = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda r: rank("pi-train-v1", r["task_id"])):
        if row["family"] not in excluded:
            per_lang[row["language"]][row["family"]].append(row["task_id"])
    queues = {}
    for lang, families in per_lang.items():
        queue = deque(deque(ids) for ids in families.values())
        ids = deque()
        while queue:
            group = queue.popleft()
            ids.append(group.popleft())
            if group:
                queue.append(group)
        queues[lang] = ids
    n_blocks = min(len(queues[lang]) // n for lang, n in BLOCK.items())
    pool = []
    for i in range(n_blocks):
        block = [queues[lang].popleft() for lang, n in BLOCK.items() for _ in range(n)]
        random.Random(rank("pi-train-order-v1", str(i))).shuffle(block)
        pool.extend(block)
    return pool


def build_protocol(
    *, parquet_dir=None, tasks=ROOT / "refs/deep-swe/tasks", image_digests=None, output=PROTOCOL
):
    snapshot = json.loads((ROOT / "research/astra_pi_deepswe_families.json").read_text())
    if image_digests is None:
        stored = json.loads(Path(output).read_text())["deepswe_113"]
        digests = {r["image"].rsplit(":", 1)[1]: r["digest"] for r in stored}
    else:
        digests = json.loads(Path(image_digests).read_text())
    benchmark, panel = deepswe_manifest(tasks, snapshot, digests)
    denied = {r["family"] for r in benchmark}
    rows = []
    for row in iter_candidates(parquet_dir):
        root = family(snapshot, row["repo"])
        if root in denied:
            raise ValueError("Benchmark family in candidate export")
        rows.append(
            dict(
                task_id=row["instance_id"],
                repo=normalize_repo(row["repo"]),
                family=root,
                language=LANG.get(row["language"], row["language"]),
                base_commit=row["base_commit"],
                image=row["image_name"],
                workdir=row["workdir"],
            )
        )
    if len({r["family"] for r in rows}) != 910:
        raise ValueError("Candidate family inventory changed")
    dev = _holdout(rows, DEV, "pi-external-dev-v1", denied)
    gate = _holdout(rows, {k: 2 * v for k, v in BLOCK.items()}, "pi-external-gate-v1", denied)
    pool = _balanced_pool(rows, denied)
    pool_ids = set(pool)
    heldout_ids = {r["task_id"] for r in dev + gate}
    eligible = [r for r in rows if r["family"] not in denied]
    excess = sorted(r["task_id"] for r in eligible if r["task_id"] not in pool_ids)
    siblings = sorted(r["task_id"] for r in rows if r["family"] in denied and r["task_id"] not in heldout_ids)
    if len(pool) + len(excess) + len(siblings) + len(heldout_ids) != len(rows):
        raise ValueError("Family partition lost or duplicated a candidate")
    from .pi_pier_agent import EpisodeBudget, sampling_params

    protocol = dict(
        schema_version=1,
        dataset=SOURCE,
        revision=REVISION,
        rendered_revision=HARBOR_REVISION,
        candidate_sha256=CANDIDATE_HASH,
        candidate_count=len(rows),
        candidate_families=910,
        deepswe_revision=DEEPSWE_REVISION,
        deepswe_113=benchmark,
        deepswe_panel_24=panel,
        deepswe_panel_sha256=PANEL_HASH,
        external_dev_24=dev,
        external_gate_16=gate,
        train_pool=pool,
        training_block_mix=BLOCK,
        training_pool_sha256=roster_sha(pool),
        training_order_sha256=sha(("\n".join(pool) + "\n").encode()),
        train_family_count=len({r["family"] for r in eligible}),
        train_unused_for_language_balance=excess,
        heldout_family_siblings=siblings,
        external_dev_sha256=roster_sha(r["task_id"] for r in dev),
        external_gate_sha256=roster_sha(r["task_id"] for r in gate),
        arms={
            name: dict(depth=t, pi=pi, loop=loop, loop_cd=cd)
            for name, t, pi, loop, cd in (
                ("B", 1, False, False, False),
                ("P", 1, True, False, False),
                ("L", 2, False, True, False),
                ("LP", 2, True, True, False),
                ("LP+LoopCD", 2, True, True, True),
            )
        },
        loop_cd_candidates=[0, 0.05, 0.15],
        primary_pair=["B", "LP"],
        primary_effort="off",
        secondary_panel={"effort": "xhigh", "split": "deepswe_panel_24"},
        bootstrap_seed=13579,
        bootstrap_resamples=10000,
        regimes={
            effort: {**vars(EpisodeBudget.for_effort(effort)), **sampling_params(effort)}
            for effort in ("off", "low", "high", "xhigh")
        },
    )
    atomic_json(output, protocol)
    return protocol


def materialize_external(task_id, target, *, oracle=False):
    """Controller-only directory. The agent gets only the pinned image and instruction."""
    from huggingface_hub import hf_hub_download

    if task_id not in candidate_ids():
        raise ValueError("Task is outside the audited source")
    names = [
        "task.toml",
        "instruction.md",
        "tests/config.json",
        "tests/grade.py",
        "tests/test.sh",
        "tests/test.patch",
    ]
    if oracle:
        names += ["solution/gold.patch", "solution/solve.sh"]
    target = Path(target)
    for name in names:
        source = hf_hub_download(
            HARBOR_SOURCE, f"tasks/{task_id}/{name}", repo_type="dataset", revision=HARBOR_REVISION
        )
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    return target


def _qualification(task, image, base_commit, pool_hash):
    return dict(
        qualification_version=2,
        task_id=task,
        revision=REVISION,
        image=image,
        base_commit=base_commit,
        train_pool_sha256=pool_hash,
        controls={"nop": 0, "oracle_1": 1, "oracle_2": 1, "wrong": 0},
    )


def qualify_task_podman(task_id, *, receipts, protocol=PROTOCOL, parquet_dir=None):
    """Grade an empty patch, the gold patch twice, and an unrelated edit on fresh offline images."""
    from .pi_pier_agent import PodmanTaskSandbox, TaskSpec, verify_patch

    registered = json.loads(Path(protocol).read_text())
    if task_id not in registered["train_pool"]:
        raise ValueError("Selected task is outside the training split")
    row = next(r for r in iter_candidates(parquet_dir) if r["instance_id"] == task_id)
    receipt_dir = Path(receipts) / task_id
    receipt_dir.mkdir(parents=True, exist_ok=True)
    expected = _qualification(
        task_id, row["image_name"], row["base_commit"], registered["training_pool_sha256"]
    )
    cached = receipt_dir / "qualified.json"
    if cached.is_file() and json.loads(cached.read_text()) == expected:
        return expected
    run_dir = Path(tempfile.mkdtemp(prefix="controls-", dir=receipt_dir))
    with tempfile.TemporaryDirectory() as work:
        root = materialize_external(task_id, Path(work) / task_id, oracle=True)
        spec = TaskSpec.load(root, base_commit=row["base_commit"])
        if spec.image != row["image_name"]:
            raise ValueError("Rendered task image differs from the pinned Parquet row")
        gold = (root / "solution/gold.patch").read_bytes()
        wrong = b"diff --git a/.qualification-control b/.qualification-control\nnew file mode 100644\n--- /dev/null\n+++ b/.qualification-control\n@@ -0,0 +1 @@\n+unrelated change\n"
        with PodmanTaskSandbox(spec) as box:
            # Grader and reference files must remain private to the controller.
            box.exec("sh", "-ec", "test ! -e /solution/gold.patch && test ! -e /tests/test.patch")
            _, nop = box.collect()
        if nop:
            raise ValueError("No-op collector captured a change from the pristine training image")
        controls = {"nop": nop, "oracle_1": gold, "oracle_2": gold, "wrong": wrong}
        outcomes = {
            key: verify_patch(spec, patch, run_dir / key)["reward"] for key, patch in controls.items()
        }
    if outcomes != expected["controls"]:
        raise ValueError(f"Offline controls failed for {task_id}: {outcomes}")
    atomic_json(cached, expected)
    return expected


def training_records(receipts, *, protocol=PROTOCOL, parquet_dir=None):
    """Yield only qualified policy-facing tasks. Grader inputs and results stay with the controller."""
    registered = json.loads(Path(protocol).read_text())
    admitted = {}
    pool = set(registered["train_pool"])
    for row in iter_candidates(parquet_dir, include_instruction=True):
        task_id = row["instance_id"]
        path = Path(receipts) / task_id / "qualified.json"
        if task_id not in pool or not path.is_file():
            continue
        receipt = json.loads(path.read_text())
        expected = _qualification(
            task_id, row["image_name"], row["base_commit"], registered["training_pool_sha256"]
        )
        if receipt != expected:
            raise ValueError(f"Stale qualification for {task_id}")
        admitted[task_id] = row
    for task_id in registered["train_pool"]:
        if task_id in admitted:
            yield admitted[task_id]


class TrainingTraceAudit:
    """Runs on the audit host. Return an attestation tied to the exact trace and submitted patch."""

    def __init__(self, tasks=ROOT / "refs/deep-swe/tasks", protocol=PROTOCOL):
        spec = importlib.util.spec_from_file_location(
            "external_candidate_audit", ROOT / "research/astra_pi_deepswe_audit.py"
        )
        self.audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.audit)
        self.index = self.audit.Benchmark(Path(tasks))
        # Exclude standard OSS license-header boilerplate windows from tool-output patch overlap
        # (e.g. Apache-2.0 / MIT headers that appear in DeepSWE Helm files and 86% of OSS repos).
        _LICENSE_MARKERS = (
            "apache license",
            "licensed under the apache",
            "you may not use this file except in compliance",
            "you may obtain a copy of the license",
            "unless required by applicable law",
            "distributed on an as is basis",
            "without warranties or conditions of any kind",
            "governing permissions and limitations under the license",
            "permission is hereby granted",
            "above copyright notice and this permission notice",
            "software is provided as is",
            "without warranty of any kind",
            "merchantability fitness for a particular purpose",
            "redistribution and use in source",
            "all rights reserved",
            "mit license",
            "gnu general public license",
            "mozilla public license",
        )
        self.index.patch_windows = {
            w for w in self.index.patch_windows if not any(m in " ".join(w) for m in _LICENSE_MARKERS)
        }
        self.pool = set(json.loads(Path(protocol).read_text())["train_pool"])
        self.unicode_prompts = []
        for path in Path(tasks).glob("*/instruction.md"):
            self.unicode_prompts.append(self._unicode_shingles(path.read_text()))

    @staticmethod
    def _unicode_shingles(text):
        words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
        return set(zip(*(words[i:] for i in range(5))))

    def _inspect(self, text):
        if any(c in text.casefold() for c in self.audit.CANARIES):
            return "canary"
        reason = self.index.exclusion(
            dict(problem_statement=text, patch="", test_patch="", base_commit="", image_name="")
        )
        if reason and reason != "short_instruction":
            return reason
        if not text.isascii():
            shingles = self._unicode_shingles(text)
            for prompt in self.unicode_prompts:
                shared = len(shingles & prompt)
                if shared and (
                    shared / len(shingles | prompt) >= 0.20
                    or shared / min(len(shingles), len(prompt)) >= 0.50
                ):
                    return "unicode_prompt_overlap"
        return None

    def screen(self, result_path):
        path = Path(result_path)
        result = json.loads(path.read_text())
        if result["task_id"] not in self.pool:
            raise ValueError("Only the registered training pool can receive a training trace attestation")
        trace = path.parent / result["trajectory"]
        patch = path.parent / "artifacts/model.patch"
        seen = set()
        reasons = set()
        if result.get("reward") not in (0, 1) or result.get("classification") == "transport_error":
            reasons.add("incomplete_verification")

        def visit(value):
            if isinstance(value, str):
                key = sha(value.encode())
                if key not in seen:
                    seen.add(key)
                    reason = self._inspect(value)
                    if reason:
                        reasons.add(reason)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
            elif isinstance(value, dict):
                for child in value.values():
                    visit(child)

        with trace.open() as f:
            for line in f:
                event = json.loads(line)
                if event["event"] == "turn":
                    visit(event["request"]["messages"])
                    visit([event["text"], event["reasoning"], event["tool_calls"]])
        text = patch.read_bytes().decode(errors="replace")
        reason = self.index.exclusion(
            dict(
                problem_statement="candidate submitted patch for external repository",
                patch=text,
                test_patch="",
                base_commit=result["base_commit"],
                image_name=result["image"],
            )
        )
        if reason:
            reasons.add(reason)
        report = dict(
            task_id=result["task_id"],
            benchmark_revision=DEEPSWE_REVISION,
            candidate_sha256=CANDIDATE_HASH,
            trajectory_sha256=file_sha(trace),
            patch_sha256=file_sha(patch),
            result_sha256=file_sha(path),
            checked_text_fields=len(seen),
            admitted=not reasons,
            reasons=sorted(reasons),
        )
        atomic_json(path.parent / "training_audit.json", report)
        return report


def checked_training_result(result_path, receipts, pool):
    """Training-side validation uses only hashes, provenance and CPU verifier receipts."""
    path = Path(result_path)
    episode = json.loads(path.read_text())
    task = episode["task_id"]
    if task not in pool:
        raise ValueError("Evaluation or unscreened task in training input")
    receipt = json.loads((Path(receipts) / task / "qualified.json").read_text())
    if receipt != _qualification(task, episode["image"], episode["base_commit"], pool[task]):
        raise ValueError("Training task qualification differs from recorded rollout")
    trace = path.parent / episode["trajectory"]
    attested = json.loads((path.parent / "training_audit.json").read_text())
    if (
        attested["admitted"] is not True
        or attested["task_id"] != task
        or attested["benchmark_revision"] != DEEPSWE_REVISION
        or attested["candidate_sha256"] != CANDIDATE_HASH
        or attested["result_sha256"] != file_sha(path)
        or attested["trajectory_sha256"] != file_sha(trace)
        or attested["patch_sha256"] != episode["patch_sha256"]
    ):
        raise ValueError("Missing, stale, or quarantined training trace")
    return episode


def sft_batches(result_paths, receipts, *, protocol=PROTOCOL):
    """Verified demonstrations: retain the exact historical prefix and score only this turn's sampled IDs."""
    registered = json.loads(Path(protocol).read_text())
    pool = dict.fromkeys(registered["train_pool"], registered["training_pool_sha256"])
    for result_path in result_paths:
        path = Path(result_path)
        episode = checked_training_result(path, receipts, pool)
        if episode["reward"] != 1 or episode["classification"] == "transport_error":
            continue
        with (path.parent / episode["trajectory"]).open() as f:
            for line in f:
                turn = json.loads(line)
                if turn.get("event") != "turn":
                    continue
                prefix, actions = turn["prompt_token_ids"], turn["sampled_token_ids"]
                if not turn["replay_ready"] or not prefix or not actions:
                    raise ValueError("Exact pre-parser tokens required for supervised demonstrations")
                yield dict(
                    input_ids=[prefix + actions], assistant_mask=[[0] * len(prefix) + [1] * len(actions)]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path)
    parser.add_argument("--image-digests", type=Path)
    parser.add_argument("--output", type=Path, default=PROTOCOL)
    parser.add_argument("--qualify", metavar="TRAIN_TASK_ID")
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--audit-results", nargs="+", type=Path)
    parser.add_argument(
        "--sft-results", nargs="+", type=Path, help="Print admitted assistant-masked batches as JSONL"
    )
    args = parser.parse_args()
    if args.audit_results:
        audit = TrainingTraceAudit(protocol=args.output)
        for path in args.audit_results:
            print(json.dumps(audit.screen(path)))
    elif args.sft_results:
        if not args.receipts:
            parser.error("--sft-results requires --receipts")
        for batch in sft_batches(args.sft_results, args.receipts, protocol=args.output):
            print(json.dumps(batch))
    elif args.qualify:
        if not args.receipts:
            parser.error("--qualify requires --receipts")
        print(
            json.dumps(
                qualify_task_podman(
                    args.qualify, receipts=args.receipts, protocol=args.output, parquet_dir=args.parquet_dir
                )
            )
        )
    else:
        result = build_protocol(
            parquet_dir=args.parquet_dir, image_digests=args.image_digests, output=args.output
        )
        print(
            json.dumps(
                {
                    key: len(result[key])
                    for key in ("train_pool", "external_dev_24", "external_gate_16", "deepswe_113")
                }
            )
        )
