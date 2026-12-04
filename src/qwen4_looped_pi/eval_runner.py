"""First-attempt paired Pi evaluations with a fixed roster and repository-cluster inference."""

import argparse
import hashlib
import html
import json
import math
import os
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from .colab_ledger import atomic_json
from .data_pipeline import PROTOCOL, ROOT, materialize_external, rank
from .pi_pier_agent import EpisodeBudget, PiDeepSWEHarness, TaskSpec, verify_patch


def exact_mcnemar(wins, losses):
    if any(type(n) is not int or n < 0 for n in (wins, losses)):
        raise ValueError("Discordant pair counts must be nonnegative integers")
    n = wins + losses
    return min(1.0, (2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1))) / (1 << n))


def _quantile(sorted_values, q):
    position = (len(sorted_values) - 1) * q
    low = math.floor(position)
    return sorted_values[low] + (position - low) * (sorted_values[math.ceil(position)] - sorted_values[low])


def cluster_bootstrap(clusters, *, seed=13579, resamples=10000):
    """Resample whole repositories and retain all paired, task-weighted differences within them."""
    if not clusters or resamples < 10000:
        raise ValueError("At least one repository and 10,000 bootstrap resamples are required")
    aggregates = [(sum(clusters[k]), len(clusters[k])) for k in sorted(clusters)]
    if not all(n for _, n in aggregates):
        raise ValueError("Empty cluster")
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = rng.choices(aggregates, k=len(aggregates))
        draws.append(100 * sum(s for s, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return [_quantile(draws, 0.025), _quantile(draws, 0.975)]


def _valid_reward(r):
    if r is None or r.get("classification") == "transport_error":
        return None
    s = r.get("reward")
    return int(s) if type(s) in (float, int) and s in (0, 1) else None


def _outcomes(rows):
    wins = losses = both = neither = missing = 0
    low = high = 0
    for _, a, b in rows:
        a, b = _valid_reward(a), _valid_reward(b)
        low += (b or 0) - (1 if a is None else a)
        high += (1 if b is None else b) - (a or 0)
        if a is None or b is None:
            missing += 1
        elif a == b:
            both += a
            neither += 1 - a
        else:
            wins += b
            losses += a
    n = len(rows)
    complete = n - missing
    return dict(
        n=n,
        complete_pairs=complete,
        missing=missing,
        wins=wins,
        losses=losses,
        both_solved=both,
        neither_solved=neither,
        paired_diff_pp=None if missing or not n else 100 * (wins - losses) / n,
        complete_case_diff_pp=100 * (wins - losses) / complete if complete else None,
        attainable_diff_pp=[100 * low / n, 100 * high / n] if n else None,
    )


def _efficiency(results):
    solves = sum(_valid_reward(r) == 1 for r in results)
    out = dict(
        attempts=len(results),
        observed_attempts=sum(r is not None for r in results),
        solves=solves,
        graded=sum(_valid_reward(r) is not None for r in results),
    )
    for key in ("output_tokens", "prompt_tokens", "turns", "primitive_ops", "wall_seconds", "cu"):
        values = [r[key] for r in results if r is not None and r.get(key) is not None]
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
            raise ValueError(f"Invalid trial metric: {key}")
        total = sum(values) if len(values) == len(results) else None
        out[key] = dict(
            observed=len(values),
            total=total,
            per_solve=total / solves if solves and total is not None else None,
            mean=sum(values) / len(values) if values else None,
            median=median(values) if values else None,
        )
    return out


def paired_report(roster, baseline, adapter, *, seed=13579, resamples=10000):
    ids = [r["task_id"] for r in roster]
    if not ids or len(ids) != len(set(ids)) or (set(baseline) | set(adapter)) - set(ids):
        raise ValueError("Results and the unique preregistered task roster must match")
    rows = [(r, baseline.get(r["task_id"]), adapter.get(r["task_id"])) for r in roster]
    out = _outcomes(rows)
    clusters = defaultdict(list)
    by_language, by_repo = defaultdict(list), defaultdict(list)
    for r, a, b in rows:
        x, y = _valid_reward(a), _valid_reward(b)
        if x is not None and y is not None:
            clusters[r.get("family", r["repo"])].append(y - x)
        by_language[r["language"]].append((r, a, b))
        by_repo[r["repo"]].append((r, a, b))
    out.update(
        bootstrap_seed=seed,
        bootstrap_resamples=resamples,
        repository_clusters=len(clusters),
        complete_case_cluster_ci95_pp=cluster_bootstrap(clusters, seed=seed, resamples=resamples)
        if clusters
        else None,
        exact_mcnemar_p=exact_mcnemar(out["wins"], out["losses"]) if out["complete_pairs"] else None,
        per_language={k: _outcomes(v) for k, v in sorted(by_language.items())},
        per_repo={k: _outcomes(v) for k, v in sorted(by_repo.items())},
    )
    mutual = [row for row in rows if _valid_reward(row[1]) == _valid_reward(row[2]) == 1]
    out["efficiency"] = {
        name: {arm: _efficiency([row[j] for row in subset]) for j, arm in [(1, "baseline"), (2, "adapter")]}
        for name, subset in [("all", rows), ("mutually_solved", mutual)]
    }
    return out


def comparison_charts(reports, output):
    output = Path(output)
    rows = [
        (
            name,
            report["complete_case_diff_pp"],
            report["complete_case_cluster_ci95_pp"],
            report["complete_pairs"],
            report["n"],
        )
        for name, report in reports.items()
        if report["complete_case_diff_pp"] is not None
    ]
    if not rows:
        return []
    label = "Paired solve-rate difference (percentage points)"
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError:
        width, height = 850, 95 + len(rows) * 42
        x = lambda v: 220 + (v + 100) * 2.8
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14" fill="#17212b">',
            f'<text x="20" y="24">{label} · 95% repository-cluster intervals</text>',
            f'<path d="M {x(0)} 38 V {height - 42}" stroke="#888" stroke-dasharray="3 4"/>',
        ]
        for i, (name, delta, (lo, hi), complete, n) in enumerate(rows):
            y = 59 + i * 42
            parts.extend(
                [
                    f'<text x="20" y="{y + 4}">{html.escape(name)} ({complete}/{n})</text>',
                    f'<path d="M {x(lo)} {y} H {x(hi)}" stroke="#145a65" stroke-width="3"/>',
                    f'<circle cx="{x(delta)}" cy="{y}" r="5" fill="#145a65"/>',
                ]
            )
        for tick in (-100, -50, 0, 50, 100):
            parts.append(f'<text x="{x(tick)}" y="{height - 15}" text-anchor="middle">{tick:+d}</text>')
        (output / "paired-differences.svg").write_text("".join(parts) + "</g></svg>")
        return ["paired-differences.svg"]
    fig, ax = plt.subplots(figsize=(7.1, 1.9 + 0.54 * len(rows)), layout="constrained")
    color = "#145a65"
    for i, (_, delta, (lo, hi), _, _) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.scatter(delta, i, s=38, color=color, zorder=3)
    ax.set_yticks(range(len(rows)), [f"{name}   ({complete}/{n})" for name, _, _, complete, n in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.axvline(0, color="#68727b", lw=1, ls="--")
    ax.set_xlabel(label)
    ax.set_title("Paired outcomes with 95% repository-cluster intervals", loc="left", fontsize=12)
    ax.grid(axis="x", alpha=0.16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    names = ["paired-differences.svg", "paired-differences.png"]
    for name in names:
        fig.savefig(output / name, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return names


def _roster(protocol, split):
    if split in ("external_dev_24", "external_gate_16", "deepswe_113"):
        return protocol[split]
    if split == "deepswe_panel_24":
        ids = set(protocol[split])
        return [r for r in protocol["deepswe_113"] if r["task_id"] in ids]
    if split == "external_dev_8":
        rows = protocol["external_dev_24"]
        chosen = {
            min(
                (r["task_id"] for r in rows if r["language"] == lang),
                key=lambda t: rank("external-eight-v1", t),
            )
            for lang in {r["language"] for r in rows}
        }
        extra = sorted(
            (r["task_id"] for r in rows if r["task_id"] not in chosen),
            key=lambda t: rank("external-eight-v1", t),
        )
        chosen.update(extra[: 8 - len(chosen)])
        return [r for r in rows if r["task_id"] in chosen]
    raise ValueError(f"Unknown evaluation split: {split}")


def _validate_arms(protocol, configs):
    if not configs or set(configs) - protocol["arms"].keys():
        raise ValueError("Unknown model arm")
    managed = [bool(c.get("server_command")) for c in configs.values()]
    if any(managed) and not all(managed):
        raise ValueError("Declare a foreground server command for every arm in alternating mode")
    fingerprints = set()
    pi_hashes, loop_hashes = set(), set()
    endpoints = {}
    for name, c in configs.items():
        spec = protocol["arms"][name]
        for field in ("base_revision", "renderer_hash", "precision", "engine_revision", "model", "endpoint"):
            if not c.get(field):
                raise ValueError(f"{name} needs {field}")
        for field in ("depth", "pi", "loop"):
            if spec[field] != c.get(field):
                raise ValueError(f"{name} differs from preregistered {field}")
        if c.get("omega", 0.0) not in (protocol["loop_cd_candidates"] if spec["loop_cd"] else [0.0]):
            raise ValueError("Unexpected LoopCD coefficient")
        for enabled, key, hashes in [
            (spec["pi"], "pi_sha256", pi_hashes),
            (spec["loop"], "loop_sha256", loop_hashes),
        ]:
            if enabled:
                if not c.get(key):
                    raise ValueError(f"Missing {key} for {name}")
                hashes.add(c[key])
        fingerprints.add(
            tuple(c[x] for x in ("base_revision", "renderer_hash", "precision", "engine_revision"))
        )
        route = (c["endpoint"], c["model"])
        policy = (spec["depth"], spec["pi"], spec["loop"], c.get("omega", 0.0))
        if not all(managed) and route in endpoints and endpoints[route] != policy:
            raise ValueError("One live model route cannot represent different arm policies")
        endpoints[route] = policy
    if len(fingerprints) != 1 or len(pi_hashes) > 1 or len(loop_hashes) > 1:
        raise ValueError("Paired arms differ in backbone, runtime, renderer or shared adapter")


def _run_arm(harness, spec, directory, kwargs):
    # A transport replacement keeps the seed and original artifacts. Valid graded failures are final.
    observed = []
    for attempt in range(2):
        dest = directory / f"attempt-{attempt}"
        if (dest / "result.json").exists():
            result = json.loads((dest / "result.json").read_text())
        else:
            dest.mkdir(parents=True, exist_ok=True)
            if any(dest.iterdir()):
                result = dict(
                    task_id=spec.task_id,
                    reward=None,
                    classification="transport_error",
                    detail="Interrupted trial",
                )
            else:
                try:
                    result = harness.run(spec, dest, **kwargs)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    result = dict(
                        task_id=spec.task_id, reward=None, classification="transport_error", detail=str(exc)
                    )
            atomic_json(dest / "result.json", result)
        observed.append(result)
        if result.get("verifier_error"):
            patch = dest / "artifacts/model.patch"
            if patch.is_file() and hashlib.sha256(patch.read_bytes()).hexdigest() == result["patch_sha256"]:
                regrade = dest / "regrade"
                if not regrade.exists():
                    try:
                        begin = time.monotonic()
                        reward = verify_patch(
                            spec, patch.read_bytes(), regrade, timeout=kwargs["budget"].verifier_seconds
                        )["reward"]
                        result["wall_seconds"] += time.monotonic() - begin
                        result.update(
                            reward=reward,
                            classification=result["termination"] or ("solve" if reward else "test_fail"),
                            verifier_regraded=True,
                        )
                        result.pop("verifier_error")
                        atomic_json(dest / "result.json", result)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        result["regrade_error"] = str(exc)
            # If only verification failed, the captured submission is the only allowed input to any regrade.
            if result.get("verifier_error"):
                break
        if result["classification"] != "transport_error":
            break
    result = dict(result, attempt_dir=str(dest.relative_to(directory)), attempts=attempt + 1)
    if len(observed) > 1:
        measurements = (
            "output_tokens",
            "prompt_tokens",
            "turns",
            "primitive_ops",
            "agent_seconds",
            "wall_seconds",
        )
        result["accepted_attempt_metrics"] = {k: result.get(k) for k in measurements}
        for key in measurements:
            values = [r.get(key) for r in observed]
            result[key] = sum(values) if all(v is not None for v in values) else None
    atomic_json(directory / "result.json", result)
    return result


def run_evaluation(
    configs,
    output,
    *,
    split="external_dev_24",
    effort="off",
    workers=2,
    replicate=0,
    protocol=PROTOCOL,
    tasks_root=ROOT / "refs/deep-swe/tasks",
):
    registered = json.loads(Path(protocol).read_text())
    _validate_arms(registered, configs)
    if workers not in (2, 3):
        raise ValueError("Choose two or three local workers")
    roster = _roster(registered, split)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(
        split=split,
        effort=effort,
        replicate=replicate,
        arms=configs,
        roster=roster,
        protocol_sha256=hashlib.sha256(Path(protocol).read_bytes()).hexdigest(),
    )
    record = output / "run.json"
    if record.exists() and json.loads(record.read_text()) != plan:
        raise ValueError("Existing trials belong to a different paired design")
    atomic_json(record, plan)
    ordered = sorted(roster, key=lambda r: rank(f"eval-order-{replicate}", r["task_id"]))
    models = {
        name: PiDeepSWEHarness(
            c["endpoint"], c["model"], api_key=os.getenv(c["api_key_env"]) if c.get("api_key_env") else None
        )
        for name, c in configs.items()
    }
    names = list(configs)
    random.Random(int(rank("arm-order", str(replicate)), 16)).shuffle(names)
    budget = EpisodeBudget.for_effort(effort)

    def task(index_row, arm_block=None):
        index, row = index_row
        with tempfile.TemporaryDirectory(prefix="pi-eval-controller-") as tmp:
            root = (
                Path(tasks_root) / row["task_id"]
                if split.startswith("deepswe")
                else materialize_external(row["task_id"], Path(tmp) / row["task_id"])
            )
            spec = TaskSpec.load(root, base_commit=row["base_commit"])
            if split.startswith("deepswe") and spec.image.split("@")[-1] != row["digest"]:
                raise ValueError("Task image differs from the frozen evaluation manifest")
            if not spec.deep and spec.image != row["image"]:
                raise ValueError("External task image differs from the frozen evaluation manifest")
            seed = int(rank(f"pi-paired-{replicate}", row["task_id"])[:8], 16) % 2**31
            for arm in arm_block or names[index % len(names) :] + names[: index % len(names)]:
                directory = output / row["task_id"] / arm
                if (directory / "result.json").is_file():
                    continue
                c = configs[arm]
                policy = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
                _run_arm(
                    models[arm],
                    spec,
                    directory,
                    dict(
                        effort=effort,
                        seed=seed,
                        policy=policy,
                        budget=budget,
                        metadata=dict(arm=arm, depth=c["depth"], renderer_hash=c["renderer_hash"]),
                    ),
                )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        if all(c.get("server_command") for c in configs.values()):
            from .training_rlvr import command_server

            # One GPU process per arm. Rotate arm order between fixed task blocks.
            block_size = workers * 2
            indexed = list(enumerate(ordered))
            for start in range(0, len(indexed), block_size):
                shift = (start // block_size) % len(names)
                for arm in names[shift:] + names[:shift]:
                    c = configs[arm]
                    pending = [
                        item
                        for item in indexed[start : start + block_size]
                        if not (output / item[1]["task_id"] / arm / "result.json").exists()
                    ]
                    if not pending:
                        continue
                    with command_server(
                        c["server_command"], c["endpoint"], c["model"], output / f"serving-{start}-{arm}.log"
                    ):
                        list(pool.map(lambda item: task(item, [arm]), pending))
        else:
            list(pool.map(task, enumerate(ordered)))
    return analyze(output)


def analyze(output, *, cu_by_arm=None):
    output = Path(output)
    run = json.loads((output / "run.json").read_text())
    roster = run["roster"]
    results = {}
    for arm in run["arms"]:
        arm_results = {}
        for row in roster:
            path = output / row["task_id"] / arm / "result.json"
            if path.is_file():
                arm_results[row["task_id"]] = json.loads(path.read_text())
        if cu_by_arm is not None:
            # Measured arm total includes idle, startup and shutdown. Attribute by observed active GPU-serving time.
            total = cu_by_arm[arm]
            if not math.isfinite(total) or total < 0 or len(arm_results) != len(roster):
                raise ValueError("CU attribution requires a nonnegative measured arm total and all trials")
            weights = {k: v.get("agent_seconds") or 0.0 for k, v in arm_results.items()}
            seconds = sum(weights.values())
            if seconds <= 0 or any(v <= 0 for v in weights.values()):
                raise ValueError("Missing timing for CU attribution")
            for k, v in arm_results.items():
                v["cu"] = total * weights[k] / seconds
        results[arm] = arm_results
    pairs = {}
    for name in run["arms"]:
        if name != "B" and "B" in results:
            pairs[f"{name} − B"] = paired_report(roster, results["B"], results[name])
    if "LP+LoopCD" in results and "LP" in results:
        pairs["LP+LoopCD − LP"] = paired_report(roster, results["LP"], results["LP+LoopCD"])
    interaction = None
    factorial = ("LP", "L", "P", "B")
    if set(factorial) <= results.keys():
        grades = [[_valid_reward(results[a].get(r["task_id"])) for a in factorial] for r in roster]
        if all(None not in row for row in grades):
            interaction = 100 * sum(lp - l - p + b for lp, l, p, b in grades) / len(roster)
    report = dict(
        split=run["split"],
        effort=run["effort"],
        replicate=run["replicate"],
        pairs=pairs,
        factorial_interaction_pp=interaction,
        arm_efficiency={a: _efficiency([rs.get(r["task_id"]) for r in roster]) for a, rs in results.items()},
        cu_method="measured arm totals allocated in proportion to agent seconds" if cu_by_arm else None,
    )
    fields = (
        "reward",
        "classification",
        "attempts",
        "output_tokens",
        "prompt_tokens",
        "turns",
        "primitive_ops",
        "agent_seconds",
        "wall_seconds",
        "cu",
        "patch_sha256",
    )
    report["tasks"] = {
        r["task_id"]: {
            arm: {key: rs[r["task_id"]].get(key) for key in fields} if r["task_id"] in rs else None
            for arm, rs in results.items()
        }
        for r in roster
    }
    report["charts"] = comparison_charts(pairs, output)
    atomic_json(output / "analysis.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    run = sub.add_parser("run")
    run.add_argument(
        "--arms",
        type=Path,
        required=True,
        help="Frozen model aliases, adapter hashes, depths, renderer and runtime identities",
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--split",
        choices=["external_dev_8", "external_dev_24", "external_gate_16", "deepswe_panel_24", "deepswe_113"],
        default="external_dev_24",
    )
    run.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="off")
    run.add_argument("--workers", type=int, choices=(2, 3), default=2)
    run.add_argument("--replicate", type=int, default=0)
    analyze_args = sub.add_parser("analyze")
    analyze_args.add_argument("output", type=Path)
    analyze_args.add_argument(
        "--cu-by-arm", type=Path, help="JSON mapping arm names to measured Colab CU deltas"
    )
    args = parser.parse_args()
    if args.operation == "run":
        report = run_evaluation(
            json.loads(args.arms.read_text()),
            args.output,
            split=args.split,
            effort=args.effort,
            workers=args.workers,
            replicate=args.replicate,
        )
    else:
        report = analyze(
            args.output, cu_by_arm=json.loads(args.cu_by_arm.read_text()) if args.cu_by_arm else None
        )
    print(
        json.dumps(
            {
                arm: {
                    k: v
                    for k, v in r.items()
                    if k in ("n", "wins", "losses", "paired_diff_pp", "exact_mcnemar_p")
                }
                for arm, r in report["pairs"].items()
            }
        )
    )
