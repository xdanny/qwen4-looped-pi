# Empirical Trajectory & Checkpoint Audit: Stage 1 (`joint_s1_warmup`) + `lp-0003` RLVR

**Date:** 2026-12-05 · **Cost:** `0 CU` (read-only disk audit + public Harness Hub API)  
**Budget Envelope:** `648.48 CU` balance · `133.05 CU` hard floor · **`515.43 CU` spendable** (`10.2–12.5 CU/hr` measured)  
**Target:** Push DeepSWE-113 (`effort=off`) and `external_dev_24` (`base_off = 10/24 = 41.7%`) past **`+20 to +40 pp`** under untouched Pi 4-tool harness.

---

## Executive Diagnosis: Why `lp-0003` Stayed Flat at `3/8 (37.5%)`

Four root causes — all directly proven by disk artifacts — explain why `lp-0003` has not yet broken out on `external_dev_8`:

1. **Stage 1 + `lp-0003` Induced a "Mute-Text → Verbatim-Bash-Loop" Trap on All 4 Remaining Failures:**
   - Our 31 Stage 1 winning `effort=high` demos kept planning inside `<think>`, leaving **`606/782 (77.5%)` of non-final turns with `0` visible chars** (`18.8c` mean non-final text vs `1,229c` final summary). Stripping `<think>` in Stage 1 (`ce 0.199 → 0.126`) drove `external_dev_8` non-final 0-text rate from **`68.9%` (`26.5c`/turn) in `base_off` → `96.6%` (`2.3c`) in `s1_t2` → `96.4%` (`2.3c`) in `lp-0003`**.
   - On **all 4 `turn_cap` failures in `lp-0003`** (`aiscript`, `caporal`, `dbt-databricks`, `numbat`), the model emitted **`0.0` visible chars across `249/249` turns**, made **`0` edits** (regressing from `s1_t2`, which edited 3 of the 4 and hit `1/1` F2P on `aiscript` and `10/11` F2P on `dbt-databricks`!), and fell into **exact verbatim bash copy loops** (`28×` identical `node -e` in `caporal`, `32×` identical `grep` in `dbt-databricks`, `4×` identical `grep` in `aiscript`; note vLLM `presence_penalty=1.5` only penalizes within a single turn, not across turns).
   - **Important nuance on `pion__webrtc-1539` (`5th` failure):** `s1_t2` and `lp-0003` **actually solved the functional PR in 13–14 turns** (`0/110 → 62/110` F2P, passing `TestWithMediaEngineUsesSharedInstance=True` and `TestNewAPI_Options=True` identically to `base_high`, cutting turns `64 → 14` and ctx `42.7k → 4.9k`). All 3 runs fail the same 48 DataChannel/ICE tests via identical `10.20s` `closePair` timeouts in the network-isolated container. Effectively, **`lp-0003` is `4/7` on container-clean tasks**, and **100% of the remaining gap (`4/4` failures) is silent-text bash paralysis**.
2. **RLVR Barely Moved Adapter Weights — Especially `loop` (`0.0067%`!) — Due to `10^-6` LR + Signal Starvation:**
   - Across `lp-0001..0003`, **`||lp-0003 - joint_s1_warmup|| / ||joint_s1_warmup||` is `0.0067%` on `loop`** (`core_lora.B` `1.18%`, `coda_lora.B` `1.13%`, `entry/mixer` gates `0.27%`, all 8 `T=3`/`rem1` gates **`0.0000%`**) and **`0.283%` on `pi`** (`pi.B` `22.8%`, `max|Δw| = 5.92e-5` — literally `3` Adam sign-steps × `2e-5`, vs Stage 1's `6.60e-4`).
   - Worse, **all 3 blocks combined yielded only `5` mixed groups** (`3` in B1 while `loop` was frozen, `2` in B2, and **`0` mixed groups in B3**!). Update 3 stepped exclusively on 1 all-solved efficiency group (`sanctuary-432`, `grad_norm = 0.0068`), applying pure token-brevity pressure with zero solve-vs-fail contrast — explaining the slight drift toward *more* silent 0-edit trajectories at `lp-0003`.
3. **Two Rollout-Pipeline Bugs Caused `71%–100%` `zero_std` Waste in Blocks 2 & 3:**
   - **`caikit__caikit-388` Infinite Audit-Reject Bug:** `TrainingTraceAudit._inspect()` checks every tool-output message against `Benchmark.patch_windows`. Two DeepSWE Helm solution patches contain the standard **Apache 2.0 license header** (`8/8` Apache-2.0 and `10/10` MIT license windows live in `Benchmark.patch_windows`!). When `caikit` prints its Apache header in Turn-1 tool output, it triggers a false-positive `instruction_matches_patch`. Because `scripts/run_rlvr_block.py:419-426` `continue`s without recording `audit_rejected` in `scheduler_state.json`, **`caikit` sits permanently at index 0 and burns 4 rollouts on every single future block** — and **`73/85 (86%)`** of untouched `unseen_qualified_ids` are MIT/Apache-2.0 repos carrying the same ticking false-positive risk!
   - **Overly Tight Rollout Caps (`40` ops / `28,672` ctx) Killed Every Multi-File Task into `all_failed`:** Every single `all_failed` group in Blocks 2 & 3 (`8/8` tasks) died to `40`-op `turn_cap` or `28k` `token_cap` — including `eslint-plugin-regexp-646` at **`133/158` F2P** on op 40, `miette-341` (`12` edits, `28k` cap), `semantic-release-847` (`9–13` edits, `40` ops), and `rinja-337` (died at `8–10` ops to `28k` ctx!). Raising rollout caps to **`48–52` ops / `40,960` ctx** converts `0/4` cap-deaths into high-signal `1/4–2/4` multi-file mixed groups.
4. **Fresh Harness Hub Live State (`pi` @ step 245, `oh-my-pi` @ step 104) Confirms Over-Compression Risk:**
   - `oh-my-pi` surged **`35.0% → 50.4%` (`+15.4 pp`)** in 104 steps while keeping `17.7` tool calls and `11.7k` output tokens. Meanwhile `pi` peaked at `r10 = 56.7%` (steps 124–133) and flattened to `46.0%` (last 10) as `out_tokens` fell `12.5k → 6.6k` and `zero_std` rose to `60.7%`. Keeping concise reasoning alive while trimming wasted ops is what separates `+15+ pp` breakouts from premature compression plateaus.

---

## 1. Forensic `external_dev_8` Trajectory Audit (`base_off` → `s1_t2` → `lp-0003` vs `base_high`)

### 1.1 Per-Task Metrics Across All 8 Tasks

| Task (`external_dev_8`) | Run | Rew / Cls | T / ops | 1st Ed / 1st Tst | Max Ctx / Out | Patch | F2P | P2P | Vis `c/T` (`0txt`) | B / R / EW (`B%`) | Dup Rd / Dup Bsh |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`aiscript-827`** (TS) | `base_off` | `0` turn_cap | 64/64 | — / — | 27.3k / 4.0k | 0 B | `0/1` | 368/368 | 15.9 (`47/64`) | 48/16/0 (75%) | 6 / 0 |
| | `s1_t2` | `0` turn_cap | 64/64 | 50 / 52 | 25.8k / 6.6k | 3.9 KB | **`1/1`** | 361/368 | 5.6 (`60/64`) | 62/1/2 (95%) | 0 / 0 |
| | **`lp-0003`** | `0` turn_cap | 64/64 | **— / —** | 17.6k / 4.0k | **0 B** | **`0/1`** | 368/368 | **0.0 (`64/64`)** | 59/5/0 (92%) | 2 / **3** |
| | `base_high` | **`1` solve** | 57/56 | 29 / 39 | 27.0k / 12.1k | 4.2 KB | `1/1` | 368/368 | 26.9 (`48/57`) | 36/14/6 (64%) | 7 / 0 |
| **`caporal.js-141`** (TS) | `base_off` | `0` test_fail | 1/0 | — / — | 1.8k / 16 | 0 B | `0/1` | 110/110 | 53.0 (`0/1`) | 0/0/0 (0%) | 0 / 0 |
| | `s1_t2` | `0` turn_cap | 64/64 | — / — | 20.9k / 7.3k | 0 B | `0/1` | 110/110 | **0.0 (`64/64`)** | 63/2/0 (97%) | 0 / **49** |
| | **`lp-0003`** | `0` turn_cap | 63/64 | **— / —** | 27.6k / 6.5k | **0 B** | `0/1` | 110/110 | **0.0 (`63/63`)** | 56/9/0 (86%) | 3 / **24** |
| | `base_high` | `0` http400 | 43/52 | 21 / 20 | 51.6k / 31.7k | 5.0 KB | `0/1` | 110/110 | 57.4 (`25/43`) | 45/1/6 (87%) | 0 / 0 |
| **`dbt-databricks-861`** (Py) | `base_off` | `0` turn_cap | 64/64 | 41 / 46 | 42.2k / 13.1k | 15.0 KB | **`10/11`** | 43/43 | 48.6 (`35/64`) | 44/11/9 (69%) | 0 / 2 |
| | `s1_t2` | `0` turn_cap | 62/64 | **9** / — | 23.7k / 6.8k | 2.9 KB | **`10/11`** | 43/43 | 0.5 (`61/62`) | 58/4/3 (89%) | 0 / 0 |
| | **`lp-0003`** | `0` turn_cap | 60/64 | **— / —** | 23.9k / 7.1k | **0 B** | **`0/11`** | 43/43 | **0.0 (`60/60`)** | 61/4/0 (94%) | 0 / **31** |
| | `base_high` | `0` test_fail | 36/38 | 10 / 17 | 17.5k / 8.1k | 5.0 KB | `10/11` | 43/43 | 53.8 (`27/36`) | 29/1/8 (76%) | 0 / 0 |
| **`pion__webrtc-1539`** (Go) | `base_off` | `0` turn_cap | 64/64 | — / — | 42.7k / 5.6k | 0 B | `0/110` | 0/0 | 1.4 (`63/64`) | 62/2/0 (97%) | 0 / 1 |
| | `s1_t2` | `0` test_fail* | **13/12** | **4 / 10** | **4.9k** / 1.3k | 3.4 KB | **`62/110`** | 0/0 | 52.8 (`12/13`) | 8/2/2 (67%) | 0 / 0 |
| | **`lp-0003`** | `0` test_fail* | **14/14** | **4 / 9** | **4.9k** / 1.4k | 3.4 KB | **`62/110`** | 0/0 | 51.4 (`11/14`) | 8/3/3 (57%) | 0 / 0 |
| | `base_high` | `0` test_fail* | 15/17 | 5 / 10 | 7.8k / 1.9k | 3.2 KB | `62/110` | 0/0 | 64.5 (`11/15`) | 10/3/4 (59%) | 0 / 0 |
| **`numbat-455`** (Rust) | `base_off` | `0` token_cap | 40/43 | 32 / — | 65.4k / 3.3k | 2.7 KB | `0/182` | 0/0 | 63.1 (`14/40`) | 19/17/7 (44%) | 7 / 0 |
| | `s1_t2` | `0` turn_cap | 63/64 | 58 / — | 55.3k / 5.5k | 3.0 KB | `0/182` | 0/0 | 3.7 (`57/63`) | 53/7/5 (82%) | 2 / 0 |
| | **`lp-0003`** | `0` turn_cap | 62/64 | **— / —** | 57.0k / 3.9k | **0 B** | `0/182` | 0/0 | **0.0 (`62/62`)** | 47/18/0 (72%) | 5 / 0 |
| | `base_high` | `0` http400 | 64/68 | 48 / — | 65.2k / 17.9k | 13.3 KB | `134/182` | 0/0 | 7.8 (`55/64`) | 39/16/13 (57%) | 9 / 0 |
| **`oauth2-client-95`** (TS) | `base_off`→`lp3` | **`1`→`1`** | 33→**20** | 7→8 | 23.8k→**14.5k** | 6.6 KB | `11/11` | 0/0 | 55→85 (`14/20`) | 11/6/4 (52%) | 2→**0** / 0 |
| **`ramda-adjunct-1713`** (JS) | `base_off`→`lp3` | **`1`→`1`** | 49→**42** | 14→**12** | 16.6k→17.3k | 4.8 KB | `8/8` | 435/435 | 44→27 (`37/42`) | 39/0/8 (83%) | 1→**0** / 3→**0** |
| **`click-1630`** (Py) | `base_off`→`lp3` | **`1`→`1`** | 15→15 | 6→**4** | 5.3k→**4.4k** | 2.0 KB | `2/2` | 33/33 | 61→41 (`13/15`) | 10/2/3 (67%) | 0 / 0 |

*\*`pion__webrtc-1539`: passes `TestWithMediaEngineUsesSharedInstance=True` and `TestNewAPI_Options=True` on `s1_t2`, `lp-0003`, and `base_high` alike; remaining 48 tests time out identically at `10.20s` in ICE/UDP loopback (`datachannel_test.go:37: closePair timed out`).*

### 1.2 Exact Behavioral Mechanism of the 4 Solvable Failures

- **Non-final visible text collapse:**
  - `base_off`: `222/322` (`68.9%`) non-final turns silent, mean **`26.5c`**/non-final turn.
  - `stage1_demo_collection` (31 `effort=high` wins): `606/782` (`77.5%`) non-final turns silent, mean **`18.8c`** (the previously reported `65c/turn` average was dominated by the `1,229c` final summary turn!).
  - `s1_t2` / `lp-0003`: **`343/355 (96.6%)`** and **`320/332 (96.4%)`** non-final turns silent, mean **`2.3c`**!
- **Exact copy-loop pathology under eval sampling (`temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`):**
  - `caporal.js-141`: `s1_t2` executed `cd /tmp && node -e "process.on('uncaughtException'...)"` **50 consecutive times (`T15–T64`)**; `lp-0003` executed `cd /tmp && node -e "const cp = require('child_process')..."` **28 times (`T34–T63`)** after hitting `Error: write EPIPE`.
  - `dbt-databricks-861`: `lp-0003` executed `grep -rn "quote" .../dataclass_schema.py ...` **32 consecutive times (`T29–T60`)** after getting `=== not implemented yet`, never making a single edit (`0/11` vs `10/11` in `s1_t2`).
  - `aiscript-827`: `lp-0003` ran 59 `bash` search commands (`0` edits) ending in a `4×` verbatim `grep -rn "then" /aiscript/test/parser.ts` loop (`T61–T64`).
  - `numbat-455`: `lp-0003` ran 62 silent turns (`47` bash, `18` read, `5` duplicate reads, `0` edits) exploring `tokenizer.rs`/`typed_ast.rs`/`arithmetic.rs` without ever committing to an implementation plan.
- **Why RLVR rollouts (`temp=0.8, top_p=1.0, top_k=-1`) rarely saw the loop (`4/104 = 3.8%` `dup_bash >= 3`):** Full-support `temp=0.8` breaks verbatim loops probabilistically during RL rollouts, whereas sharper `eval` sampling (`temp=0.7, top_p=0.8, top_k=20`) locks a silent, peaked Stage-1 policy (`ce=0.126`) into deterministic repetition! Restoring concise visible planning text + higher-LR RLVR solve-vs-fail separation breaks this attractor permanently under eval sampling.

---

## 2. Weight Delta Norms, RLVR Block Diagnostics, and `caikit` Root Cause

### 2.1 Exact Weight Deltas (`joint_s1_warmup` → `lp-0001` → `lp-0002` → `lp-0003`)

| Parameter Group | Param Count | `\|\|s1_joint\|\|` | `\|\|lp3 - s1\|\|` | Rel. Δ (`lp3/s1`) | `max\|Δw\|` (`lp3-s1`) | Step-by-Step `max\|Δw\|` (`u1 / u2 / u3`) |
|---|---:|---:|---:|---:|---:|---|
| **`TOTAL_loop`** | `18,961,280` | `210.149` | **`0.01409`** | **`0.0067%`** | `4.91e-6` | `0.0` (frozen) / `2.48e-6` / `2.43e-6` |
| `  core_lora.B` | `4,342,144` | `0.7134` | `0.00842` | `1.180%` | `4.91e-6` | `0` / `2.48e-6` / `2.43e-6` |
| `  coda_lora.B` | `1,084,416` | `0.3694` | `0.00418` | `1.133%` | `4.90e-6` | `0` / `2.48e-6` / `2.42e-6` |
| `  entry/mixers.gates` (`*_0`) | `245,760` | `0.4186` | `0.00116` | `0.277%` | `4.90e-6` | `0` / `2.48e-6` / `2.42e-6` |
| `  entry/mixers.gates` (`*_p3`, `*_rem1`) | `131,072` | `0.3518` | **`0.00000`** | **`0.000%`** | **`0.00`** | **Untouched — zero `T=3` rollouts!** |
| **`TOTAL_pi`** | `3,440,640` | `25.277` | **`0.07157`** | **`0.283%`** | `5.92e-5` | `2.00e-5` / `1.99e-5` / `1.94e-5` |
| `  pi.B` (readout LoRA) | `1,802,240` | `0.2352` | `0.05356` | **`22.77%`** | `5.92e-5` | `2.00e-5` / `1.99e-5` / `1.94e-5` |
| *Ref: Stage 1 `pi_warmup` (`s1_loop → s1_joint`)* | `1,802,240` | `0.0000` | `0.23521` | — | **`6.60e-4`** | 27 steps @ `3e-5` (`11.2×` larger `max\|Δw\|`) |

**Key quantitative takeaways:**
1. **Adam sign-step ceiling:** Every update moved each coordinate by `|Δw_i| ≈ lr` (`2.0e-5` on `pi`, `2.45e-6` on `loop`). Three updates at `2e-5 / 2.5e-6` physically cannot move `loop` weights out of their Stage-1 initialization (`0.0067%` total, `1.18%` on `core_lora.B`), and `carry_ablation.json` confirms Stage 1's held-out carry CE advantage is still tiny (`0.14053` vs `0.14098` = **`0.00044 nats`**, despite `max_hidden_delta = 44.0`).
2. **Parity & wall-time telemetry (`lp-0001..0003`):**
   - `parity_gate` is rock-solid (`mean_abs = 0.018–0.024 nats`, `p95 = 0.092–0.125`, `greedy = 96.9%–97.4%`, `clip_fraction = 0.0`!).
   - **Critical wall-time cost:** `lp-0001` (`22` chains, `90.7k` tok) = `2,609s` (`43.5m`); `lp-0002` (`13` chains, `69.7k` tok) = `1,870s` (`31.2m`); `lp-0003` (`7` chains, `15.9k` tok) = `862s` (`14.4m`). Empirical trainer cost is **`~120–144s/chain` (`~0.37–0.42 CU/chain`)** — so a full second mini-epoch (`μ=2`) over `16–20` chains costs **`+6–8 CU` (`~35–40m`) per update**!
3. **LR + `μ=2` Calibration Verdict:**
   - **Phase 2B `pi_lr = 6e-5, loop_lr = 1.2e-5` is well-calibrated for `μ=1`** (`3×` `pi`, `4.8×` `loop`; `10` updates = `6e-4` `pi` max shift matching Stage 1, `1.2e-4` `loop` shift = `24×` more loop adaptation than `lp-0001..0003`).
   - **Do NOT blindly combine `pi_lr=6e-5` with full `μ=2` on all groups!** Because `pi.B` already moved `22.8%` in 3 steps at `2e-5` (`7.6%/step`), `μ=2` at `6e-5` moves `pi.B` `~45%` per block and doubles trainer CU (`+6–8 CU/block`) while leaving epoch 2 effectively unclipped under `[0.85, 1.15]`.
   - **Optimal Hybrid:** Use **`pi_lr = 5e-5` (decaying to `1.5e-5`), `loop_lr = 1.2e-5` (decaying to `3e-6`)** with **selective `μ=2` ONLY on `mixed` groups** (skipping `all_solved` groups on epoch 2 to avoid amplifying brevity!) and **same-engine epoch-2 GSPO trust-region clipping `[0.999, 1.0015]` against cached `lp_ep0`**. Only run epoch 2 when `mixed_groups >= 3` (`~12–16` chains → `~+4.5 CU`, giving **2× pure solve-vs-fail steps per rollout block**).

### 2.2 Why Blocks 2 & 3 Starved (`zero_std = 71.4%` and `100%`) & `caikit__caikit-388` Exact Root Cause

| Block | Attempted | Mixed | All-Solved | All-Failed | Audit-Rej | Selected | Update `grad_norm` (`pi / loop`) | Root Bottleneck |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `block_0001` | 10 | **3** | 7 (kept 2) | 0 | 0 | 5 | `0.0247 / 0.0000` (loop frozen) | Easy Stage-1 tasks (`90%` solve rate) |
| `block_0002` | 8 | **2** | 1 | **4** | **1** (`caikit`) | 3 | `0.0241 / 0.0566` | `caikit` waste + `28k`/`40`-op cap killed 4/7 |
| `block_0003` | 8 | **0** | 3 (kept 1) | **4** | **1** (`caikit`) | **1** | `0.0027 / 0.0062` (**noise step!**) | `caikit` waste + `28k`/`40`-op cap + `max_groups=8` |

**Exact `caikit__caikit-388` diagnosis (proved on disk):**
- In `block_0002/group-00-caikit__caikit-388/0/trajectory.jsonl` Turn 1, `msg 3` (`role="tool"`, stdout of `ls`/file read) contains the verbatim **Apache 2.0 license header** (`"Licensed under the Apache License, Version 2.0..."`), which matches **56 32-word windows** in `Benchmark.patch_windows` sourced from `refs/deep-swe/tasks/helm-array-merge-strategies/solution/solution.patch` and `helm-unified-manifest-stream/solution/solution.patch`.
- Direct audit check proves **`8/8` Apache-2.0 header windows AND `10/10` MIT license header windows** sit inside `Benchmark.patch_windows`! Since **`73/85 (86%)`** of untouched `unseen_qualified_ids` are **MIT (`48`) or Apache-2.0 (`25`)**, ANY episode where the agent reads a file containing the standard license header gets falsely rejected as `instruction_matches_patch`!
- Compounding bug: `scripts/run_rlvr_block.py:419-426` skips `scheduler.record_group()` on `audit_rejected`, leaving `caikit__caikit-388` absent from `results/rlvr/scheduler_state.json` and forcing `DifficultyScheduler.next_task()` to re-run it as `group-00` on **every single block forever**.

**Multi-File Complexity Gap vs DeepSWE-113:**
- `stage1_wins` (`n=31`): median **`2` files / `3.0 KB`** (`≥5` files: `3/31 = 9.7%`).
- `untouched_unseen` (`n=85`): median **`3` files / `3.7 KB`** (**`43` tasks with `≥3` files, `26` with `≥5` files** — plenty of headroom!).
- `DeepSWE-113`: median **`6` files / `26.3 KB`** (`≥3` files: `112/113`, `≥5` files: `72/113`).
- In Blocks 2–3, every `≥4`-file task (`rezact` 4f/19KB, `rust-analyzer` 16f/29KB, `rinja` 7f/23KB, `miette` 4f/18KB, `eslint-plugin-regexp` 6f/8.4KB, `semantic-release` 11f/26.5KB) died at **`28k` `token_cap` or `40`-op `turn_cap`**, starving RLVR of multi-file mixed groups!

---

## 3. Fresh Harness Hub Live Trends (`https://harness-hub-harness-adapters-live.hf.space/api/state`)

Fetched live (`updated_at=1796437258`, `Qwen/Qwen4-35B-A3B`, `xhigh`, `UltraTerminal-Hard`, `max_steps=300`):

| Harness | Status / Step | First 10 SR | Peak `r10` SR (Steps) | Last 10 SR | Tool Calls (Early → Last 10) | Out Tokens (Early → Last 10) | Last 10 `zero_std` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`pi`** | training `245/300` | `37.4%` | **`56.7%`** (`124–133`) | **`46.0%`** (`226–245`: `47.8%`) | `21.6 → 16.0` (`-26%`) | `12,553 → 6,605` (`-47%`) | `60.7%` (up from `47%`) |
| **`oh-my-pi`** | training `104/300` | `35.0%` | **`50.4%`** (`95–104`) | **`50.4%`** (`101–104`: `53.6%`) | `17.5 → 17.7` (stable!) | `13,917 → 11,656` (`-16%`) | `51.1%` |
| **`opencode`** | training `127/300` | `38.4%` | `47.4%` (`33–42`) | `42.9%` (`126–127`: `51.8%`) | `19.5 → 20.8` | `11,842 → 10,229` | `55.7%` |
| **`codex`** | training `82/300` | `32.6%` | `39.9%` (`45–54`) | `35.5%` | `16.9 → 18.0` | `10,544 → 11,172` | `45.7%` |
| **`hermes`** | **stalled** `59/300` | `35.1%` | `36.6%` (`9–18`) | `36.4%` | `15.3 → 16.4` | `14,759 → 13,789` | `55.1%` |
| **`dsh`** | training `47/300` | `36.7%` | `42.5%` (`21–30`) | `37.5%` | `22.4 → 25.0` | `17,165 → 20,071` | `65.5%` |

**Actionable lessons from live Harness Hub:**
1. **`oh-my-pi` (`+15.4 pp` in 104 steps) beat `pi`'s late-stage trajectory (`46.0%` @ step 245) by NOT crushing reasoning tokens (`11.7k` vs `6.6k`) or tools (`17.7` vs `16.0`).** Once `pi` compressed output tokens below `7k`, solve rate stalled and `zero_std` jumped to `60.7%`. This directly validates dialing back `out_pen` (`0.08 → 0.02`) and protecting visible inter-tool planning!
2. **Checkpoint early and select on `external_dev_24`:** Both `pi` (`peak r10 = 56.7%` @ step 130) and `opencode` (`peak r10 = 47.4%` @ step 40) show non-monotonic curves — evaluating `external_dev_24` at `lp-0006` and `lp-0010`/`lp-0012` prevents deploying an over-compressed late checkpoint.

---

## 4. Top 3 Highest-Leverage Engineering Levers (Updates 4–12 + Phase 4)

### Lever 1 (P0 — Immediate, `0 CU` Fix): Unblock Rollout Yield & Fix `caikit` + Cap-Death Starvation
*Expected impact: Cuts wasted rollout CU by `~50%`, drops `zero_std` from `71–100% → <30%`, unlocks multi-file mixed groups immediately.*

1. **Fix `caikit__caikit-388` + MIT/Apache False Positives (`0 CU`, 2 surgical edits before Update 4):**
   - In `scripts/run_rlvr_block.py` (`L419–426`): record `audit_rejected` in `DifficultyScheduler` (retiring or permanently quarantining rejected task IDs in `scheduler_state.json`) so a rejected task NEVER re-runs.
   - In `src/qwen4_looped_pi/data_pipeline.py` (`TrainingTraceAudit`): keep `canary` and `prompt_overlap` on all trace fields, and keep full `patch` checking on `artifacts/model.patch`, **but strip/ignore standard Apache-2.0 & MIT SPDX license boilerplate windows from `patch_windows`** (or exclude boilerplate license headers from tool-output `instruction_matches_patch`) so the other **73 MIT/Apache repos** in `unseen_qualified_ids` stop failing audit whenever the agent reads a file header.
2. **Widen Phase 2B Rollout Caps & Gate Every Update on Mixed Signal:**
   - Raise `run_rlvr_iterations.py` rollout budget from `40 ops / 28,672 ctx / 12,288 out` → **`48 ops / 40,960 ctx / 16,384 out`** (Updates 4–6) and **`52 ops / 45,056 ctx / 18,432 out`** (Updates 7–12). Both remain safely under `eval` (`64 ops / 65k ctx`) and fit A100-80GB VRAM (`lp-0001..0003` peaked at `49–61 GiB`).
   - Raise `--max-groups 8 → 14` with `--target-mixed-groups 4 --max-all-solved-groups 1`, and **hard-gate `colab_stage2_rlvr_update.py` on `mixed_groups >= 2`** (never burn an update step on a `0`-mixed-group block again!).
   - Prioritize the **`43` untouched multi-file (`files >= 3`) tasks** in `unseen_qualified_ids` (especially the `26` `≥5`-file tasks) plus replay the 5 proven borderline tasks (`did-jwt`, `genji`, `moto`, `preact-render-spy`, `dailycodingproblem`) after cooldown.

### Lever 2 (P0 — Highest Policy Gain): Break the `0-Text` / `10^-6`-LR Stall via Calibrated Phase 2B LRs, Anti-Silence Shaping & Selective `μ=2` (Optional Targeted Multi-File Micro-SFT)
*Expected impact: Eliminates the `96.4%` mute-turn bash-loop trap and moves `loop` + `pi` weights by `15–25×` more real verifier-guided signal.*

1. **LR Calibration + Selective Mixed-Only `μ=2` (Updates 4–12):**
   - **Updates 4–6 (`T=2`):** Set **`pi_lr = 5.0e-5`, `loop_lr = 1.2e-5`** (cosine decay to `1.5e-5 / 3.0e-6` by Update 12).
   - **Selective `μ=2` GSPO mini-epochs:** On any block with `mixed_groups >= 3`, run mini-epoch 1 on all selected groups (`[0.85, 1.15]` vs `π_vllm`, caching `lp_ep0 = lp.detach()`), then run **mini-epoch 2 ONLY on the `mixed` groups** (excluding `all_solved` groups!) with **same-engine GSPO clip `[0.999, 1.0015]` against `lp_ep0`** (cost: `+4.5 CU/block`, doubling effective solve-vs-fail steps from `9 → 18` across Updates 4–12 without amplifying brevity!).
   - **If you prefer zero trainer code changes for Updates 4–6:** Run `μ=1` at **`pi_lr = 6.0e-5, loop_lr = 1.2e-5`** right away (faster: `~12 CU/iter`) and add selective `μ=2` only if `lp-0006` weight deltas / `ext24` show smooth under-fitting.
2. **Stop Penalizing Visible Planning Text in `shaped_reward()` (`training_rlvr.py:116-119`):**
   - Drop `out_pen` from **`0.08 → 0.02`** (or `0.0` through Update 9) while keeping `ops_bonus = 0.12` (normalized to `48`, matching the new rollout cap!) and `ctx_pen = 0.08` (`>20k`). Rewarding fewer ops + lean context WITHOUT punishing concise 1–2 sentence visible plans directly fights the `0.0c` verbatim-bash attractor.
3. **Contingent Surgical Cure if `lp-0006` Still Shows `>70%` Silent Non-Final Turns or `0-Edit` Loops (`~12 CU`):**
   - Rather than blindly adding more `<think>`-stripped `effort=high` demos (which are `77.5%` silent on non-final turns!), collect **8–10 harder multi-file (`files >= 4`) `train_pool` wins** (`~6 CU`) — filtering/preferring traces with concise inter-tool narration (or running at `effort=low`/concise-plan prompt on `train_pool` ONLY for SFT data generation so planning lives in visible `text` rather than stripped `<think>`!) — and run a **25-step joint SFT+KL refresh** (`~6 CU`) before Updates 7–12. Only trigger this if `lp-0006` on `external_dev_24` still exhibits `0-edit` / verbatim-bash loops!

### Lever 3 (P1 — Looped Architecture & Eval Discipline): Activate `T=3` RLVR (`Updates 7–12`), Gate on `external_dev_24` at `lp-0006`, and Run Lean `LoopCD-Hidden` `ω` Sweep
*Expected impact: Activates the untouched `T=3`/`rem1` carry gates, widens hidden carry delta (`0.00044 nats → >0.01 nats`) for `LoopCD-Hidden`, and guarantees statistically grounded checkpoint selection.*

1. **`external_dev_24` Gate at `lp-0006` + `T=2` vs `T=3` Probe (`~12.5 CU`):**
   - **Yes — definitely run `external_dev_24` (`T=2`) at `lp-0006` (`~10 CU`) AND `external_dev_8` (`T=3`, `~2.5 CU`).** `external_dev_8` has only 7 container-clean tasks (`1` flip = `12.5 pp`), whereas `external_dev_24` (`base_off = 10/24 = 41.7%`) gives a clean Go/No-Go gate (`target ≥ 14–15/24 = +16 to +21 pp` at `lp-0006`, `0` verbatim bash loops, `0-edit` rate `< 10%`).
2. **Add `T=3` RLVR Groups in Updates 7–12 (`~25–33%` of Groups):**
   - Because all 8 `*_p3` / `*_rem1` gate tensors have **`0.000000` RLVR delta** so far, dedicate **1–2 groups per block (or alternate 2 `T=2` blocks + 1 full `T=3` block)** on `≥4`-file tasks during Updates 7–12 (`max_ops=52, max_ctx=45k`). This co-trains the `T=3` gates directly on verifier rewards without needing a separate server per group if alternated by block (zero extra vLLM restarts!).
3. **Two-Stage Lean `LoopCD-Hidden` `ω` Sweep in Phase 4 (`~15 CU` total, saves `~15 CU`):**
   - In `apply_loop_cd_hidden(s_T, s_ref, ω, rms_match=True)` (`src/qwen4_looped_pi/loop_modules.py:142`), `z = s_T + ω(s_T - s_ref)`. Because current carry CE delta is small (`0.00044 nats`), `ω=0.05` is likely near-identity.
   - **Stage A (`~5 CU`):** Probe `ω ∈ {0.10, 0.25}` (`loop_cd_ref="first"`, `rms_match=True`) on `external_dev_8` against already-evaluated `ω=0.0` (at best depth `T=2` or `T=3`). If `ω=0.25` gains cleanly, check `0.35`; if it degrades, check `0.05`.
   - **Stage B (`~10 CU`):** Promote **only the single winning `ω`** to full `external_dev_24` for the 5-arm factorial (`B, P, L, LP, LP+LoopCD`) before freezing the single SHA-256 checkpoint for DeepSWE-113!

---

## 5. Exact Remaining Budget Allocation (`515.43 CU` Spendable above `133.05 CU` Floor)

| Phase / Milestone | Exact Workload | Est. CU | Cumul. Spent | Est. Balance | Go/No-Go Gate |
|---|---|---:|---:|---:|---|
| **Prep (`0 CU`)** | Fix `caikit` scheduler quarantine + license-header audit filter; raise rollout caps (`48 ops / 40k ctx`), `out_pen=0.02`, `mixed_groups >= 2` gate | **`0 CU`** | `0` | `648.5` | Unit test passes; `caikit` skipped |
| **Phase 2B (Updates 4–6)** | 3 `T=2` blocks (`4` mixed + `1` all-solved, `pi=5–6e-5, loop=1.2e-5`, selective `μ=2` on mixed) | **`45 CU`** | `45` | `603.5` | `≥10` new mixed groups; `loop` `core_lora.B` Δ `>10%` |
| **`lp-0006` Mid-Gate** | `external_dev_24` (`T=2`, `~10 CU`) + `external_dev_8` (`T=3`, `~2.5 CU`) | **`12.5 CU`** | `57.5` | `591.0` | **`ext24 ≥ 14/24 (+16 pp)`**, `0` verbatim bash loops |
| **Contingent Micro-SFT** | *Only if `lp-0006` still shows `0-edit`/silent loops:* 10 multi-file planning-rich demos (`~6 CU`) + 25-step SFT+KL refresh (`~6 CU`) | **`0–12 CU`** | `69.5` | `579.0` | Non-final `0txt < 40%`; 0-edit `< 10%` |
| **Phase 2C (Updates 7–12)** | 6 blocks (`4× T=2` + `2× T=3`, `52 ops / 45k ctx`, selective `μ=2` on mixed, `≥3`-file priority) | **`96 CU`** | `165.5` | `483.0` | `T=3` gates active; monotonic train & `ext8` SR |
| **`lp-0012` Eval Gate** | `external_dev_24` (`T=2` `~10 CU` + `T=3` `~12 CU`) | **`22 CU`** | `187.5` | `461.0` | **`ext24 ≥ 16–18/24 (+25 to +33 pp)`**; pick best `T` |
| **Phase 4 (Ablations + MLX)** | `ext24` arms `P` (`~10 CU`), `L` (`~11 CU`) *(reusing `B` & `LP`!)* + `LoopCD` `ω` probe (`ext8` `~5 CU` + winning `ext24` `~10 CU`) + `B` vs `LP` on `external_gate_16` (`~13 CU`) + MLX export (`~3 CU`) | **`52 CU`** | `239.5` | `409.0` | Freeze single best `LP` (+ `LoopCD` if `+≥1` solve on `ext24` & `gate_16`) |
| **Phase 5 (Final DeepSWE-113)** | Paired DeepSWE-113 `effort=off`: `B` (`~85 CU`, reusing 24 or `~105 CU` fresh) + `LP` (`~75–85 CU`) + secondary `deepswe_panel_24` (`~38 CU`) | **`205 CU`** | `444.5` | **`204.0`** | Paired McNemar `p < 0.01`, **net `+23 to +45 / 113` (`+20 to +40 pp`)** |
| **Safety Buffer** | Unallocated reserve strictly above `133.05 CU` hard floor (covers preemptions or 2 extra updates) | **`70.9 CU`** | — | **`≥133.05`** | Hard floor preserved with **`+70.9 CU`** margin |
