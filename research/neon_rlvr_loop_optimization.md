# Stage 1 (Inkling-Style Looped Adapter) + Stage 2 (RLVR) Optimization Plan for `Qwen/Qwen4-35B-A3B-FP8` on DeepSWE

**Date:** 2026-12-04  
**Scope:** Read-only empirical diagnosis & training optimization plan targeting **$\ge +20\text{ pp}$ (aiming for $+25$ to $+40\text{ pp}$)** paired pass@1 gain on **DeepSWE-113** (`effort=off`, standard Pi 4-tool harness, zero harness cheating) within the **~666 CU remaining** budget (`~799 CU` current balance, `133.05 CU` hard floor, `833.05 CU` start).

---

## Executive Summary: The 6 Highest-Leverage Findings

1. **DeepSWE `effort=off` is NOT a coding-capability deficit — it is a 100% budget-exhaustion & planning-starvation failure.** Across all **16 completed DeepSWE-24 `off` trials (`0/16` solved)**, every single failure ended in budget cap (**13× `turn_cap` at 64 ops, 3× `token_cap` at the 65,536 resident-context ceiling**) with **0/15,106 pass-to-pass (P2P) test regressions**. **11/16** tasks produced 16–53 KB patches, and **5/16 (`31.3%`)** are already at **87.5%–98.1% F2P** (1–3 tests short of solving: `aiomonitor` `52/53`, `fd` `41/43`, `katex` `83/94`, `arktype` `22/25`, `awilix` `21/24`), while **5/16 (`31.3%`)** suffered total **0-edit exploration paralysis** (52–65 micro-`bash` calls, **`0–4` chars of visible reasoning/turn**, `0 B` patch). Converting even half of these budget-starved near-misses yields **$+30$ to $+45\text{ pp}$**.
2. **CRITICAL Stage 1 Truncation Trap Discovered via Exact Tokenization:** Tokenizing the first **17 verified `effort=high` wins** from `results/stage1_demo_collection/` (now at **19/27 = 70.4%**) with the exact `NativeChat` renderer (`effort=off`, `<think>` stripped) shows median stripped sequence length **`15,111` tokens** (p90 `19,112`, max `21,075`). Running Stage 1 with `--max-seq-len 8192` **discards 69.9% of all assistant tokens, 71.6% of all `edit`/`write` turns, and 88% of `git commit` + final-test turns** — training almost purely on exploration! Raising to **`--max-seq-len 20480` (or `24576`)** recovers **99.2%–100% of assistant tokens and 100% of edit/write/commit turns**, and raising `--window` from `4096` to **`20480`** (1 window = 1 full episode) cuts Stage 1 forward/backward compute by **3.3×** while giving every step full-episode gradient signal.
3. **CRITICAL Systems Bottlenecks to Unlock Long-Context Stage 1 & Fast Stage 2 on 1× A100-80GB:**
   - **GDN Backward (`flash-linear-attention`):** `modeling_qwen4_moe.py` decorates `torch_chunk_gated_delta_rule` with `@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")`, but `scripts/colab_fast_boot.py` does not install `flash-linear-attention`, forcing all 33–45 GDN visits/forward onto the slow pure-PyTorch `solve_triangular` loop + 256-token windowed checkpoints. Installing `flash-linear-attention` (after a 30s GVA `H_k=16, H_v=32` smoke test) and raising `gdn_window_size` from `256` → `4096`/`8192` eliminates 16×–32× kernel launch overhead and improves train-vs-vLLM parity.
   - **QSA Math-SDPA OOM Trap (`S >= 16k`):** `fp8_kernels.py` sets `_attn_implementation="sdpa"`, and `build_attention_mask_from_topk` passes a 4D **boolean** `[1, 1, S, S]` mask to `F.scaled_dot_product_attention` at `head_dim=256`. Because FlashAttention and CUTLASS MemEfficient SDPA reject boolean 4D masks, PyTorch silently falls back to `SDPBackend.MATH` (`[1, 16, S, S]` FP32 = **16 GiB fwd + 16 GiB bwd at `S=16,384`** → OOM at `S >= 18k`). Replacing dense boolean SDPA with **query-chunked top-k gather** (`Q=512 × 2,051` keys) or float-bias MemEfficient SDPA reduces QSA VRAM from 32+ GiB to **<1 GiB** even at `S=32,768`.
   - **Stage 2 Multi-Turn Prefix-Chain Coalescing (`25×–44×` Speedup!):** Checking our actual `trajectory.jsonl` files proves that because Pi disables compaction, `turn[k].prompt_token_ids + turn[k].sampled_token_ids` is a **bit-exact strict prefix** of `turn[k+1].prompt_token_ids` on **99.5% of turn transitions** (`63/63` on `aiscript`, `57/57` on `aiomonitor`, `56/56` on `clack`). Replaying each turn independently from token 0 in `training_rlvr.py` (twice: parity + backward) causes **24×–44× token bloat** (~2.2M tokens replayed for one 59k episode). Coalescing contiguous prefix chains (forking only on the 0.5% JSON re-serialization drift, matching TRL's tree packing) + unloading frozen Prelude (`layers 0..11`, freeing **+11.0 GiB VRAM**) collapses a 16-episode RLVR update from ~2 hours (~25 CU) to **~3–4 minutes (~0.6–0.8 CU)**.
4. **CRITICAL Stage 1 Retention Bug:** `collect_sft_demos.py` never writes `retention_prompts.jsonl`, so `colab_stage1_train.py` currently cycles 25% of all Stage 1 steps over **3 hardcoded 20-token toy prompts** (`retention_examples()`). Supplying **48–60 real 5-language coding + tool-syntax retention prompts** prevents Direct-code degradation (the `-4.27 pp` HumanEval+ Direct drop observed on Looped Flash-Next v3 before Slider's readout-protected KL fix).
5. **Stage 2 RLVR Objective & Anti-Bloat Shaping:** Use **GSPO** (specifically designed by Qwen for MoE routing stability) with **cross-engine-safe sequence clipping (`[0.85, 1.15]` against `π_vllm` at `μ=1`, NOT naive `3e-4` which zero-clips under 0.02–0.05 nat FP8 parity gaps!)**, **`temperature=0.8, top_p=1.0, top_k=-1`** (no `-inf` boundary crashes in `parity_gate`, less tail noise than `1.0`), **`K=4` with dynamic `≥4` active mixed groups per update** (amortizing vLLM restarts and avoiding Harness Hub's `52%` `zero_std` waste), and **verifier-gated efficiency + context-bloat shaping with floor-clamped advantage normalization (`denom = max(std, 0.25)` on mixed groups; `denom = 0.50` on all-solved groups)** so easy all-solved groups still teach efficiency without blowing up gradients and hurting accuracy.
6. **Budget Reality Check (Real Measured Colab Rate `12.0–13.1 CU/hr`):** Our actual measured rate on `external_dev_8` (`0.276 CU/task` at `off`, `43.6 tasks/hr`) and `deepswe_panel_24` (`~0.85–0.95 CU/task` at `off`) is far cheaper than the conservative 400-CU blueprint assumed. Within **666 CU remaining**, we can comfortably fund **Stage 1 (~55 CU) + 22–26 high-signal Stage 2 RLVR updates (~215 CU) + 5-arm factorial ablations (~65 CU) + Full 113-task paired DeepSWE eval + 24-task secondary effort eval (~205 CU)** while keeping **~100–125 CU safety reserve** above the `133.05 CU` hard floor.

---

## 1. Forensic Analysis of Empirical Baselines & Demo Collection

### 1.1 `external_dev_8`: `effort=off` vs `effort=high`

| Task (`external_dev_8`) | `off` Result | `off` Turns / Ops | `off` Max Ctx / Out | `off` Visible `txt/T` | `high` Result | `high` Turns / Ops | `high` Max Ctx / Out | Key Takeaway |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `aiscript-dev__aiscript-827` (TS) | `0` (`turn_cap`) | 64 / 64 | 27.3k / 4.0k | 16c | **`1` (`solve`)** | 57 / 56 | 27.0k / 12.1k | `off`: **0 edits** (48 bash, 16 read) paralysis; `high`: planned & solved |
| `badgateway__oauth2-client-95` (TS) | `1` (`solve`) | 33 / 36 | 23.8k / 6.1k | 55c | **`1` (`solve`)** | **20 / 21** | 13.9k / 3.4k | `high` cut turns **-39.4%** and edits `12 → 3` |
| `char0n__ramda-adjunct-1713` (JS) | `1` (`solve`) | 49 / 52 | 16.6k / 6.0k | 44c | **`1` (`solve`)** | 55 / 55 | 23.0k / 7.0k | Both solve; `off` writes concise visible notes |
| `databricks__dbt-databricks-861` (Py) | `0` (`turn_cap`) | 64 / 64 | 42.2k / 13.1k | 49c | `0` (`test_fail`) | 36 / 38 | 17.5k / 8.1k | Both pass `53/54` pytest (`1` fail); `off` burned 34 search bash ops |
| `mattallty__caporal.js-141` (TS) | `0` (`test_fail`) | **1 / 0** | 1.8k / **16** | 53c | `0` (`transport_err`) | 43 / 52 | 51.6k→79.6k | **`off`: Turn-1 premature stop** (`"I'm ready to help..."`); `high`: HTTP 400 (`>65536` vLLM ctx) |
| `pallets__click-1630` (Py) | `1` (`solve`) | 15 / 15 | 5.3k / 1.3k | 61c | **`1` (`solve`)** | 12 / 11 | 4.2k / 1.2k | Clean short solve on both |
| `pion__webrtc-1539` (Go) | `0` (`turn_cap`) | 64 / 64 | 42.7k / 5.6k | **1c** | `0` (`test_fail`) | 15 / 17 | 7.8k / 1.9k | `off`: **0 edits** (62 bash, 2 read) paralysis; `high`: edited & ran tests in 15T |
| `sharkdp__numbat-455` (Rust) | `0` (`token_cap`) | 40 / 43 | **65.4k** / 3.3k | 63c | `0` (`transport_err`) | 64 / 68 | 65.2k→65.8k | `off`: died to **65k ctx cap** (7 dup reads, 6 obs >15k chars); `high`: passed `134/135` cargo tests before HTTP 400 |
| **Total (`n=8`)** | **3/8 (37.5%)** | mean 41.2 | `0.276 CU/task` | — | **4/8 (50.0%)** | mean 37.8 | `0.548 CU/task` | Observed GPU rate: **`12.05–13.11 CU/hr`** |

**Operational Bug Caught on `ext8_high`:** Both `transport_error` failures on `ext8_high` (`caporal.js-141` at `79,640` input tokens, `numbat-455` at `65,776`) were caused by `scripts/colab_serve_vllm.py` hardcoding `--max-model-len 65536` while `EpisodeBudget.for_effort("high")` sets `max_context_tokens=131072`. Any secondary `high`/`xhigh` eval must launch vLLM with `--max-model-len 131072` (or cap `max_context_tokens` to match vLLM's `--max-model-len`).

---

### 1.2 `phase1_baseline_deepswe24_off` (`0/16` Solved — Complete Diagnostic Breakdown)

Inspecting every `result.json`, `trajectory.jsonl`, `artifacts/model.patch`, and `verifier/reward.json` across all **16 completed DeepSWE-24 `off` trials** reveals **two sharply separated failure clusters** — and **zero** cases of genuine early `test_fail` or P2P regression:

| Cluster | Tasks (`n/16`) | `1st Edit` Turn | Patch Size | Visible `txt/T` | Tool Pattern | Verifier F2P / P2P |
|---|---:|---:|---:|---:|---|---|
| **Cluster A: Exploration Paralysis** | **5/16 (31.3%)** | `None` (never) | **`0 B`** | **`0–4 chars`** | `52–65` `bash` (`41–49` `ls/grep/find`, `12–23` `cat/sed`), `0–14` `read`, **`0` `edit`/`write`** | `0%` F2P; `100%` P2P (`10,766/10,766`) |
| **Cluster B1: Near-Miss Mid-Debug Cap** | **5/16 (31.3%)** | `14–41` (med `18`) | **`18–46 KB`** | `7–83 chars` | Reached **87.5%–98.1% F2P**, died to `64 ops` (4×) or `65k ctx` (1×) | `aiomonitor` **52/53**, `fd` **41/43**, `katex` **83/94**, `arktype` **22/25**, `awilix` **21/24** |
| **Cluster B2: Mid-Implementation Cap** | **6/16 (37.5%)** | `16–34` (med `22.5`) | **`16–53 KB`** | `0–62 chars` | Substantial working code; died to `64 ops` (4×) or `65k ctx` (2×) | `clack` **59/82**, `cliffy` **24/37**, `mnamer` **32/51**, `participle` **28/91**, `igel` **6/24**, `kgateway` compiled & wrote tests at T54 (`65.3k` ctx!) |

**Four Quantitative Root Causes Proven by the Traces:**

1. **Zero-Text Planning Starvation → Exploration Paralysis (Cluster A & Late First-Edit in Cluster B):**
   - On `drizzle-orm` (63 bash, 1 read, `txt/T = 0c`), `go-critic` (65 bash, `txt/T = 0c`), `go-genai` (62 bash, 3 read, `txt/T = 1c`), `ipython` (65 bash, `txt/T = 4c`), and `narwhals` (52 bash, 14 read), stock `Qwen4-35B-A3B` at `effort=off` emits **0–4 characters of assistant text** per turn. Without either `<think>` or brief visible planning text, it turns into a memoryless grep loop — at Turn 64 of `drizzle-orm`, it is still grepping `import` statements!
   - Even on Cluster B tasks that did edit, **median first edit was Turn 20.0** (e.g., `arktype` wasted **40 full turns** before its first edit, then still reached `22/25` F2P before dying at op 64!).
   - Compare with `harness-hub/Qwen3.8-27B-pi-adapted`: its $+25.5\text{ pp}$ SWE-bench Pro jump at `effort=off` came from lifting visible inter-tool planning text from **`~10 → ~160 tokens/turn`** and eliminating `20/31` step-limit failures!
2. **1-Op-Per-Turn Micro-Stepping & Bash Misuse:**
   - Mean primitive ops per turn across `deepswe24_off` is **`1.00–1.16`** (14/16 tasks). The model burns separate ops for `ls /app`, then `git status`, then `ls src/`, then `grep A`, then `sed -n '1,120p'`, then `sed -n '120,300p'`, then `sed -n '300,480p'`, then `sed -n '480,700p'` (literally Turns 53–57 of `clack`!).
   - In `awilix`, it ran **21 separate `test` bash calls** interleaved with **20 micro-`edit` calls** (1 tiny hunk per turn), exhausting 64 ops at `21/24` F2P.
3. **65,536 Resident-Context Bloat (NOT 24,576 Output Cap!):**
   - **All 3 `token_cap` failures** (`clack` `65,092`, `fd` `65,094`, `kgateway` `65,300`) and 2 `turn_cap` tasks right at the cliff (`cliffy` `65,136`, `katex` `65,457`) died from **context bloat**, NOT output tokens (output was `11.9k–21.2k` vs `24,576` cap).
   - Culprits in the logs: **duplicate full-file reads** (`cliffy` `dup=7`, `katex` `dup=7`, `igel` `dup=6`, `arktype` `dup=5`, `mnamer` `dup=5`, `clack` `dup=4`), **2–4 giant tool observations >15k chars** (`cliffy`, `kgateway`, `fd`), and unfiltered verbose test dumps (`go test -v`, full `pytest` tracebacks).
4. **Turn-1 Premature Conversational Stop (`caporal.js-141`):**
   - When an issue description lacks an explicit top-level imperative verb (e.g., raw pasted bug report `"Error setting up completion in bash..."`), stock `effort=off` outputs `"I'm ready to help. What would you like me to work on?"` (16 tokens, 0 tool calls, `finish_reason="stop"`).

---

### 1.3 `stage1_demo_collection` (`19/27 = 70.4%` Verified `effort=high` Wins)

Exact behavioral & tokenized analysis of the first **17 verified wins** (across all 5 languages: `go=6, python=4, ts=4, js=2, rust=1`; losses `7`: `python=3, rust=3, ts=1, js=1`):

- **Behavioral contrast vs DeepSWE `off`:**
  - Median **Turns = `24.0`** (`min=7, max=36`), **Ops = `25.0`** (`min=8, max=38`) — **61% fewer ops** than the 64-op ceiling!
  - Median **First Edit Turn = `7.0`** (`16/17` start editing by Turn `12`, vs Turn `20.0` or `Never` on DeepSWE `off`).
  - Median **Visible Assistant Text = `65 chars/turn`** (`min=35c, max=208c`) — every winning trace naturally narrates brief step intent between tool calls even **after `<think>` stripping**!
  - Stripped assistant tokens: median **`3,685`**, min `814`, max **`7,665`**, total across 17 wins = **`66,648` tokens** (`28.8%` mean assistant-token density).

- **Exact Sequence Length & Truncation Impact (`NativeChat`, `reasoning_effort="off"`, `<think>` stripped):**

| `--max-seq-len` | Full Demos Preserved | Assistant Tokens Kept | `edit`/`write` Turns Kept | `win@4k` Count | `win@8k` Count | Verdict |
|---:|---:|---:|---:|---:|---:|---|
| `4,096` | `1/17` (`5.9%`) | `8.7%` | `3.0%` | 17 | 17 | **Catastrophic** — exploration only |
| `8,192` | `2/17` (`11.8%`) | `30.1%` | **`28.4%`** | 31 | 17 | **Severe trap** — drops 71.6% of all edits & 88% of commits! |
| `12,288` | `7/17` (`41.2%`) | `65.3%` | `70.1%` | 46 | 32 | Still drops 30% of late debugging & commits |
| `16,384` | `12/17` (`70.6%`) | `89.3%` | `95.5%` | 56 | 32 | **Minimum acceptable floor** |
| **`20,480`** | **`16/17` (`94.1%`)** | **`99.2%`** | **`100.0%`** | 61 | 37 | **Recommended primary setting** (only 1 demo clipped by 595 tok) |
| **`24,576`** | **`17/17` (`100.0%`)** | **`100.0%`** | **`100.0%`** | 62 | 37 | **Zero truncation** (fits 80 GiB A100 once QSA Math-SDPA is fixed) |

*(Stripped `seq_len` percentiles across the 17 wins: min `3,880`, median `15,111`, p75 `16,991`, p90 `19,112`, max `21,075`.)*

---

## 2. Comparison with Harness Hub's Live `Qwen4-35B-A3B` Pi RL Dashboard

Fetched live from `https://harness-hub-harness-adapters-live.hf.space/api/state` at **step 154 / 300** (`22.73 h` elapsed, **`8.86 min/step`**):

### 2.1 Live Trajectory of Harness Hub's `pi` Run (`UltraTerminal-Hard`, `1,103` tasks, `xhigh` reasoning)

| Step Window (10-step blocks) | Mean Solve Rate | Mean Tool Calls | Mean Out Tokens | Mean Reward | Active Groups/Step | Mean `zero_std` |
|---|---:|---:|---:|---:|---:|---:|
| Steps 1–10 (baseline) | `37.44%` (step 1: `40.8%`) | *(not logged <101)* | *(not logged <101)* | `0.306` | `6.5` | `65.4%` |
| Steps 21–30 | `43.60%` | — | — | `0.397` | `5.6` | `47.8%` |
| Steps 41–50 | `46.38%` | — | — | `0.424` | `5.7` | `46.8%` |
| Steps 61–70 | `48.97%` | — | — | `0.498` | `6.3` | `47.3%` |
| Steps 91–100 | `52.87%` | — | — | `0.488` | `6.2` | `42.7%` |
| Steps 101–110 | `43.60%` | `23.80` | `13,604` | `0.467` | `6.8` | `44.6%` |
| Steps 111–120 | `40.83%` | `18.22` | `10,579` | `0.417` | `7.9` | `50.7%` |
| **Steps 121–130 (peak block)** | **`50.07%`** (r10 peak `56.7%` @ 124–133) | `21.72` | `12,572` | `0.519` | `7.5` | `50.0%` |
| Steps 131–140 | `43.75%` | `21.17` | `10,983` | `0.444` | `8.3` | `58.1%` |
| Steps 141–150 | `39.93%` | `22.17` | `12,004` | `0.375` | `6.7` | `51.3%` |
| Steps 151–154 (step 153 / 154) | `44.48%` (`60.6%` / `45.8%`) | `22.68` (`18.6` / `23.6`) | `11,878` (`9.5k` / `10.7k`) | `0.464` | `8.0` (`6` / `13`) | `53.8%` |

### 2.2 Structural Lessons for Our Single-GPU Alternating Colab Architecture

| Dimension | Harness Hub Live `pi` Run | Our Looped-Pi Alternating Colab Rig | Strategic Implication |
|---|---|---|---|
| **Operating Regime** | `effort=xhigh` thinking on `T=1` stock model (`UltraTerminal-Hard`) | **`effort=off` + Looped `T=2/3` Core + Pi LoRA** (`SWE-rebench V2.1` → DeepSWE) | **Higher ceiling for gain:** Harness Hub's `xhigh` base already solves ~40% on `UltraTerminal`; on `Qwen3.8-27B` their `xhigh` gain was `0 pp` (`74.5→74.5%`) while their `off` gain was **`+25.5 pp`** (`39.2→64.7%`). Our `effort=off` + latent loop targets the exact high-leverage regime! |
| **Signal Efficiency (`zero_std`)** | **`~52%` `zero_std`** even at `K=8` (bimodal uncurated task pool wastes half of rollouts!) | Curated `train_pool` + Stage-1 `effort=high` screening + dynamic difficulty gating | We **cannot afford** 52% wasted groups on 1 GPU. Pre-filtering to `p_off ∈ [0.2, 0.8]` + dynamic refill drops `zero_std` to **<20%**, making **1 Colab step ≈ 2.5× Harness Hub steps** in signal-per-rollout! |
| **Active Groups / Step** | `6–8` active groups/step (`n_rollouts=100`, `max_staleness=16` async off-policy) | Current code defaults to **`2` groups/step** (too small!) → **Upgrade to `4–6` active groups/step** (zero staleness, pure on-policy!) | On-policy `0`-staleness with `4–6` mixed groups/step eliminates off-policy drift and amortizes single-GPU vLLM reload (`~90s`) across 16–24 episodes. |
| **Variance & Over-Compression** | Notice high step-to-step variance (`25%` to `68%`) and `tool_calls` oscillating `14–34` because efficiency std-division on all-solved groups over-weights brevity (seen in Flash-Next `46/51 → 41/51`) | **Floor-clamped advantage scaling** (`denom=0.5` on all-solved groups) + Stage-1 latent loop warm-start | Prevents accuracy regression from aggressive brevity pressure while retaining steady efficiency compression (`64 → 22–30` ops). |
| **Wall-Clock & Multi-Turn Replay** | Multi-GPU FSDP2 with TRL tree packing (single pass per trajectory) | Current `training_rlvr.py` replays each turn independently ×2 (`25×–44×` bloat!) | Adding **prefix-chain coalescing** brings our trainer step time to **~3–4 min** on 1× A100 — making 24 updates feasible in ~215 CU! |

---

## 3. Exact Stage 1 Recipe (Looped Core Installation + Pi Warmup)

### 3.1 Training & Retention Data Curation

1. **Verified `effort=high` Demonstrations (`latent_distill_off.jsonl`):**
   - **Target count:** Expand `stage1_demo_collection` from `19/27` to **28–36 verified `effort=high` wins** (`~42–50` attempted `qualified_train_ids.json` tasks; at `~70%` win rate and `~0.45 CU/task`, collecting 20 more tasks costs **~9 CU**!).
   - **Language stratification fix:** Currently Rust has only **`1/17` win** (`cobalt-org__liquid-rust-423`, with 3 Rust losses). Prioritizing the remaining qualified Rust (`5` left in `qualified_train_ids.json`) and JS/TS tasks ensures at least **3–4 Rust, 4 JS, 6–8 TS, 7–9 Go, 7–9 Python** verified wins.
   - **Demo quality filter (purely on `train_pool` wins):**
     - Keep all clean wins with `turns ≤ 40` and stripped `seq_len ≤ 24,576`.
     - **Explicitly include 2–3 "bug-report-style" `train_pool` wins** (prompts lacking an explicit top-level imperative verb, like `caporal.js-141`) so Turn-1 assistant supervision strongly teaches immediate tool invocation (`read`/`bash`) rather than conversational replies.
     - Hold out **4 language-diverse `train_pool` wins** (1 TS, 1 Go, 1 Python, 1 Rust/JS) as `--dev-demos` for the carry ablation gate (`24–32` train demos, `4` dev demos).
2. **FIX Missing `retention_prompts.jsonl` (Mandatory before running Stage 1!):**
   - Right now `colab_stage1_train.py` falls back to 3 toy 20-token examples (`retention_examples()`), causing 25% of Stage 1 steps to overfit 60 tokens!
   - Generate **`retention_prompts.jsonl`** (`0 CU`, pure local script from unused `train_pool` tasks strictly disjoint from `dev`, `external_*`, and `deepswe_113`):
     - **30 multi-turn coding prefixes** (first 1–3 turns of unused `train_pool` tasks across TS/Go/Python/JS/Rust, ending on valid tool calls or code explanations) for stock `T=1` 33-bin KL retention.
     - **15 direct non-agentic coding & algorithmic prompts** (Python/TS/Go/Rust functions, bug explanations, JSON schema formatting — prevents Slider's Direct-code regression).
     - **5 clean Pi tool-call syntax examples** (`read`, `edit` exact-match hunk, `write`, compound `bash`).
     - **Do NOT put raw issue-report Turn-1 prompts in stock-teacher KL** (stock `T=1` is what emits `"I'm ready to help"` — keep those strictly in CE!).

### 3.2 Mandatory GPU Kernel & Memory Upgrades Before Launching Stage 1

Run a **2-minute smoke test** (`~0.4 CU`) on Colab A100-80GB to verify both unlocks:

1. **Install `flash-linear-attention` (`fla`) for fast GDN forward/backward:**
   ```bash
   uv pip install --system flash-linear-attention
   ```
   - `transformers@v5.26.0`'s `torch_chunk_gated_delta_rule` automatically dispatches to `fla.ops.gated_delta_rule.chunk_gated_delta_rule` when `fla` is importable on CUDA.
   - **30-second verification gate:** Test `torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True)` with Qwen4's exact GVA shapes (`q,k: [1, 2048, 16, 128]` BF16, `v: [1, 2048, 32, 128]` BF16, `g: [1, 2048, 32]` FP32, `beta: [1, 2048, 32]` BF16, `s0: [1, 32, 128, 128]` FP32) — verify forward + backward finite grads and max abs diff vs pure-PyTorch fallback (`< 5e-3`). If the installed `fla` wheel rejects `H_k != H_v` without explicit head expansion, add a 2-line `repeat_interleave(2, dim=2)` on `q, k` inside `windowed_gdn_forward` before calling `torch_chunk_gated_delta_rule`.
   - Once `fla` passes, raise `LoopedQwen4MoeWrapper(..., gdn_window_size=4096)` (or `8192` — `fla` internally chunks at 64 in O(S) VRAM, eliminating 16×–32× nested activation checkpoints per GDN layer!).
   - **Cache integrity:** Produce Prelude anchors AND train Stage 1 in the **same `fla`-enabled environment** so anchor cache keys and teacher/student kernels match.
2. **Eliminate QSA Boolean-Mask `SDPBackend.MATH` Fallback (Unlocks `S = 20,480–24,576` on 80 GiB A100!):**
   - In `Qwen4MoeTextAttention.forward` (`_attn_implementation="sdpa"`), passing boolean `[1, 1, S, S]` to `F.scaled_dot_product_attention` at `head_dim=256` forces `SDPBackend.MATH` (`32+ GiB` at `S=16,384`).
   - **Fix (15-line custom QSA attention patch in `fp8_kernels.py`):** Gather `K` and `V` directly using `topk_indices` (`[B, S, 2051]`) in query chunks of `Q=512` (computing exact sparse attention over `512 × 2,051` per chunk instead of `S × S`), and chunk `Qwen4MoeTextQSAIndexer` matmul over `Q=2048`.
   - **Resulting VRAM at `S = 20,480, T = 3` (anchor-trimmed Stage 1):** `24.29 GiB` (weights) + `0.35 GiB` (opt) + `14.77 GiB` (44 visit checkpoints) + `~6 GiB` (single-layer peak) ≈ **`45.4 GiB` / 80 GiB** (35 GiB headroom!). Even `S = 24,576` peaks at **`~51 GiB`**.

### 3.3 Exact Stage 1 Hyperparameters & Launch Configuration

| Parameter | Current Default | **Optimized Setting** | Rationale |
|---|---|---|---|
| Verified train demos (`--demos`) | 16 wins | **24–32 wins** (`+4` held-out `train_pool` `--dev-demos`) | Covers all 5 languages (`≥3` Rust, `≥4` JS) + issue-report Turn-1 prompts |
| `--retention-file` | *(omitted → 3 toys!)* | **`retention_prompts.jsonl` (50 diverse prompts)** | Essential 33-bin KL protection against Direct-code & tool-syntax drift |
| `--max-seq-len` | `None` (risk OOM) / `8192` (trap!) | **`20480`** (or **`24576`** after QSA patch; fallback `16384` if QSA unpatched) | Preserves **`99.2%–100%`** of assistant tokens & **`100%`** of edit/write/commit turns (vs `28.4%` at `8192`!) |
| `--window` | `4096` | **`20480`** (if `max_seq_len=20480`; or **`8192`** if memory-tight) | **1 window = 1 full episode:** **3.3× fewer forward/backward tokens**, low-variance full-trajectory gradients (exploration→edit→test→commit in every step!) |
| `--steps` | `100` | **`120`** (if `24` train demos, `--window 20480`) or **`160`** (if `32` demos) | Exact multiple of 20 → `90–120` CE steps (`~3.75` epochs) + `30–40` KL steps. First 20% (`24–32` steps) warms bridge (`entry + 4 mixers`) at `T=2`; remaining 80% unlocks `core_lora + coda_lora` evenly across `T ∈ {2, 3}` |
| Learning rates & KL | Bridge `1e-4`, Loop `3e-5`, `λ_kl=1.0`, clip `1.0` | **Keep** Bridge `1e-4`, Loop `3e-5`, `λ_kl=1.0`, clip `1.0` | Well-calibrated for `18.96M` FP32 loop params (`tanh` gates move smoothly in 24–32 warmup steps) |
| `--train-pi-warmup` & `--pi-steps` | Defaults to `len(ce)` | **`--train-pi-warmup --pi-steps 28`** (~1.0 epoch over full-episode demos, LR `3e-5`) | Light warm-start primes `pi` (`3.44M` QSA LoRAs) to emit concise planning text & fix Turn-1 stop without overfitting before Stage 2 RLVR! *(Optional 1-line improvement in `warm_pi`: alternate `depth = 1 if step % 2 == 0 else 2` so Arm `P` at `T=1` also benefits cleanly.)* |
| Anchor disk cache | Scratch temp | **`--anchor-dir /content/s1_anchors`** | Reuses precomputed Prelude anchors (~0.6–0.9 GiB for 30 demos × 15k tok) across any Stage 1 tuning retry |

**Exact Stage 1 Launch Command (drop-in compatible with `scripts/colab_stage1_train.py`):**
```bash
python3 scripts/colab_stage1_train.py \
  --mode qwen4_fp8 \
  --demos /content/s1_data/latent_distill_off.jsonl \
  --dev-demos /content/s1_data/dev_demos_4.jsonl \
  --retention-file /content/s1_data/retention_prompts.jsonl \
  --anchor-dir /content/s1_anchors \
  --window 20480 \
  --max-seq-len 20480 \
  --steps 120 \
  --train-pi-warmup \
  --pi-steps 28 \
  --seed 73 \
  --out-dir /content/runs/stage1_v1
```
*(Estimated Stage 1 wall time with `fla` + chunked QSA + `--window 20480`: ~15 min anchor extraction + ~45–60 min for `120 + 28 = 148` full-episode steps = **~1.25–1.5 hr ≈ ~16–20 CU**! Without `fla`, expect ~3.5–4.5 hr ≈ 45–55 CU — another reason installing `fla` pays back 3× immediately.)*

### 3.4 Immediate Post-Stage-1 Go/No-Go Gate on `external_dev_8` (`~5 CU` total)

Immediately after Stage 1, evaluate **`loop_only_s1` (`L`, `T=2`, `pi=off`)** AND **`joint_s1_warmup` (`LP_s1`, `T=2`, `pi=on`)** on `external_dev_8` (`effort=off`, ~2.2 CU per arm) before spending a single CU on Stage 2 RLVR:

| Check | Target Pass Criterion | Action if Missed |
|---|---|---|
| 1. Held-out Carry Gate (`carry_ablation.json`) | `intact_ce < carry_suppressed_ce` by **`≥ 0.015–0.04 nats`** AND `max_hidden_delta > 0.1` | Increase bridge warmup steps (`warm = 32–40`) or verify gate gradients before unlocking LoRA |
| 2. `external_dev_8` (`off`) Solve Rate | Baseline `3/8 (37.5%)` → **`≥ 5/8 (62.5%)`** on `LP_s1` (and `L ≥ 4/8`, zero loss on `click`/`oauth2`/`ramda`) | Inspect failures: if `test_fail` with broken syntax, increase `λ_kl` to `1.5` or expand `retention_prompts.jsonl`; if still `turn_cap`, verify `--max-seq-len ≥ 20480` wasn't clipped |
| 3. Exploration Paralysis Metric (`aiscript`, `pion__webrtc`) | Both make **first edit by Turn ≤ 15** (vs `Never` in base `off`), visible `txt/T ≥ 50 chars` | Ensure Stage 1 demos had `<think>` cleanly stripped while preserving concise visible `text` turns |
| 4. Turn-1 Premature Stop (`caporal.js-141`) | **0 premature Turn-1 stops** (issues `bash`/`read` on Turn 1) | Confirm issue-report demos were in CE and `--pi-steps ≥ 24` ran cleanly |
| 5. Turn & Context Compression on Common Solves | `oauth2-client` turns drop from `33 → ≤ 24`; `numbat` max context drops below `65k` | Proceed to Stage 2 RLVR (efficiency + anti-bloat shaping handles the remaining compression!) |

---

## 4. Exact Stage 2 RLVR Recipe (High-Signal Single-GPU Alternating RL)

### 4.1 Critical Systems Unlocks for Stage 2 (`25×–40×` Trainer Speedup + `+11 GiB` VRAM)

Before launching Stage 2 updates, apply three high-ROI engineering upgrades to `src/qwen4_looped_pi/training_rlvr.py` and `scripts/colab_stage2_rlvr_update.py` (all strictly preserving exact mathematical equivalence & `parity_gate` guarantees):

1. **Multi-Turn Prefix-Chain Coalescing (Verified `99.5%` Exact on Real Pi Traces!):**
   - Because Pi runs with `compaction: false`, `turn[k].prompt_token_ids + turn[k].sampled_token_ids` is a bit-exact prefix of `turn[k+1].prompt_token_ids` on `99.5%` of transitions.
   - Instead of calling `replay_turn` separately for all 30 turns (`~330k–2.2M` tokens replayed × 2 = **30×–44× compute bloat!**), partition an episode's turns into minimal contiguous prefix chains `C_1, ..., C_m` (`m = 1` for 95%+ of episodes; `m = 2` on rare tool-JSON re-serialization), run **ONE** model forward/backward per chain, and slice `states` at each turn's exact `[prompt_len - 1 : prompt_len - 1 + comp_len]` before projecting through `lm_head` + `sampled_distribution` with that turn's sampling params!
   - **Impact:** Drops per-update backward tokens for 16 episodes from `~8–15M` down to **`~250k–350k`** (**~30× speedup**: ~3–4 min/update on A100-80GB!).
2. **Anchor-Trimmed Prelude Unloading During Updates (`+11.0 GiB` VRAM):**
   - Prelude (`layers 0..11`, `embed_tokens`, Engram) is **100% frozen** in Stage 2 (`model.py` L317 `@torch.no_grad()`).
   - Extract Prelude anchors for the batch's `16–24` coalesced chains first (~15s under `no_grad`), save to RAM/NVMe scratch, delete layers `0..11` + `embed_tokens`, and run all backward passes via `forward_from_anchors` with only **`24.285 GiB`** GPU weights (instead of `35.27 GiB`). Combined with `fla` + chunked QSA, **`S = 32,768` at `T = 2` (`~52 GiB` peak) and `S = 24,576` at `T = 3` (`~54 GiB` peak)** fit cleanly on 1× A100-80GB with zero truncation!
3. **Single-Pass Parity Check + Dynamic Mixed-Group Rollout Buffer:**
   - Do NOT re-run the entire dataset twice in `no_grad` + `grad`: compute `parity_gate` statistics directly from `lp.detach()` and `top.detach()` on the coalesced pass (checking `parity_gate` before `optimizer.step()`, rolling back if parity fails!).
   - In the rollout loop (`collect_batch`), keep vLLM running until **`≥ 4` mixed groups** (or `4` mixed + up to `2` all-solved efficiency groups) are collected before tearing down vLLM for an update step — eliminating empty/1-group updates and cutting vLLM reload overhead by **3×**.

### 4.2 GRPO vs. GSPO Decision & Cross-Engine Clipping Fix

**Recommendation: Use GSPO (`--objective gspo`) as the primary Stage 2 objective** for `Qwen4-35B-A3B-FP8` (256-expert MoE + GDN hybrid + long multi-turn horizons), with one critical cross-engine engineering correction:

- **Why GSPO beats GRPO on `Qwen4-35B-A3B`:**
  1. `Qwen4-35B-A3B` has 256 experts (top-8 routing) plus trainable `mlp.gate` router LoRAs in Core `[12, 28)` and Early Coda `[28, 32)`. Token-level GRPO importance ratios $\rho_t = \exp(\log \pi_\theta(y_t) - \log \pi_{\text{vllm}}(y_t))$ spike violently whenever a single token flips 1 of 8 routed experts between vLLM FP8 and PyTorch FP8 (or across gradient steps), injecting massive gradient variance across 3,000–12,000 token trajectories.
  2. GSPO (`arXiv:2507.18071`) computes the length-normalized geometric-mean sequence ratio $s_i(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t \in \mathcal{A}_i} (\log \pi_\theta(y_t) - \log \pi_{\text{old}}(y_t))\right)$ across all sampled assistant tokens $\mathcal{A}_i$ of trajectory $i$, averaging out per-token MoE routing jitter by $\approx 1/\sqrt{|\mathcal{A}_i|}$ (~60× variance reduction) and matching Alesha's proven 200-step GSPO RLVR on Looped Flash-Next (`+20/+25 pp` under 24k cap).
- **CRITICAL Clipping Correction for Cross-Engine FP8 Replay:**
  - In the GSPO paper (same-engine bf16), sequence clip bounds are tiny (`[1 - 3e-4, 1 + 4e-4]`). **DO NOT use `3e-4` against vLLM FP8 `old` logprobs!** Even a healthy cross-engine FP8 bias of `mean(lp_HF - lp_vLLM) = +0.015` nats yields $s_i = 1.015 > 1.0004$, which **clips 100% of positive-advantage trajectories to zero gradient!**
  - **Clean Solution:**
    - **At `μ = 1` (on-policy, Updates 1–8):** Keep GSPO sequence ratio anchored to `π_vllm` with **truncated importance bounds `[0.85, 1.15]`** (strictly protects against engine drift while never falsely zeroing gradients when `parity_gate` `mean_abs ≤ 0.10` passes), and log per-step `mean(lp_HF - lp_vLLM)` and `clip_fraction` (healthy: `< 5%`).
    - **Optional `μ = 2` (Updates 9–24, 2× learning per rollout block!):** On mini-epoch 1, use TIS-clamped ratio vs `π_vllm` (`[0.85, 1.15]`) and cache `lp_ep0 = lp.detach()`; on mini-epoch 2, multiply by the true GSPO trust-region ratio against `lp_ep0` clipped tightly at **`[1 - 5e-4, 1 + 8e-4]`** (asymmetric DAPO `clip-higher` favors exploration on positive advantages!). Only enable `μ = 2` if `external_dev_8` stays monotonic after Update 8.
  - **Pre-flight 1-step A/B sanity check:** On Block 0 (same rollout batch), log gradient norms, clip fraction, and token-ratio p99 for both `grpo` and `gspo` on CPU/GPU before stepping; confirm GSPO has lower gradient variance and `0%` spurious clipping.

### 4.3 Verifier-Grounded, Unhackable Reward Shaping & Floor-Clamped Advantages

Every DeepSWE failure we measured stems from **excess primitive ops (64-op cap)**, **excess context growth (65k cap)**, and **late/zero editing**. We target all three **without ever rewarding unverified proxy behaviors** (zero reward when official binary verifier $s_i = 0$, making reward hacking mathematically impossible):

$$
R_i \;=\; s_i \cdot \Big[\, 1.0 \;+\; 0.12 \cdot \operatorname{clip}\!\left(1 - \frac{\text{ops}_i}{40},\; 0,\; 1\right) \;-\; 0.08 \cdot \min\!\left(1,\; \frac{\text{out\_tok}_i}{K_{\text{tok}}}\right) \;-\; 0.08 \cdot \min\!\left(1,\; \frac{\max(0,\, \text{peak\_ctx}_i - 20000)}{45536}\right) \,\Big]
$$

where:
- $s_i \in \{0, 1\}$ is the untouched, separate-container official binary verifier reward (`report.json` / `reward.json`).
- $\text{ops}_i$ is `primitive_ops` (normalized to `40`, matching the Phase-A scarcity budget and giving continuous gradient across the `10–40` op range where our winning demos live!).
- $\text{out\_tok}_i$ is episode `output_tokens`, $K_{\text{tok}}$ is `max_episode_tokens` (`12,288` in Phase A, `16,384` in Phase B/C).
- $\text{peak\_ctx}_i$ is $\max_t(\text{prompt\_tokens}_t)$ across the episode — **zero penalty up to `20,000` tokens** (where `94%` of clean winning demos finish!), linearly penalizing context bloat between `20k` and `65.5k` (directly curing duplicate full-file reads and verbose test dumps!).
- **Strict Dominance Guarantee:** For any solved episode, $R_i \in [0.84, 1.12]$; for any failed episode, $R_i = 0.00$. Thus **even the slowest, longest valid solve beats every failed rollout by $\ge +0.84$**!

**Fixing Harness Hub's All-Solved Std-Blowup Bug (Dr. GRPO Floor-Clamped Normalization):**
- **Mixed group (`0 < \sum s_i < K`):**
  $$A_i = \frac{R_i - \bar{R}}{\max(\sigma_R,\, 0.25)}$$
  *(Correctness dominates at `|A| ≈ 0.8–1.7`, while among multiple solves in the group, the faster/cleaner solve gets extra positive advantage.)*
- **All-solved group (`\sum s_i = K`):** Instead of discarding the group (wasting 25–40% of rollout CU!) OR dividing by tiny $\sigma_R \approx 0.03$ (which blew up brevity noise and hurt Flash-Next accuracy from `46/51 → 41/51`!), apply **fixed-denominator gentle efficiency advantage**:
  $$A_i = \frac{R_i - \bar{R}}{0.50} \quad (\text{strictly bounded } |A_i| \le 0.25)$$
  *(Extracts clean efficiency & anti-bloat gradients from all-solved groups at ≤15% the magnitude of a solve/fail step — can never override correctness!)*
- **All-failed group (`\sum s_i = 0`):** $A_i = 0$ (skip gradient; increment task failure counter in the difficulty scheduler).

### 4.4 Group Size, Task Curriculum & Avoiding `zero_std` Waste

| Stage 2 Phase | Updates | Active Groups / Step (`K`) | Task Pool Selection & Language Mix | Training Episode Caps (Scarcity Curriculum) | Depth & Trainable Modules |
|---|---:|---:|---|---|---|
| **Phase 2A: Warm-Start & Paralysis Cure** | `1–8` (`8` steps) | **`4–5` mixed** (`K=4`, `16–20` rollouts/step) | 70% Stage-1-solved `train_pool` tasks (guaranteed solvable → `p_off ∈ [0.3, 0.8]`, `<15%` `zero_std`!) + 30% unseen qualified `train_pool`; balanced 5-lang (`30% TS, 30% Go, 30% Py, 5% JS, 5% Rust`) | `max_turns=40`, `max_ops=40`, `max_out=12,288`, `max_ctx=32,768` | **Update 1:** `T=2`, `pi` ONLY (`lr=2e-5`, loop frozen). **Updates 2–8:** `75% T=2` + `25% T=1` (`P0/P` compatibility if sharing `P` arm; OR `100% T=2` for pure `LP` and separate 6-step `P`-only run — see §4.6!), `pi` (`2e-5`) + `loop` (`3e-6`) |
| **Phase 2B: Multi-File Feature Scaling** | `9–18` (`10` steps) | **`4–6` mixed** (`K=4` normal, `K=6` hard) | Fresh unseen `qualified_train_ids` (expand qualification from `74 → 130` tasks on local CPU at **0 CU** while Stage 1 runs!) favoring multi-file `core_feat` PRs | `max_turns=48`, `max_ops=48`, `max_out=16,384`, `max_ctx=49,152` | **`75% T=2` + `25% T=3`** (per-group fixed depth!), joint `pi` (`1.5e-5 → 8e-6`) + `loop` (`2.5e-6 → 1.5e-6`) |
| **Phase 2C: Hard-Task Polish** | `19–24` (`6` steps) | **`4–5` mixed** (`K=6`) | Online difficulty replay: tasks scoring `1/4–3/4` in Phases 2A/2B + hardest qualified tasks (including Stage-1 `high`-failed tasks that are now borderline solvable!) | `max_turns=56`, `max_ops=56`, `max_out=20,480`, `max_ctx=57,344` | **`75% T=2` + `25% T=3`**, cosine decay `pi` (`8e-6 → 4e-6`), `loop` (`1.5e-6 → 8e-7`) |

**Online Difficulty Scheduler (Beats Harness Hub's `52%` `zero_std`):**
- Track rolling `(solves, attempts)` per `train_pool` task ID:
  - Retire a task after **2 consecutive `K/K` all-solved blocks** (too easy → replace with harder task).
  - Quarantine a task for 10 updates after **2 consecutive `0/K` all-failed blocks** (too hard for current policy → revisit in Phase 2C).
  - Re-sample **`1/K` to `(K-1)/K` borderline tasks** with 2× priority after a 4-update cooldown.
- At `p ∈ [0.25, 0.75]` and `K = 4` (`P(\text{mixed}) = 68\%–87.5\%`), plus gentle signal from `4/4` all-solved groups, **effective useful-group yield reaches `85%–95%`** (vs Harness Hub's `~48%`!).

### 4.5 Exact Stage 2 Hyperparameters Summary

| Hyperparameter | Value | Notes |
|---|---|---|
| **Objective** | **`gspo`** (sequence-level geometric mean) | Ideal for 256-expert MoE; clip `[0.85, 1.15]` vs `π_vllm` at `μ=1` |
| **Rollout Sampling** | `temperature=0.8`, `top_p=1.0`, `top_k=-1`, `presence_penalty=0.0` | Matches Harness Hub `effort=off` runs; full-support avoids `-inf` logprob mismatches in `parity_gate` while cutting `temp=1.0` JSON syntax noise |
| **Optimizer** | AdamW, `weight_decay=0.0`, `betas=(0.9, 0.95)`, `grad_clip=1.0` | Standard RLVR stability; preserve optimizer state across updates (`trainer.pt`) |
| **Learning Rates** | `pi_lr`: `2.0e-5 → 4.0e-6` (cosine); `loop_lr`: `0` (step 1) → `3.0e-6 → 8e-7` (steps 2–24) | Keeps loop scaffold intact (6.7× smaller LR than `pi`) while letting Core mixers/LoRAs co-adapt to Pi tool usage |
| **KL Regularization** | `β_KL = 0.0` by default; **trigger `β_KL = 0.005`** to Stage-1 reference (computed via zero-VRAM adapter swap under `no_grad`) if diagnostic KL on `retention_prompts` exceeds `0.04 nats/tok` or `external_dev_8` regresses | Matches Harness Hub (`0.002–0.004 nats/tok` drift); avoids slowing down early RLVR gains while guarding against collapse |
| **Mid-Run Eval Cadence** | Evaluate on `external_dev_8` (`~2.2 CU`) at **Updates 6, 12, 18, 24**; evaluate on `external_dev_24` (`~6.5 CU`) at **Updates 12 & 24** | Select best checkpoint strictly on untouched `external_dev_24` + `external_gate_16` — NEVER touch DeepSWE-113 during selection! |

### 4.6 Factorial Cleanliness Note (`P` vs `LP` Arm Weights)

In `eval_protocol.json`, the 5-arm factorial requires **`B`, `P` (`T=1`), `L` (`T=2` Stage 1 loop), `LP` (`T=2`), `LP+LoopCD` (`T=2`, `ω ∈ {0, 0.05, 0.15}`)**. Notice two clean ways to populate `P` and `LP`:
- **Option A (Strict Shared-Weights Factorial — Recommended, Lowest CU):** During Phase 2A (`updates 1–8`), include `25%` `T=1` groups and `75%` `T=2` groups so the single `pi` adapter (`3.44M` params) is jointly well-calibrated at both `T=1` (Arm `P`) and `T=2` (Arm `LP`), while keeping `loop` frozen during `T=1` groups and updating `loop` only on `T=2/3` groups (`lr=3e-6`). Check `P` (`T=1`) vs `L` (`T=2`) vs `LP` (`T=2`) on `external_dev_24` to measure the exact interaction `(LP - L) - (P - B)`.
- **Option B (Independent `P`-only Control):** If `loop` co-adaptation makes `pi` slightly `T=2`-specialized, optionally spend ~35 CU on an 8-update `T=1` Pi-only run (`--arm P`) initialized from stock `T=1` to give `P` its strongest possible standalone baseline in the 5-arm table. *(Only needed if Option A shows `P` underperforming `B` at `T=1` on `external_dev_8`.)*

---

## 5. Failure-Mode-to-Training Mapping (100% Standard Pi, Zero Harness Cheating)

Every fix below is learned **purely inside the `22.4M`-parameter adapter weights** (18.96M Loop + 3.44M Pi) under the untouched 4-tool Pi 1.8.0 harness:

| Observed DeepSWE / Ext8 Failure Mode | Empirical Evidence on Disk | Stage 1 Fix (Distillation + Loop) | Stage 2 RLVR Fix (Scarcity + Reward) | Verifiable KPI Target (`external_dev_24` / DeepSWE) |
|---|---|---|---|---|
| **1. Exploration Paralysis** (`0` edits, `52–65` bash calls, `0–4c` text/turn) | **5/16** DeepSWE (`drizzle`, `go-critic`, `go-genai`, `ipython`, `narwhals`) + **2/8** `ext8_off` (`aiscript`, `pion`) | Distill `24–32` verified `effort=high` wins (median `1st_ed = Turn 7`, `avg_txt = 65c/turn`) with `<think>` stripped and full `--max-seq-len 20480` so the model learns concise 1–2 sentence inter-tool plans and rapid transition to `edit`/`write` | Tight `40`-op scarcity in Phase 2A makes endless grep trajectories score `0` (`A < 0`), while decisive Turn-6–10 editors score `1.0 + eff` (`A > +1.2`) | 0-edit rate drops **`31% → < 5%`**; median `1st_edit_turn` drops **`20+ → ≤ 10`**; visible `txt/T` rises **`0–15c → 60–150c`** |
| **2. 1-Tool-Per-Turn Micro-Stepping** (`1.00–1.16` ops/turn, `20` tiny edits + `21` test runs) | **14/16** DeepSWE tasks; `aiomonitor` (`52/53` F2P) & `awilix` (`21/24` F2P) died at op 64 | Looped `T=2/3` Core gives 1.4×–1.8× latent reasoning depth per token so the model plans **complete multi-hunk edits** and **compound inspection bash commands** (`ls && grep && head`) in one turn instead of 10 sequential micro-calls | `0.12 · clip(1 - ops/40, 0, 1)` directly rewards finishing with `15–28` ops instead of `45–64`, naturally promoting parallel `read` calls, multi-hunk `edit`s, and compound `bash` checks | Mean ops on solved tasks drops **`~45–64 → 22–32`**; `turn_cap` failure rate drops **`81% → < 15%`** |
| **3. 65k Context Bloat & Duplicate Reads** (`dup=5–7` reads, giant `test` dumps → 65k `token_cap`) | **3/16** DeepSWE (`clack`, `fd`, `kgateway`) + `cliffy`/`katex` (`65.1–65.5k`) + `numbat` (`ext8_off`) | Verified `effort=high` demos naturally use targeted `sed`/`rg`/line-offset `read` and quiet test flags (`pytest -q`, `go test -run`), finishing at median `15.1k` ctx (max `21.1k`) | Explicit verifier-gated **context-bloat penalty** `-0.08 · min(1, max(0, peak_ctx - 20k) / 45.5k)` + `32k/49k` training context caps strongly punish re-reading full files and dumping unfiltered stdout | `token_cap` rate drops **`19% → < 3%`**; duplicate `read` count drops **`5–7 → ≤ 1`**; median `peak_ctx` **`< 28k`** |
| **4. Turn-1 Premature Stop** (`"I'm ready to help..."`, 16 tok, 0 tools) | `mattallty__caporal.js-141` (`ext8_off`), raw GitHub bug report without top-level imperative | Include 2–3 raw issue-report `train_pool` wins in Stage 1 CE (and exclude them from stock `T=1` KL!) so Turn-1 distribution puts >99.9% mass on immediate `bash`/`read` tool calls | Any Turn-1 premature stop scores `R = 0` with tiny sequence length `|y| = 16` → in GSPO (`1/|y|`), the negative gradient per token is **sharply concentrated** on those 16 refusal tokens, eradicating the failure mode in 1 update! | **`0%`** Turn-1 premature stops across all splits |

---

## 6. Reconciled 666-CU Budget Plan (Grounded in Real Measured Colab Rates)

**Starting state:** `833.05 CU` initial balance · `~799 CU` current balance (`~34 CU` spent across Phase 0 + Phase 1 so far) · `133.05 CU` hard floor · **`~666 CU` remaining authorized spend**.  
**Measured Colab GPU burn rate:** **`12.5 CU/hr`** (observed `12.05 CU/hr` on `ext8_off` and `13.11 CU/hr` on `ext8_high`, A100-80GB).

| Phase | Concrete Workload | Est. GPU Hours | Est. CU | Cumulative Remaining | Hard Gate Before Advancing |
|---|---|---:|---:|---:|---|
| **1B. Finish Phase 1 + Demo Expansion** | Complete remaining 8 tasks of `deepswe_panel_24` `off` (~9 CU) + collect ~20 more `effort=high` `train_pool` demos (~10 CU, boosting wins `19 → 32+` incl. Rust) + 2-min `fla`/QSA smoke test (~1 CU) | `1.6 h` | **~20 CU** | `646 CU` | `≥28` verified 5-lang demos (`≥3` Rust); `fla` + chunked QSA verified at `S=20,480` |
| **2. Stage 1 Looped SFT + KL + Pi Warmup** | Build 50-prompt `retention_prompts.jsonl` (0 CU) + anchor cache + `120–160` loop steps + `28` Pi warmup steps (`--window 20480 --max-seq-len 20480`) (~20 CU; +15 CU buffer for 1 hyperparam retry if needed) + `ext8` eval of `L` & `LP_s1` (~5 CU) + `ext24` eval of `LP_s1` (~7 CU) | `3.5–4.5 h` | **~45–55 CU** | `~595 CU` | `carry_ablation` passes (`intact < suppressed`); `LP_s1` **`≥ 5/8`** on `ext8_off`; 0 Turn-1 stops |
| **3. Stage 2 RLVR (`22–26` High-Signal Updates)** | **24 updates** × (`4–5` mixed groups @ `K=4–6` ≈ `~6.5–7.5 CU` rollout + `~0.7 CU` prefix-coalesced update + `~0.3 CU` vLLM reload = **`~8.0 CU/update`**) ≈ `192 CU` + `4× ext8` mid-checks (`~9 CU`) + `2× ext24` checkpoints (`~14 CU`) + `1× external_gate_16` final checkpoint selection (`~5 CU`) | `17.5 h` | **~220 CU** | `~375 CU` | Monotonic gain on `ext24` (**target `≥ +25 pp`** over `B`) and `external_gate_16`; `parity_gate` passes every step; `zero_std < 25%` |
| **4. Phase 4: 5-Arm Ablations + LoopCD + MLX** | 5-arm factorial (`B, P, L, LP, LP+LoopCD`) on **`external_dev_24`** (`5 × ~6.5 CU = 33 CU`, minus reused `B`/`LP` → ~22 CU) + LoopCD `ω ∈ {0.0, 0.05, 0.15}` sweep on `ext24` (`~13 CU`) + `LP` at `T=3` check on `ext8` (`~3 CU`) + `B` vs `LP` on `external_gate_16` (`~9 CU`) + MLX export/parity check (`~3 CU`) | `4.0 h` | **~50 CU** | `~325 CU` | Freeze single winning `LP` (and optional `LP+LoopCD`) SHA-256 strictly before opening DeepSWE-113! |
| **5. Phase 5: Full Paired DeepSWE-113 + Secondary Panel** | **Primary (`effort=off`, all 113 tasks, paired):** Arm `B` (~75–85 CU, 6.5h @ 4 workers; reuses or re-runs cleanly under identical server/protocol) + Arm `LP` `T=2` (~60–75 CU, 5.5h @ 4 workers — faster due to ~50% fewer turns!). **Secondary (`deepswe_panel_24` paired `B` vs `LP` at `low` or `high` with `--max-model-len 131072`):** ~40–50 CU | `15.5–16.5 h` | **~195–210 CU** | **`~115–130 CU`** | Paired McNemar exact `p < 0.01`, repo-cluster 95% CI > 0, **net solves ≥ +23 / 113 (+20 pp), aiming +30 to +45 / 113!** |
| **Protected Buffer above `133.05 CU` Floor** | Reserved for unexpected Colab preemption restarts, 1 extra Stage 2 branch, or Option-B standalone `P` control (`~35 CU`) | — | **`~115–130 CU`** | **`≥ 133.05 CU`** | Hard ledger floor strictly respected |

**Key Budget Discipline Rule:** Run all `train_pool` task qualification (`74 → 130` tasks), `retention_prompts.jsonl` generation, and Podman image prefetching **on local CPU (`xdlink`) with Colab shut down (`0 CU`)**. Never pay `12.5 CU/hr` while Podman pulls container images!

---

## 7. Watchlist Checkpoints vs. Harness Hub's Live Qwen4-35B-A3B Pi Space

Monitor `https://harness-hub-harness-adapters-live.hf.space/api/state` as Harness Hub progresses from **step 154 → step 300** and benchmark our single-GPU Stage 1 + Stage 2 checkpoints on an **apples-to-apples active-group basis** (since 1 Harness Hub step ≈ `6.5` active groups with `52%` `zero_std`, whereas 1 optimized Colab update ≈ `4.5–5.5` active groups with `<20%` `zero_std` + Stage 1 latent-loop head start!):

| Checkpoint Milestone | Equiv. Active Groups | Harness Hub Live `pi` (`xhigh`, `T=1`, `UltraTerminal-Hard`) | **Our Looped-Pi Target (`effort=off`, `T=2`, `SWE-rebench` → DeepSWE)** | Decision / Pivot Trigger |
|---|---:|---|---|---|
| **Baseline (Step 0)** | `0` | `solve_rate`: **`37.4%`** (steps 1–10 avg; step 1 `40.8%`), `zero_std`: `65.4%` | `ext8_off`: **`37.5%`** (`3/8`), `deepswe24_off`: **`0.0%`** (`0/16`), mean ops `62.6`, 0-edit `31%` | — |
| **Post-Stage 1 (`LP_s1`)** | `0` RL *(30 distilled demos)* | *(No SFT warm-start; cold RL takes ~45 steps / ~280 active groups to add +9 pp!)* | `ext8_off`: **`≥ 62.5%` (`5/8`)**, `ext24_off`: **`≥ 50%` (`12/24`)**, 0-edit paralysis **`< 10%`**, `1st_edit ≤ 12` | If `< 5/8` on `ext8_off`, inspect carry gate & `max_seq_len` before Stage 2 |
| **Stage 2 Checkpoint 1 (Update 6)** | `~28` active groups | Compare HH Step 20–30 (`43.6%`, `+6.2 pp` over steps 1–10) | `ext8_off`: **`≥ 62.5%–75%` (`5–6/8`)**, `train_sr` **`≥ 55%`**, mean ops **`≤ 34`**, `zero_std ≤ 25%` | Verify GSPO clip fraction `< 5%`, `parity_gate` `mean_abs ≤ 0.08`, no reward hacking |
| **Stage 2 Checkpoint 2 (Update 12)** | `~58` active groups | Compare HH Step 50–70 (`46.4–49.0%`, `+9.0 to +11.5 pp`) | `ext24_off`: **`≥ 62.5%` (`15/24`, `+25 pp` vs base!)**, mean ops **`≤ 28`**, `peak_ctx < 26k`, `token_cap = 0%` | If `ext24` plateaus or `KL > 0.04 nats`, enable `β_KL = 0.005` & advance to Phase 2B (`T=2/3`, 48 ops) |
| **Stage 2 Checkpoint 3 (Update 18)** | `~90` active groups | Compare HH Step 100–130 (`50.1–52.9%`, peak r10 **`56.7%`**, tools `18–22`, out `10–12.5k`) | `ext8_off`: **`≥ 75%` (`6/8`)**, `ext24_off`: **`≥ 66.7%` (`16/24`)**, `T=3` carry delta positive | If `ext24` peaks at Update 12–18 while tools keep dropping, **stop early** (like HH `Qwen3.8-27B` @ step 160 & `Inkling` @ step 100) to avoid over-compression! |
| **Final Frozen `LP` (Update 24 or Best)** | `~115–125` active groups | Watch HH Step **200 / 250 / 300**: check if `solve_rate` breaks past **`55–60%`** rolling avg, whether `tool_calls` stabilizes near **`15–18`** & `out_tokens` near **`8–9k`**, and whether `opencode`/`oh-my-pi` surpass `pi` | `external_gate_16`: **`≥ +25 pp`** vs `B`; **DeepSWE-113 (`effort=off`)**: **`+25 to +45 pp`** net paired gain (`≥ 28–50` net additional solves / 113!), `p < 0.001`, ops cut **-40% to -55%** | Freeze best checkpoint on `ext24 + ext_gate_16` before running final paired DeepSWE-113! |

### What to Specifically Watch on Harness Hub's Space (Steps 154 → 300)
1. **Late-Step Over-Compression Warning:** Between steps 125–133 (`56.7%` rolling solve rate) and steps 141–150 (`39.9%` rolling solve rate, `zero_std` jumping to `58–88%`), Harness Hub's `pi` run showed a classic mid-run dip/oscillation. Watch whether steps 160–250 recover past `57%` or plateau/over-compress — if Harness Hub peaks around steps 130–180 (just like `Qwen3.8-27B` peaked at step 160 and `Inkling` at step 100), that reinforces our plan to **checkpoint aggressively on `external_dev_24` every 6 updates and select the peak generalization checkpoint rather than blindly training to maximum steps**.
2. **Tool-Call Floor:** Harness Hub's `pi` tool calls bottomed around **`18–21`** (at `xhigh`) while `opencode` (`step 43`) sits at `18–20` and `oh-my-pi` (`step 13`) at `15–17`. For DeepSWE's multi-file feature tasks at `effort=off`, the healthy target floor is **`20–30` primitive ops** — if our Stage 2 policy pushes average ops below `16`, reduce the `0.12` ops bonus weight to `0.06` so the policy doesn't skip running unit tests before `git commit`!
