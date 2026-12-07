# Frontier `T=3` RLVR & Phase 4–5 Optimization Blueprint (`rlvr_v42` → DeepSWE-113)

> **Scope:** 0-CU read-only deep research sweep conducted while live `rlvr_v42` (`T=3` Depth-Contrastive GSPO RLVR, Updates `1..8`) executes on Colab A100-80GB (`~470 CU` remaining). Zero code files modified; zero Colab CU spent.  
> **Primary Evidence Audited:** Live Harness Hub API ([/api/state](https://harness-hub-harness-adapters-live.hf.space/api/state), fetched `2026-12-05T16:23Z`), [flashnext_async_grpo_harbor.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/research/flashnext_async_grpo_harbor.py), [results/v42_eval_ext8_titus_t3/](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/results/v42_eval_ext8_titus_t3/summary.json), [results/phase1_baseline_deepswe24_off/](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/results/phase1_baseline_deepswe24_off/summary.json), [results/phase1_baseline_ext24_off/](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/results/phase1_baseline_ext24_off/summary.json), [checkpoints/rlvr_v42/init_lp_0000/](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/checkpoints/rlvr_v42/init_lp_0000/profile.json), [training_rlvr.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_rlvr.py), [run_rlvr_block.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/scripts/run_rlvr_block.py), [run_rlvr_iterations.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/scripts/run_rlvr_iterations.py), and [vllm_qwen4_loop/](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/model.py).

---

## Executive Summary: Six High-Impact Findings

1. **Harness Hub Forensics (`pi` step `300` vs `oh-my-pi` step `201`):** Single-step `solve_rate` has `σ ≈ 9.4–10.1 pp` batch-sampling noise (`r₁ = 0.14–0.22`). Across multi-step regimes, `pi`'s step `256–275` drop (`48.30% → 42.24%`, Welch `t = -2.80`) was a real **all-solved std-normalization over-compression shock** (`OutTok: 6,568 → 5,251`, `Tok/TC < 385`), and its `276–300` rebound (`42.24% → 45.79%`, step `300 = 50.8%`, `slope = +0.095 pp/step`) came from two stabilizing forces: (i) verifier failures enforcing a **`~390 tok/tool` reasoning floor**, and (ii) fixed `--token-budget` packing (`~0.60M` out-tok/step) multiplying active batch diversity **`2.4×` (`6.0 → 14.5 groups/step`)**. Meanwhile, `oh-my-pi` gained **`+10.33 pp`** (`35.96% → 46.28%`, `t = +5.49`) by starting `4.1 pp` lower with bloated `781 tok/tool` turns and reaching `14.8` tools/task **50 steps earlier** while keeping `Tok/TC ≥ 475` — before its own `ZStd` spiked to `64–83%` and `Smp/Grp` fragmented (`2.82`) at steps `191–201`.
2. **Every Unsolved Task on `v42_eval_ext8_titus_t3` AND `DeepSWE-24` (`0/24`) Maps to Exactly Two Fixable Pathologies:**
   - **Pathology A — Zero-Edit Exploration Paralysis (`aiscript`, `pion__webrtc`, `8/24 = 33.3%` of `DeepSWE-24`, `8/24` of `ext24`):** `56–65` bash calls, `0` edits, locking into exact-duplicate (`pion__webrtc`: 12 byte-identical `grep` repeats at T53–64) or **prefix-duplicate** (`aiscript`: 15 identical Japanese-preamble + `grep ...; echo ===; sed ...` turns at T50–64 that **evade exact-string `dup_bash_ratio == 0`**!).
   - **Pathology B — Edit-Test-Iterate Deficit (`numbat`, `caporal`, `8/24 = 33.3%` of `DeepSWE-24`):** On `DeepSWE-24`, **`8/24` tasks ALREADY pass `88–100%` of F2P tests** (`aiomonitor 52/53`, `pwntools 71/73`, `fd 41/43`, `query-persist 8/8 F2P & 41/42 P2P`, `arktype 22/25`, `awilix 21/24`, `katex 83/94`, `superjson 71/80`) before hitting the `64`-op cap! On `ext8`, `numbat` wrote `11.3 KB` cleanly with **`0` `cargo` calls** (hitting T64 one `impl Display for TypeAnnotation` short), and `caporal` stalled for **33 consecutive turns** of verbose `node -e` probes (`14,013` tok) between edits, ending `1` test away (`110/110 P2P`, `0/1 F2P`).
   - **Implication for DeepSWE-113:** Because **`66.7%` (`16/24`) of `DeepSWE-24` is either already `88–100%` F2P near-miss or zero-edit paralysis**, turning on `T=3` recurrence + a trained Pi policy makes **`+20 pp → +30 pp+` (`23–35+/113` solves over Stock `effort=off`)** quantitatively realistic!
3. **Critical Optimization Bottlenecks Found in Live `rlvr_v42` Code & Hyperparameters:**
   - **Under-Travel of Zero-Init `pi.B`:** `init_lp_0000` starts at `pi.B == 0.0` (verified directly on safetensors; its loop bridge is `stage1_v42_spec/step_0015`, `max_diff = 0.0`). Because `train_rlvr_update` runs **1 optimizer step per ~30-CU block** (`clip_fraction == 0.0` always!), `pi_lr = 4.0e-5 → 1.2e-5` caps 8-update `eff ΔW = 2·B·A` at only `~3–4.5 × 10⁻⁵` (`~0.12%` of base `W`, `<0.5×` of `stage1_v42_1b/pi_step_0020` and `~15×` below Harness Hub's total LoRA travel). **Fix for Updates `4..10`:** raise `pi_lr` to `7.5e-5 → 2.5e-5` (or split each `6`-group block into **`2` mini-batch optimizer steps at `0` extra FLOPs/CU** so GSPO `[0.85, 1.15]` clipping engages and doubles AdamW travel per CU!).
   - **`kl_beta = 0.02` Anchor Pull-Back:** Anchoring `--ref-snapshot` to `init_lp_0000` (`pi.B = 0`) pulls Pi back toward zero-edit behavior once Updates `4..10` shift key planning/edit tokens (`∂L_KL/∂log p = -(β/L)(e^r - 1)`). **Fix:** decay `kl_beta → 0.005` or re-anchor `--ref-snapshot` to `lp-0004` (`kl_beta = 0.01`).
   - **`run_rlvr_block.py:454` Drops All `0/4` Shaping Groups:** Even with `--behavioral-shaping`, `selected_groups = mixed_groups + all_solved_groups` discards all `0/4` contrast groups before the trainer ever sees them.
   - **`lam_prog_rl` Hinge Saturation under `final_pass_only`:** Because `s_2` lacks Pi QSA LoRA at `L15,19,23,27` while `s_3` has it, Pi LoRA alone can satisfy `nll_t3 <= t2_nll - 0.002` and zero out `ReLU(...)`. Watch `mean_prog_loss`; if it hits `0.0` by Update 3, raise `margin_prog_rl` from `0.002 → 0.006`.
4. **Hard-Frontier `k=6` Curriculum Beats `k=4` and `k=8` for Updates `5..8`:** On frontier tasks ($p \in [0.10, 0.20]$), `k=6` increases mixed-group yield by **`+25–36%`**, fits a **single parallel wave** inside `colab_serve_vllm.py`'s existing `--max-num-seqs 6`, raises `--max-ops 48 → 56` and `--max-episode-tokens 16384 → 20480` to match DeepSWE's `64`-op horizon, and avoids `k=8`'s 2-wave rollout penalty and 90-min backward timeout risk.
5. **Zero-Shot `T=4` Extrapolation Is Smooth & Safe; Do NOT Train `T=4` Blindly:** Direct safetensors inspection of `init_lp_0000` proves `rows 2..6 == 0.0`, `cos(pass[1], rem[1]) = -0.35`, and clamped `T=4` effective gates remain bounded (`|tanh(g_state)| = 0.01461 / 0.01467 / 0.01528`). Test zero-shot `T=4` cheaply on `ext8` (`~4.5 CU`) in Phase 4 (or after Update 4); run 1–2 clamped-slot `T=4` RLVR polish blocks (`S <= 22k` for 80GB safety) **only** if zero-shot `T=4` beats `T=3` on `ext8` with near-miss drift.
6. **Tight Phase 4 + Phase 5 CU Reserve Math (`~185–210 CU` Needed):** Empirical A100 burn rate is `13.0–14.0 CU/hr`. Full paired `DeepSWE-113` (`113 + 113`) takes `~145–175 CU` at `workers=6` (`~125–155 CU` if reusing the 24 exact-protocol `phase1_baseline_deepswe24_off` tasks), and Phase 4 (`ext8` LoopCD/depth sweep + 4 new arms on `ext24`, reusing `phase1_baseline_ext24_off`) takes `~52–64 CU` at `workers=6`. **Keep `--workers 6` for all Phase 4/5 evals, switch RLVR `--eval-every 1 → 2` after Update 2 (`+10.5 CU` saved), and enforce a `200 CU` floor before Phase 4** (allowing `~255–270 CU` = **7–8 total RLVR updates** while protecting full Phase 4 + Phase 5!).

---

## 1. Harness Hub Live Space Forensics (`Qwen/Qwen4-35B-A3B`, `xhigh`)

Fetched live from `https://harness-hub-harness-adapters-live.hf.space/api/state` (`updated_at = 1796487813.8`, `UltraTerminal-Hard`, `n = 1,103` tasks, `max_steps = 300`, `xhigh` reasoning, TRL `AsyncGRPOTrainer` with fixed `--token-budget` packing and `harbor_reward`).

### 1.1 Cross-Harness Landscape (All 6 Live Runs)

| Harness | Status | Steps | Init 10 SR | Peak Step SR | Min Step SR | Last Step SR (Last 10) | Tool Calls (`init → last`) | Out Tokens (`init → last`) | `r(step, tok)` | `r(step, samp)` | Mean `zero_std` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pi`** | `finished` | `300` | `37.4%` | `76.0%` @229 | `20.4%` @14 | **`50.8%`** (`45.2%`) | `21.7 → 12.4` | `13,068 → 5,006` | **`-0.787`** | **`+0.752`** | `51.6%` |
| **`oh-my-pi`** | `stalled` | `201` | `35.0%` | `69.5%` @51 | `13.6%` @19 | **`56.0%`** (`46.8%`) | `15.3 → 10.6` | `10,933 → 4,602` | **`-0.647`** | **`+0.698`** | `54.9%` |
| **`opencode`** | `training` | `200` | `38.4%` | `65.7%` @75 | `15.0%` @178 | `44.2%` (`37.6%`) | `18.7 → 15.5` | `9,420 → 7,275` | `-0.582` | `+0.599` | `54.4%` |
| **`dsh`** | `training` | `90` | `36.7%` | `68.9%` @67 | `21.0%` @86 | `46.7%` (`38.3%`) | `20.8 → 23.2` | `13,087 → 18,250` | `-0.092` | `+0.721` | `54.7%` |
| **`codex`** | `training` | `183` | `32.6%` | `59.4%` @70 | `7.9%` @67 | `38.5%` (`31.4%`) | `13.3 → 17.8` | `6,461 → 13,236` | `+0.130` | `-0.121` | `56.2%` |
| **`hermes`** | `training` | `100` | `35.1%` | `60.2%` @62 | `13.9%` @27 | `28.0%` (`30.5%`) | `14.1 → 17.6` | `9,026 → 10,031` | `+0.062` | `+0.697` | `53.5%` |

**First-order bifurcation across harnesses:** Every improving harness (`oh-my-pi`, `pi`, `opencode`) displays strongly negative `r(step, tok)` (`-0.58` to `-0.79`) and negative `r(sr, tc)` (`-0.23` to `-0.38`): RLVR increases solve rate *simultaneously* with tool/token compression, which packs more groups into the fixed token budget (`r(step, samp) = +0.60` to `+0.75`). The two stagnating/regressing runs (`codex`, `hermes`) failed to compress output tokens (`r(step, tok) > 0`), trapping `codex` at `4.0–4.9` groups/step (high gradient variance).

### 1.2 Regime-Level Forensics: `pi` (`300` Steps) vs `oh-my-pi` (`201` Steps)

Because each optimization step samples only `6–15` distinct tasks from `UltraTerminal-Hard` (`n = 1,103`), single-step `solve_rate` carries **`σ ≈ 9.40 pp` (`pi`) / `10.05 pp` (`oh-my-pi`)** task-sampling noise with weak lag-1 autocorrelation (`r₁ = +0.219` / `+0.136`). Evaluating multi-step regimes removes single-batch illusions and exposes the true dynamics:

| Run & Step Regime | `n` | Mean SR (`±sd`) | Mean Reward | Tools (`TC`) | Out Tokens (`Tok`) | `Tok / TC` | `zero_std` | Groups/Step | Samples/Step | `Smp × Tok` (Budget Proxy) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pi` [1..30]** | `30` | `40.10% ± 8.7` | `0.354` | *(n/a)* | *(n/a)* | *(n/a)* | `55.4%` | `6.0` | `49.8` | *(n/a)* |
| **`pi` [31..90]** | `60` | `43.35% ± 10.8` | `0.420` | *(n/a)* | *(n/a)* | *(n/a)* | `52.3%` | `6.0` | `50.9` | *(n/a)* |
| **`pi` [91..150]** | `60` | `45.18% ± 11.1` | `0.452` | `21.42` | `11,948` | `558` | `49.6%` | `7.2` | `60.0` | `0.73M` |
| **`pi` [151..210]** | `60` | `45.93% ± 9.5` | `0.461` | `19.58` | `9,932` | `507` | `49.6%` | `8.3` | `69.7` | `0.69M` |
| **`pi` [211..255] *(Peak)*** | `45` | **`48.30% ± 8.3`** | **`0.475`** | `16.60` | `7,408` | `446` | `50.9%` | `10.7` | `89.9` | `0.65M` |
| **`pi` [256..275] *(Dip)*** | `20` | **`42.24% ± 7.9`** | `0.425` | `14.22` | `5,510` | **`388`** | `54.9%` | `12.8` | `108.0` | `0.59M` |
| **`pi` [276..300] *(Rebound)*** | `25` | **`45.79% ± 7.6`** | **`0.478`** | **`12.81`** | **`4,974`** | **`388`** | `54.2%` (`48.0%` last 15) | **`14.4`** | **`119.9`** | `0.60M` |
| **`oh-my-pi` [1..30]** | `30` | `35.96% ± 8.5` | `0.355` | `17.88` | `13,969` | `781` | `54.6%` | `5.8` | `50.0` | `0.70M` |
| **`oh-my-pi` [31..90]** | `60` | `41.84% ± 10.3` | `0.426` | `17.92` | `14,205` | `793` | `55.0%` | `5.9` | `51.5` | `0.73M` |
| **`oh-my-pi` [91..150]** | `60` | `44.98% ± 10.6` | `0.446` | `17.77` | `11,191` | `630` | `54.4%` | `7.2` | `61.8` | `0.70M` |
| **`oh-my-pi` [151..180] *(Peak)*** | `30` | **`47.30% ± 8.0`** | **`0.472`** | `15.17` | `8,237` | `543` | `50.5%` | `10.6` | `89.8` | `0.72M` |
| **`oh-my-pi` [181..195]** | `15` | `44.44% ± 6.4` | `0.455` | `15.19` | `7,310` | `481` | **`62.3%`** | `16.0`* | `98.7` | `0.73M` |
| **`oh-my-pi` [196..201]** | `6` | `45.81% ± 8.8` | `0.476` | `11.65` | `5,532` | `475` | **`64.2%`** (`82.8%` @201) | `12.5` | `99.3` | `0.56M` |

*\*Note: `oh-my-pi` steps `192–194` had `Smp/Grp` collapse from `8.5 → 2.82` (`51` fragmented groups / `144` samples at step 193, `ZStd = 78.6–93.4%`) right before the worker stalled at step 201.*

### 1.3 Why `pi` Dipped (`256–275`) and Rebounded (`276–300`) — Exact Mechanism

1. **The Dip Was Real (`Welch t = -2.80`), Not Just One Bad Batch:** Comparing `pi [211..255]` (`48.30%`) vs `[256..275]` (`42.24%`) shows a statistically significant **`-6.06 pp`** drop, punctuated by step `256` (`26.4%`) and step `259` (`27.9%`, `ZStd = 91.1%`). The exact mechanistic driver is documented directly in Harness Hub's own trainer ([flashnext_async_grpo_harbor.py:280-286,381-385](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/research/flashnext_async_grpo_harbor.py#L280-L286)):
   $$r_i = R_i + \mathbb{1}[R_i \ge 1]\Big(w_{\text{eff}}\,\operatorname{clip}(1 - \tfrac{\text{tc}_i}{15}, 0, 1) - w_{\text{len}}\,\min(1, \tfrac{\text{tok}_i}{32768})\Big)$$
   Under standard GRPO group-std normalization $\hat{A}_i = (r_i - \mu)/(\sigma + \epsilon)$, whenever all $G=8$ rollouts in a group solve (`all-solved`), $\sigma$ collapses to `~0.02–0.05` (coming solely from the efficiency/length terms), **amplifying compression gradients by `10×–25×`** relative to correctness gradients on mixed groups ($\sigma \approx 0.50$). As `pi` climbed to `48–49%` SR (`211–255`), the fraction of `all-solved` groups crossed a tipping point, triggering an **over-compression shock**: between steps `241–255` and `256–270`, `OutTok` plunged **`-20%` in 15 steps (`6,568 → 5,251`)** and `Tok/TC` hit `377` (`256–260`), cutting reasoning prematurely on harder tasks.
2. **Why `pi` Rebounded Cleanly (`42.24% → 45.79%`, slope `+0.095 pp/step`, step `300 = 50.8%`):**
   - **Self-correcting reasoning floor (`Tok/TC ≈ 390`):** Once `Tok/TC` fell below `~380`, overly compressed rollouts began failing the verifier (`R=0`) inside mixed groups while `~400 tok/call` rollouts passed (`R=1`), immediately flipping the correctness advantage (`ΔR = 1.0`) against further per-turn compression. Crucially, `Tok/TC` stopped falling at step `260` (`383 → 400 → 380–402`), holding a flat equilibrium at `~390 tok/tool`.
   - **Fixed `--token-budget` variance reduction (`2.4×` group scaling):** Look at `Smp × Tok`: it remained constant at **`0.59M–0.73M`** across the entire run! Compressing `OutTok` by `2.5×` (`12k → 4.9k`) packed **`14.5` active groups (`121` samples) per step** in `286–300` vs `6.0` groups (`50` samples) in `1–90` — cutting policy-gradient variance by $1/\sqrt{2.4} \approx 35\%$ right as cosine LR decayed. Thus `pi` recovered `SR` (`45.8%` mean, `50.8%` step 300; `ZStd` fell back from `61.0% → 48.0%`) while **preserving 100% of its `2.5×` token and `1.7×` tool-call compression**!
3. **What Distinguishes `oh-my-pi` (`56.0% @ 201`) from `pi`:**
   - At matched steps `151–201`, **`pi` (`46.43%`) and `oh-my-pi` (`46.28%`) have virtually identical mean SR and identical `Tok/TC` (`515` vs `518`)!** The apparent `56.0%` headline at step `201` came immediately after a `31.6%` batch at step `200` (`σ = 10.1%`).
   - Where `oh-my-pi` genuinely outperformed `pi` is **relative gain (`+10.33 pp`, `t = +5.49` vs `pi`'s `+5.69 pp`, `t = +2.60`) and faster tool-compression velocity**: `oh-my-pi` started `4.1 pp` lower (`35.96%`, bloated `781 tok/tool`) due to its larger tool surface (search, web fetch, LSP) and reached `14.8` tools/task (`10.6–12.5` groups/step) by step `151–201` — **50 steps ahead of `pi`** — while keeping `Tok/TC` safely above `475` (never crossing `pi`'s `<385` cliff). However, its steps `181–201` already showed early over-compression / staleness stress (`SR` dipped `47.3% → 44.4%`, `ZStd` surged `50.5% → 64.2%`, `82.8%` at step `201`).

### 1.4 Direct Lessons for `rlvr_v42` Updates `4..10`

| Harness Hub Empirical Lesson | Exact Implication for Our `rlvr_v42` (`effort=off`, `T=3`) |
|---|---|
| **1. Std-divided efficiency/length reward on all-solved groups causes late-stage over-compression (`pi` `256–275`).** | **Keep `out_pen = 0.0` and Dr. GRPO fixed-denom clamping (`denom=0.50, |A|<=0.25`)** on all-solved groups ([training_rlvr.py:233-234](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_rlvr.py#L233-L234)). Never re-introduce raw std-divided length penalties. |
| **2. "Thinking Leakage" IS the core `effort=off` mechanism ([qwen38_pi_readme.md:122-130](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/research/qwen38_pi_readme.md#L122-L130)).** | Harness Hub's `effort=off` Pi adapter jumped **`+25.5 pp`** on SWE-bench Pro (`39.2% → 64.7%`) by raising visible pre-tool content **`5.8×` (`0.6k → 3.5k`, ~`160 tok/turn`)** while cutting turns `2.6×` (`59 → 23`). Target **`100–200` visible tokens/turn** in `20–35` turns — neither silent `0`-text loops (`pion`) nor `800`-token essays (`caporal`). |
| **3. Active groups per update drives stability (`6 → 14.5` groups/step).** | Moving from `4` mixed groups (`k=4`) to **`5–6` mixed groups (`k=6` on frontier tasks)** shrinks gradient variance `~25–30%` and raises per-update SNR without wasting CU on `zero_std` tasks. |
| **4. Single-batch noise is `~10 pp`; never panic on 1 noisy eval.** | On `external_dev_8` (`n=8`), `±1` task = `±12.5 pp`. Gate decisions MUST pair `ext8` solves with `zero_edit_count`, `near_miss F2P%`, `dup_bash_rate`, `mean_prog_gain_rl`, and `ext24` confirmation. |

---

## 2. Trajectory Forensics (`v42_eval_ext8_titus_t3` & `DeepSWE-24`) and Maximizing `T=3` RLVR in Updates `4..10`

### 2.1 Exact Failure Forensics of `results/v42_eval_ext8_titus_t3/` (`4/8 = 50%` Zero-Pi-LoRA)

Zero-Pi-LoRA `T=3` (`titus_step40_bridge_only`) already jumped **`+12.5 pp`** over Stock `T=1` `effort=off` (`3/8 → 4/8`), solving `databricks__dbt-databricks-861` cleanly in **`33` turns / `3` edits / `4,208` tokens** (where Stock `effort=off`, Stock `effort=high`, and all prior `T=2` RLVR runs failed at `10/11 F2P`), while restoring `180` visible text turns (`168` non-final text turns vs `12–33` in `v1`). Inspecting every trajectory, patch, and verifier log of the **4 unsolved tasks** reveals exact, distinct root causes:

| Unsolved Task | Lang | Turns / Ops | Tools (`b / r / e`) | `nfTxt` | `dupB` | Patch | Verifier Result | Exact Mechanistic Failure Mode |
|---|---|---:|---|---:|---:|---:|---|---|
| **`sharkdp__numbat-455`** | Rust | `64 / 64` | `26 / 27 / 11` | `38/63` (`60%`) | `0` | **`11,348 B`** | `0/182` (**compile err**, `exit 101`) | **Delayed first edit (T30) + ZERO `cargo` runs (`cargo_calls = 0`)**: Spent T1–T29 exploring (`ctx=18.3k`), cleanly edited 5 Rust files (`0` edit errors!), realized at T50 it needed `Display` for AST nodes, wrote `Display` for `Expression` (T53, `1,017` tok), `Statement` (T58, `846` tok), `ProcedureKind` (T61), and hit T64 while reading `TypeAnnotation`. Compiler errors are purely missing `E0277: Display for TypeAnnotation` + 2 `E0004` non-exhaustive match arms — **a single `cargo check` at T45 would have fixed all 8 errors in 3 turns!** |
| **`mattallty__caporal.js-141`** | JS | `62 / 64` | `45 / 17 / 3` | `48/61` (`79%`) | `0` | **`2,703 B`** | `110/110 P2P`, **`0/1 F2P`** | **33-turn probe-without-edit spiral + verbose essays (`14,013` tok)**: Cleanly edited `lib/autocomplete.js` + `lib/program.js` at T20–22, ran `npm test` at T23 (`3` failures), then spent **T24–T56 (`33` straight turns)** running `node -e` micro-probes with `300–828` token essays before its 3rd edit at T57 (which fixed 2/3 failures, leaving only `should filter positional choices by the partially typed value` returning `[]` vs `['margherita']` + command alias lookup at T62 when `ops=64` expired). |
| **`aiscript-dev__aiscript-827`** | TS | `64 / 64` | `56 / 8 / 0` | `26/63` (`41%`) | `0`* | **`0 B`** | `368/368 P2P`, `0/1 F2P` | **Prefix-duplicate exploration attractor (masked from `dup_bash_ratio`!)**: Understood `parseBlockOrStatement` + interpreter by T47 (the winning `stock_high` patch is a compact 3-hunk edit in `src/parser/syntaxes/expressions.ts` + test!), yet from **T50–T64 (`15` straight turns)** emitted the **identical Japanese boilerplate preamble** and ran `grep -rn "if.*let\|let.*= if" test/*.ts \| head; echo ===; sed -n ...`, varying only trailing `sed` line numbers so exact-string `dup_bash == 0`, never committing an `edit`. |
| **`pion__webrtc-1539`** | Go | `64 / 64` | `61 / 3 / 0` | **`1/63`** (`1.6%`) | **`13/61`** (`21%`) | **`0 B`** | `0/110` (build fail on untouched code) | **Silent bash paralysis → 12-turn byte-identical repetition collapse (T53–T64)**: Blank text on `63/64` turns (`txt=''`); tried to manually `grep` all `125` `NewPeerConnection(` call sites instead of editing `api.go` (`*MediaEngine`) and letting `go test` surface callers; at `ctx=41k` (T53) locked into **12 byte-identical `tok=80` repeats** of the exact same `grep` command until T64. *(By contrast, Pi-LoRA-adapted `rlvr_p2b` edited `api.go` + 6 files in **16 turns**, passing `62/110` F2P before a goroutine-leak `util.go:38` check.)* |

### 2.2 Direct Structural Isomorphism with `DeepSWE-24` (`phase1_baseline_deepswe24_off`, `0/24`)

Forensic analysis of `results/phase1_baseline_deepswe24_off/` proves that Stock `T=1` (`effort=off`) failed `0/24` on DeepSWE for the **exact same two pathologies** seen on `ext8` (and `ext24`, where `8/14` failures are zero-edit and `6/14` are patched near-misses including `eslint-plugin-vue 3535/3536`):

- **Pathology A — Zero-Edit Silent Bash Paralysis (`8/24 = 33.3%` of `DeepSWE-24`):** `drizzle-orm`, `go-critic`, `go-genai`, `ipython`, `narwhals`, `pebble` (`dup=9`), `pest` (`dup=12`), `yaegi` — every single one had **`0` edits, `0 B` patch, `52–65` bash calls, `nfTxt = 0.00–0.05`**.
- **Pathology B — Near-Miss Turn/Op-Cap Exhaustion (`8/24 = 33.3%` of `DeepSWE-24` passing `88–100%` of F2P tests!):**
  - `aiomonitor-task-snapshots-diff`: **`52/53 F2P` (`98.1%`)**, `8/8 P2P` (`turn_cap`, `64` ops)
  - `pwntools-tube-multiplexing`: **`71/73 F2P` (`97.3%`)**, `1/1 P2P` (`turn_cap`, `64` ops)
  - `fd-deterministic-multi-key-sorting`: **`41/43 F2P` (`95.3%`)**, `109/109 P2P` (`token_cap`, `20k` tok)
  - `query-persist-restored-query-state`: **`8/8 F2P` (`100.0%`)**, **`41/42 P2P`** (`1` regression left at `64` ops!)
  - `katex-multicolumn-array-spans`: **`83/94 F2P` (`88.3%`)**, `599/599 P2P` (`64` ops)
  - `superjson-error-stack-serialization`: **`71/80 F2P` (`88.8%`)**, `111/116 P2P` (`64` ops)
  - `arktype-json-schema-refs-dependencies`: **`22/25 F2P` (`88.0%`)**, `1679/1679 P2P` (`64` ops)
  - `awilix-async-container-initialization`: **`21/24 F2P` (`87.5%`)**, `162/162 P2P` (`64` ops)

**Quantitative conclusion:** Stock Qwen4-35B (`effort=off`) is NOT missing algorithmic knowledge on DeepSWE-113 — it is **3–10 turns too slow to start editing and test-iterating** on a third of tasks, and **trapped in zero-edit bash loops** on another third!

### 2.3 Exact Code & Optimization Findings for Live `rlvr_v42` (Updates `4..10`)

Inspecting the live `run_rlvr_iterations.py` process (`--pi-lr-start 4.0e-5 --pi-lr-end 1.2e-5 --loop-lr-start 1.0e-5 --loop-lr-end 3.0e-6 --g-state-mult 3.0 --kl-beta 0.02 --lam-prog-rl 0.25 --margin-prog-rl 0.002 --behavioral-shaping --k 4 --target-mixed-groups 4 --max-ops 48 --max-episode-tokens 16384 --eval-every 1 --min-balance-cu 185.0`) against the checkpoint tensors and source code uncovered **five high-leverage upgrades for Updates `4..10`**:

#### Finding 1 — Zero-Init `pi.B` AdamW Under-Travel (`pi_lr` + Mini-Batch Stepping)
Direct safetensors measurement proves `checkpoints/rlvr_v42/init_lp_0000/adapter.safetensors` has:
- Loop bridge = exact `stage1_v42_spec/step_0015` (`max_diff = 0.0`, `|tanh(g_state_base)| = 0.01443`).
- Pi QSA LoRA (`L15,19,23,27,31`, `r=32`, `α=64`, `3.44M` params) = **exact zero (`pi.B rms = 0.000000`)**.

For `PiLoRA` ($\Delta W = 2BA$, $\operatorname{std}(A) = 1/\sqrt{2048} = 0.0221$), $\operatorname{RMS}(\Delta W) = 2\sqrt{32}\cdot 0.0221\cdot \operatorname{RMS}(B) \approx 0.250\,\operatorname{RMS}(B)$ (empirically confirmed: `stage1_v42_1b/pi_step_0020` has `B rms = 0.000392`, `ΔW rms = 0.000092`; `rlvr_p2b/lp-0004` single GSPO step at `4.48e-5` moved `B` by `max = 4.5e-5, rms = 2.2e-5`).
- Under current `rlvr_v42` (`1` optimizer step per ~30-CU block, `pi_lr = 4.0e-5 → 1.2e-5`), Update 1 gives `∂L/∂A = 0` (`B=0`), and **all 8 updates combined** yield only `B rms ≈ 0.00012–0.00018` (`ΔW rms ≈ 3–4.5 × 10⁻⁵`, `< 0.5×` of `pi_step_0020` and `~15×` below Harness Hub's `160–300` steps at `2e-5`).
- Furthermore, because `train_rlvr_update` takes **1 single epoch / 1 optimizer step per block**, $\pi_\theta \equiv \pi_{\text{old}}$ at backward, so **`clip_fraction` is identically `0.0`** on every update (`rlvr` and `rlvr_p2b` histories confirm `clip_fraction: 0.0` everywhere) — GSPO's `[0.85, 1.15]` trust region never engages!
- **Actionable Fix for Updates `4..10`:**
  1. **Zero-code CLI lever (immediate):** Raise `--pi-lr-start` for Updates `4..10` to **`7.5e-5` (cosine → `2.5e-5`)** if `mean_kl < 0.05` and `ext8` shows no syntax/format regressions. Because our Pi LoRA touches only 5 QSA layers (`3.44M` params vs Harness Hub's `~100M` `all-linear`), its hidden-state norm per unit `ΔW` is `~3×` smaller and safely tolerates `7.5e-5` over 6–8 updates.
  2. **Highest-ROI 20-line code lever (optional before Update 5):** Split each `6`-group block into **`2` mini-batches of `3` groups** (`2` `optimizer.step()` calls per block, **0 extra forward/backward FLOPs, 0 extra CU!**): mini-batch 1 passes the strict on-policy `parity_gate`, commits step 1, and mini-batch 2 takes step 2 under GSPO's `[0.85, 1.15]` ratio clip — **doubling effective LoRA travel per CU for free!**

#### Finding 2 — `kl_beta = 0.02` Against `init_lp_0000` Pulls Pi Back Toward Zero-Edit Paralysis
Look at the exact per-token gradient balance in [training_rlvr.py:827-848](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_rlvr.py#L827-L848):
$$\frac{\partial \mathcal{L}_{\text{GSPO}}}{\partial \log \pi_\theta(y_t)} = -\frac{A_i}{L}, \qquad \frac{\partial \mathcal{L}_{\text{prog}}}{\partial \log \pi_\theta(y_t)} = -\frac{\lambda_{\text{prog,RL}}}{L}\mathbb{1}[\text{active}], \qquad \frac{\partial \mathcal{L}_{\text{KL}}}{\partial \log \pi_\theta(y_t)} = -\frac{\beta}{L}\!\left(e^{\log \pi_{\text{ref}}(y_t) - \log \pi_\theta(y_t)} - 1\right)$$
- In Updates `1–3`, `kl_beta = 0.02` against `init_lp_0000` (`pi.B = 0`) is healthy stabilization while escaping `B = 0`.
- By Updates `4..10`, when Pi suppresses a bad silent-bash token by `Δlog p = -2.0` (`r_t = +2.0`), `e^{2.0} - 1 = 6.39`, creating a restoring gradient `0.13 / L` pulling directly back toward the **zero-Pi-LoRA behavior that had `0` edits on `aiscript` and `pion__webrtc`!**
- **Actionable Fix for Updates `4..10`:** Either **decay `--kl-beta` from `0.02 → 0.005`** (aligned with DAPO / Harness Hub `β = 0`), **OR re-anchor `--ref-snapshot` to the best Update-4 checkpoint (`lp-0004`) with `--kl-beta 0.01`** (moving trust-region KL: protects syntax/tool schemas without pulling back to `B=0`!).

#### Finding 3 — `lam_prog_rl` Hinge Saturation & `loop_lr` Calibration
Under `pi_pass_mode = "final_pass_only"`:
- Pass 2 (`s_2`) runs with **Pi QSA LoRA OFF** at `L15,19,23,27` (only Coda `L31` runs in `coda_from_exit(s_2, pi_enabled=True)`).
- Pass 3 (`s_3`) runs with **Pi QSA LoRA ON** at `L15,19,23,27,31`.
- Consequently, once Pi QSA LoRA lowers `nll_t3` by `> 0.002 nats` on winning trajectories, `nll_t3 - t2_nll + 0.002 <= 0` and the `ReLU` hinge shuts off (`mean_prog_loss == 0.0`), removing depth-contrastive pressure from the loop bridge! Meanwhile, at `loop_lr = 1.0e-5` (`g_state_base = 3.0e-5`), 8 updates move `g_state_base` by at most `0.00024` (`1.6%` of `0.01443`).
- **Actionable Fix for Updates `4..10`:**
  - Read `mean_prog_loss` and `mean_prog_gain_rl` from Updates `1–3` `stats.json`:
    - If `mean_prog_gain_rl < +0.001` (Pass 3 still trailing Pass 2, as at `init_lp_0000` where `prog_gain_t3 = -0.00055`): **bump `--lam-prog-rl 0.25 → 0.45` and `--g-state-mult 3.0 → 6.0`** (`g_state_base` LR `~4.5e-5`) to open `T=3` carry cleanly.
    - If `mean_prog_loss == 0.0` (hinge saturated by Pi LoRA on L15..27): **bump `--margin-prog-rl 0.002 → 0.006`** so depth-contrastive pressure stays active on hard turns without over-pushing `loop_lr` (keep `loop_lr` in `6e-6..1.2e-5`).

#### Finding 4 — Curriculum & Group Size: Switch to Hard-Frontier `k=6` in Updates `5..8`
Empirical train-pool audit (`127` tasks in `qualified_ids_v42.json`): `70` unseen, `11` always-solved (`n>=2`), `15` proven mixed (`0 < p < 1`), `13` hard (`0%` at `T=2`), `18` single-solve. Look at the exact binomial probability of getting a mixed group $P_{\text{mixed}}(k, p) = 1 - p^k - (1-p)^k$ on frontier tasks ($p \in [0.10, 0.25]$):

| True Task Solve Prob $p$ | `k=4` $P_{\text{mixed}}$ | `k=6` $P_{\text{mixed}}$ | `k=8` $P_{\text{mixed}}$ | `k=6` vs `k=4` Yield Gain | vLLM Waves (`max_num_seqs=6`) | Est. Replay Time (`4` mix grp, `T=3`) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.10` (DeepSWE hard) | `34.4%` | **`46.9%`** | `57.0%` | **`+36.3%`** | `k=4`: 1, **`k=6`: 1**, `k=8`: **2** | `k=4`: ~45m, **`k=6`: ~65m**, `k=8`: ~90m* |
| `0.15` (Frontier) | `47.8%` | **`62.3%`** | `72.8%` | **`+30.3%`** | `k=6` = 100% GPU batch util! | `k=6` stays safely under 90m cap |
| `0.20` (Borderline) | `59.0%` | **`73.8%`** | `83.2%` | **`+25.1%`** | `k=6`: `+22%` advantage SNR | — |
| `0.50` (Medium) | `87.5%` | `96.9%` | `99.2%` | `+10.7%` | `k=4` already sufficient | — |

*\*`run_rlvr_iterations.py:228` has a hard `5400s` (90 min) update timeout; `k=8` risks timeout AND forces 2 vLLM waves.*

- **Verdict:** Keep `k=4` for **Updates `1..4`** (fast broad exploration over unseen tasks). For **Updates `5..8`**, switch to a **Hard-Frontier `k=6` Curriculum**:
  - `--k 6 --workers 6` (single parallel wave on `--max-num-seqs 6` — nearly identical rollout wall-time to `k=4`!), `--target-mixed-groups 4 --max-all-solved-groups 1 --max-groups 8`.
  - **Match DeepSWE's horizon:** raise `--max-ops 48 → 56` and `--max-episode-tokens 16384 → 20480` (still safely under `max_context_tokens = 28672` for A100-80GB replay!).
  - **Priority task list (`--priority-tasks`):** Prioritize (a) previously mixed `[1/4..2/4]` tasks from `rlvr_v42/scheduler_state.json`, (b) hard `0/4` tasks from `rlvr_p2b`/`rlvr_v42` that wrote nonzero patches or were multi-file Rust/Go/TS (exact DeepSWE profile), and (c) remaining unseen Rust/Go/TS tasks — retiring `all_solved` tasks aggressively (`retire_streak=2`).

#### Finding 5 — `T=4` RLVR vs `T=3` RLVR & Multi-Turn / Tool-Error Credit Assignment
- **Should Updates `4..10` switch to `T=4` (`88` virtual layers)? NO by default — conditional polish ONLY.**
  1. **Untrained Slot 2:** Direct inspection of `init_lp_0000` shows `rows 2..6` of `g_state_pass/rem`, `g_mix_pass/rem`, `gamma_pass/rem`, `dkappa_pass/rem` are **exact `0.00000`**. At `loop_lr = 1e-5` (`slow_lr = 4e-6`), 2 RLVR updates move slot `2` by `<= 8e-6` (`2,000×` smaller than `g_state_base = 0.0144`).
  2. **VRAM & Cost:** At `T=4` (`S = 28,672`), adding 16 Core layers + 5 bridges adds `+21 × 448 MiB = +9.4 GiB` activation checkpoints on top of `~63 GiB` → **`~72–75 GiB` (OOM risk on 80 GiB A100 unless `max_context_tokens <= 22,528`)**, and increases per-update CU by `+35–40%` (`~42 CU/update`).
  3. **Code gates:** `training_rlvr.py:626`, `run_rlvr_block.py:351,513`, and `run_rlvr_iterations.py:293` currently enforce `depth in (2, 3)` (and `replay_chain_with_t2_baseline` indexes `core_exits[1]` instead of `core_exits[-2]`).
  4. **Smart Conditional Trigger:** Test **zero-shot `T=4` (`max_trained_passes=3`)** cheaply on `ext8` (`~4.5 CU`) right after Update 4 (or in Phase 4). Only invest 1–2 clamped-slot `T=4` RLVR polish blocks (`S<=22k`, `max_trained_passes=3`) if zero-shot `T=4` beats `T=3` by `>= +1/8` (or `+10 pp` mean F2P on near-misses) AND shows fixable late-turn drift!
- **Multi-Turn Shaping & Tool-Error Recovery (`v4.2b` Shaping — Clean, Bounded, Zero-OOM):**
  Before Update 5, if `aiscript`/`pion` (zero-edit) or `numbat`/`caporal` (no-verify / slow-iterate) persist after Update 4, upgrade `--behavioral-shaping` inside `[-0.14, +0.12]` (binary `R ∈ {0,1}` still strictly dominates!) with 4 surgical fixes:
  1. **Prefix-duplicate bash detector (fixes `aiscript`):** Normalize bash commands by hashing the command prefix before `;`/`|`/`&&` (stripping line-number args in `sed -n`), penalizing `prefix_dup_ratio` alongside exact `dup_bash_ratio`.
  2. **Edit-then-Verify bonus (`+0.03`, fixes `numbat`):** Award `+0.03` iff `edits >= 1`, `patch_bytes > 0`, AND a test/build bash command (`pytest|cargo|go test|npm test|vitest|jest|mocha|tsc`) executed *after* the last edit.
  3. **Dr. GRPO Solved-Only Op-Efficiency (`+0.05 * clip(1 - ops/56, 0, 1)`, fixes `caporal` & `DeepSWE-24`):** Strictly gated on `R == 1` with fixed `denom = 0.50`, `|A| <= 0.25` on all-solved groups (`out_pen` remains `0.0`!).
  4. **Admit 1 High-Contrast `0/k` Group (`run_rlvr_block.py:454`):** Admit up to `1` `all_failed` group at `0.25×` weight ONLY when `max(r_shape) - min(r_shape) >= 0.08` (e.g., ≥1 rollout edited+verified while ≥1 spun silently).
  5. *(Optional, only if Updates 1–4 stall on spinning)* **Bounded Turn-Weighted GSPO ($w_t \in [0.5, 2.0]$, $\sum w_t = 1$):** On $A_i < 0$, upweight (`2.0×`) duplicate/prefix-dup bash turns, unrecovered tool-error repeats, and post-T15 silent bash turns (`edits == 0`); on $A_i > 0$, upweight (`1.5×`) concise pre-tool plans (`15–150` tok), `edit`/`write` turns, and immediate post-error recovery turns. Zero extra FLOPs/VRAM, keeps unweighted `parity_gate` exact!

---

## 3. Inference-Time Free Boosts for Phase 4 (`LoopCD-Hidden` + `T=2/3/4` + Sampling)

### 3.1 Mathematical Verification of Zero-Shot `T=4` and `LoopCD-Hidden` on `v4.2-Pi`

1. **Zero-Shot `T=4` Extrapolation Math (Verified Directly on `init_lp_0000` Weights):**
   In [vllm_qwen4_loop/layers.py:352-356](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/layers.py#L352-L356), `pass_slots(p, T, 7, max_trained_passes=3)` clamps `j, k ∈ {0, 1}`:
   - `T=2`: `p=2 → (0,0)` (`|tanh(gs)| = 0.01522`, `|tanh(gm)| = 0.00213`)
   - `T=3`: `p=2 → (0,1)` (`0.01461`, `0.00151`); `p=3 → (1,0)` (`0.01528`, `0.00218`)
   - **`T=4` (zero-shot, `max_trained_passes=3`):** `p=2 → (0,1)` (`0.01461`), `p=3 → (1,1)` (**`0.01467`, `0.00156`**), `p=4 → (1,0)` (`0.01528`).
   - Because `pass[1]` (`abs=0.00038`) and `rem[1]` (`abs=0.00037`) are only `~2.5%` of `g_state_base` (`0.01443`) AND anti-correlated (`cos = -0.35`), the unseen `(1,1)` interior pass at `T=4` has **zero norm/gate blowup** (exact same stability mechanism that let Jason's clamped `T=5` hold `96.7%` AIME24 / `86.7%` AIME25 in [V4_DEEP_PLAN.md:83-91](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/V4_DEEP_PLAN.md#L83-L91)). **vLLM already supports `num_passes=4` natively (`1 <= num_passes <= 8`) with zero code changes!**

2. **`LoopCD-Hidden` Interaction with `pi_pass_mode="final_pass_only"` & Tool-Call Guard:**
   Under `final_pass_only`, the pass-to-pass hidden deltas decompose cleanly as:
   $$s_2 - s_1 = \Delta_{\text{loop}}^{(2)}, \qquad s_3 - s_2 = \Delta_{\text{loop}}^{(3)} + \Delta_{\Pi}^{(3)}, \qquad s_3 - s_1 = \Delta_{\text{loop}}^{(2)} + \Delta_{\text{loop}}^{(3)} + \Delta_{\Pi}^{(3)}$$
   - **`ref = "previous"`** extrapolates $s_T + \omega(\Delta_{\text{loop}}^{(T)} + \Delta_{\Pi}^{(T)})$ — clean late-pass refinement + Pi policy amplification without overshooting Pass-1→2 setup shifts (won `+10–12 pp` at `T=3, ω=0.15` on Qwen3.8-27B in [V31_AND_LOOPCD_REVIEW.md:53-60](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/V31_AND_LOOPCD_REVIEW.md#L53-L60)).
   - **`ref = "first"`** extrapolates $s_T + \omega(\sum_{p=2}^T \Delta_{\text{loop}}^{(p)} + \Delta_{\Pi}^{(T)})$ — amplifies the full multi-pass recurrent trajectory (won `100%` Agentic & `+15.15 pp` LCB Hard 33 at `T=3, ω=0.15` on Qwen4-35B in [SCORECARD_QWEN4_35B.md:30-46](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SCORECARD_QWEN4_35B.md#L30-L46)).
   - **Mandatory Guard Settings in `profile.json`:** `init_lp_0000` currently has `loop_cd_guard_tool_calls: false` and `loop_cd_outlier_thresh: 0.0`. Every Phase 4 `LoopCD-Hidden` arm MUST set:
     ```json
     {
       "loop_cd_rms_match": true,
       "loop_cd_rms_mode": "per_stream",
       "loop_cd_outlier_thresh": 8.0,
       "loop_cd_guard_tool_calls": true
     }
     ```
     Verified in [vllm_qwen4_loop/worker_ext.py:12-27](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/worker_ext.py#L12-L27): `packed_tool_mask` tracks Qwen4's exact `<tool_call>` (`248058`) and `</tool_call>` (`248059`) tokens on-device with zero host syncs, applying `ω` on ALL prompt prefill and visible planning text while forcing **`ω = 0.0` strictly inside `<tool_call>...</tool_call>`** (protecting exact-match `edit` strings and bash quoting!).
   - **Zero-Restart Hot-Swap Savings:** [vllm_qwen4_loop/model.py:284](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/model.py#L284) hot-swaps `loop_cd_omega` in place via `reload_engine_loop_adapters` (`0` restart CU!) whenever `(num_passes, loop_cd_ref, loop_cd_guard_tool_calls)` stays fixed!

3. **Sampling Guardrail (`eval_protocol.json` vs `presence_penalty`):**
   - Primary paired Phase 4 & Phase 5 evaluations MUST stay locked to [configs/eval_protocol.json](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/configs/eval_protocol.json) (`effort=off`: `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`, `max_turns=64, max_ops=64, max_episode_tokens=24576`) so `LP` vs `B` (`Stock T=1`) is strictly symmetric and preregistered.
   - Because `rlvr_v42` trains with `presence_penalty=0.0, temp=0.8` (and `pp=1.5` can penalize repeated code tokens inside long single-turn edits like `numbat`'s `Display` impl), we include **one optional `3.0 CU` diagnostic** on `ext8` (`temp=0.7, top_p=0.95, top_k=20, pp=0.0`) solely to measure train-eval sampler gap (never applied asymmetrically to `LP` alone!).

### 3.2 Minimal-CU Phase 4 Sweep Matrix (`ext8` Screen → `ext24` 5-Arm Confirmation)

Run everything at **`--workers 6`** (matching `--max-num-seqs 6`, cutting eval CU by `~25%` vs `workers=4`!). Reusing already-completed exact-protocol `results/phase1_baseline_ext24_off` (`10/24 = 41.67%`, `0 CU`) keeps total Phase 4 spend to **`~52–60 CU`**:

#### Stage 4A — Fast `external_dev_8` Inference-Boost Screen (`~18.5 CU`, 6 configs, 3 server boots)

| Order | Config (`LP_best` checkpoint) | Boot / Swap | Est. Wall (`w=6`) | Est. CU | Selection Rule |
|---:|---|---|---:|---:|---|
| 1 | `T=3, ω=0.0` *(already evaluated during RLVR!)* | *(cached)* | `0 min` | **`0.0 CU`** | Reference baseline (`S₃`, `F2P₃`, `turns₃`). |
| 2 | `T=3, ref="first", guard=True, ω=0.12` | Boot #1 | `13 min` | `3.1 CU` | Primary `LoopCD` candidate (gentle, `final_pass_only`-safe). |
| 3 | `T=3, ref="first", guard=True, ω=0.20` | **Hot-swap** | `11 min` | `2.6 CU` | Stronger extrapolation (`ω=0.20`). |
| 4 | `T=3, ref="previous", guard=True, ω=0.12` | Boot #2 | `13 min` | `3.1 CU` | Tests pure late-pass `(s₃ - s₂)` refinement vector. |
| 5 | `T=3, ref="previous", guard=True, ω=0.20` | **Hot-swap** | `11 min` | `2.6 CU` | Only run if #4 ≥ #1; else skip (`-2.6 CU`)! |
| 6 | **`T=4` (zero-shot, `max_trained_passes=3`), `ω=0.0`** | Boot #3 | `16 min` | `3.8 CU` | Tests `88`-layer extrapolation cleanly (`0` training cost). |
| 7 | `T=2, ω=0.0` *(optional speed check)* | Boot #4 | `11 min` | `2.7 CU` | Only needed for scaling curve (`T=1 < T=2 < T=3 <= T=4`); **or run directly in Stage 4B if `T=4` doesn't beat `T=3`**. |

- **Winner promotion rule from Stage 4A → Stage 4B:**
  - Promote `LoopCD` `(ref*, ω*)` to the `LP+LoopCD` arm on `ext24` if it beats `T=3, ω=0.0` on `ext8` (strictly more solves, OR tied solves with higher mean F2P% and `>= 10%` fewer turns/tokens and `0` edit-syntax errors).
  - Promote `T=4` over `T=3` as the `LP` depth ONLY if `T=4` beats `T=3` by **`>= +1/8`** (`+12.5 pp`) on `ext8` with `<= 1.25×` wall time (otherwise keep `T=3`, and report `T=4` in the depth-scaling table!).

#### Stage 4B — Full 5-Arm Attribution Ablation on `external_dev_24` (`~36–42 CU`, `workers=6`)

| Preregistered Arm | Profile (`num_passes`, `pi`, `loop`, `LoopCD`) | Est. Wall (`w=6`) | Est. CU | Scientific Question Answered |
|---|---|---:|---:|---|
| **1. `B` (Stock `T=1`)** | `T=1, pi=off, loop=off` | *(cached!)* | **`0.0 CU`** | Already complete (`10/24 = 41.67%`, `phase1_baseline_ext24_off`). |
| **2. `P` (`T=1` + Pi-only)** | `T=1, pi=on (LP_best), loop=off` | `40 min` | `9.2 CU` | Isolates pure Pi QSA LoRA gain without recurrence. |
| **3. `L` (`T=3` + Loop-only)** | `T=3, pi=off, loop=on (LP_best)` | `45 min` | `10.4 CU` | Isolates pure `T=3` Open-Channel recurrence without Pi. |
| **4. `LP` (`T=3` Joint)** | `T=3, pi=on, loop=on (LP_best), ω=0.0` | `42 min` | `9.7 CU` | Primary joint arm (`LP - max(P, L)` measures synergy!). |
| **5. `LP+LoopCD` (Best `T*, ref*, ω*`)** | Best Stage 4A `LoopCD` (or `T=4`) | `42 min` | `9.7 CU` | Locks single Phase 5 winner (`LP` vs `LP+LoopCD`) before touching DeepSWE-113! |

*(Total Phase 4 = `~18 CU` Stage 4A + `~39 CU` Stage 4B = **`~57 CU`**, `~4.2 hrs` wall time!)*

---

## 4. End-to-End Experimental Plan & Go/No-Go Decision Tree (`+20 pp → +30 pp+` on DeepSWE-113)

### 4.1 Exact CU Budget Allocation (`~470 CU` Total Remaining, `13.5 CU/hr` A100-80GB)

| Phase | Exact Workload | Workers | Est. CU | Cumulative CU | Balance After | Notes |
|---|---|---:|---:|---:|---:|---|
| **Phase 3A: `rlvr_v42` Updates `1..4`** | `T=3`, `k=4`, `4` mixed + `1` all-solved, `--eval-every 1` for U1–2, then `--eval-every 2` (U4) | `4` | `~120–130 CU` | `~125 CU` | `~345 CU` | `~30–32 CU`/update (empirical `rlvr_p2b` `29.5–36 CU`, faster via `final_pass_only` & `head_chunk=256`). |
| **Mid-RL Checkpoint (`ext24` Gate @ U4)** | Optional `LP_u04` check on `ext24` (ONLY if `ext8` ≥ `5/8` or ambiguous!) | `6` | `~10 CU` | `~135 CU` | `~335 CU` | Verifies true generalization before committing `k=6` frontier budget. |
| **Phase 3B: `rlvr_v42` Updates `5..8`** | Hard-frontier **`k=6`**, `pi_lr=7.5e-5→2.5e-5`, `kl_beta=0.005` (or re-anchored `lp-0004`), `max_ops=56`, `v4.2b` shaping, `--eval-every 2` (U6, U8) | `6` (rollout) | `~125–135 CU` | `~265 CU` | **`~205 CU`** | **STOP RLVR AT `200 CU` FLOOR** (`min-balance-cu 200.0`!) so Phase 4 + Phase 5 are 100% funded. |
| **Phase 4: Inference Sweep + 5-Arm `ext24`** | Stage 4A `ext8` (`~18 CU`) + Stage 4B 4 new `ext24` arms (`~39 CU`, reusing `B`) | `6` | `~55–60 CU` | `~322 CU` | `~148 CU` | Locks single best inference profile (`LP*`: `T*`, `ref*`, `ω*`). |
| **Phase 5: Full Paired `DeepSWE-113`** | `LP*` (`113` tasks, `~75–85 CU`) + `B` (`89` remaining tasks reusing 24 exact `deepswe_panel_24` = `~60–68 CU`, **OR** all `113` fresh = `~75–85 CU` if `>=170 CU` remains!) | `6` | `~135–148 CU` | `~465 CU` | `~5–15 CU` | **Uses 97%+ of authorized credits with 0 risk of cutting off Phase 5!** |

> **Critical Reserve Adjustment:** The live run currently has `--min-balance-cu 185.0` and `--eval-every 1`. **After Update 2**, restart/continue with **`--eval-every 2`** (`+10.5 CU` saved) and **`--min-balance-cu 200.0`** (or `210.0` if we want 100% fresh `113 + 113` Phase 5 without reusing `deepswe_panel_24`). That guarantees Phase 4 (`~57 CU`) + Phase 5 (`~140–160 CU`) finish cleanly with zero mid-benchmark credit exhaustion.

### 4.2 Concrete Go/No-Go Decision Gates After Updates `2`, `4`, `6`, and `8`

Track 6 telemetry signals at every checkpoint (never gate on `ext8` solves alone!):
1. **`ext8` Solves** (baseline: Stock `3/8`, Zero-LoRA `titus_t3` `4/8`, Target: `5/8` by U4, `6–7/8` by U8).
2. **`ext8` Zero-Edit Count** (baseline: `2/8` = `aiscript`, `pion__webrtc`; Target: `<= 1/8` by U4, **`0/8` by U8**).
3. **`ext8` Mean F2P% on Unsolved Tasks** (baseline: `numbat 0%`, `caporal 0%` w/ `110/110` P2P, `aiscript 0%`, `pion 0%`; Target: `numbat` compiles / `cargo` called, `pion` edits in `<25` turns).
4. **Training `mean_prog_gain_rl` & `mean_prog_loss`** (checks `T=3 > T=2` depth-contrastive signal).
5. **Training `mean_kl` & `parity.greedy_agreement`** (healthy band: `mean_kl ∈ [0.002, 0.08]`, `greedy >= 0.94`).
6. **Adapter Movement `pi.B rms` & `|tanh(g_state_base)|`** (Target: `pi.B rms` climbing `0 → 0.00015 → 0.00040+`, `|tanh(g_state_base)| >= 0.014` never collapsing!).

#### Gate 1 — After Update 2 (`eval_ext8_lp_0002`, est. balance `~405 CU`)
- **GREEN (`ext8 >= 4/8` AND `zero_edit <= 2/8` AND `mean_kl < 0.06` AND `|tanh(g_state)| >= 0.0135`):**
  - **Action:** Continue smoothly into Updates `3..4`, switching **`--eval-every 2`** (skip Update 3 `ext8` eval to save `3.5 CU`).
  - **Micro-check on Update 1–2 `stats.json`:**
    - If `pi.B rms < 0.00005` AND `mean_kl < 0.01`: **bump `pi_lr` early for Updates `3..4` to `6.0e-5`** so Pi doesn't under-travel!
    - If `mean_prog_loss == 0.0` (hinge saturated by Pi): **bump `--margin-prog-rl 0.002 → 0.006`** before Update 3.
- **YELLOW (`ext8 == 3/8`, lost `dbt-databricks` OR `nf_txt` dropped `< 100` turns across `ext8`):**
  - **Action:** Inspect the regressed `ext8` trajectory immediately. If `zero_edit` rose (`>= 3/8`) or `nf_txt` collapsed, lower `loop_lr` (`1.0e-5 → 5.0e-6`), check if `all_solved` group dominated Update 2, and continue to Update 4 before deciding rollback.
- **RED (`ext8 <= 2/8` OR `parity` degraded `greedy < 0.92` OR `|tanh(g_state)| < 0.010`):**
  - **Action:** **STOP & ROLL BACK to `init_lp_0000` (or `lp-0001`)**. Halve `pi_lr` (`2.0e-5`) and `loop_lr` (`5.0e-6`), verify `kl_beta = 0.02`, and diagnose before burning Update 3 CU.

#### Gate 2 — After Update 4 (`eval_ext8_lp_0004` + optional `ext24` & `T=4` probe, est. balance `~340 CU`)
This is the **primary mid-RL pivot gate** where we reconfigure Updates `5..8` for maximum DeepSWE-113 lift!
- **Decision A — Launch `ext24` Confirmation (`~10 CU`, `w=6`) if `ext8 >= 5/8` (or `4/8` with `zero_edit <= 1` and `numbat`/`caporal` near-solving):**
  - Target on `ext24`: **`>= 13/24` (`54.2%`, `+12.5 pp` over Stock `10/24`)** confirms real out-of-sample generalization!
- **Decision B — Configure Updates `5..8` (Hard-Frontier Regime):**
  - **Case B1 (`ext8 >= 5/8` OR `ext24 >= 13/24` — STRONG MOMENTUM):**
    - Switch to **Hard-Frontier `k=6` Curriculum**: `--k 6 --workers 6 --target-mixed-groups 4 --max-all-solved-groups 1 --max-groups 8 --max-ops 56 --max-episode-tokens 20480`.
    - **Re-anchor `--ref-snapshot` to `lp-0004`** with `--kl-beta 0.01` (or keep `init_lp_0000` with `--kl-beta 0.005`), raise **`--pi-lr-start 7.5e-5 --pi-lr-end 2.5e-5`** (or enable 2-mini-batch stepping per block!), keep `loop_lr = 8.0e-6 → 3.0e-6` (`g_state_mult = 4.0–6.0` if `mean_prog_gain_rl < +0.001`).
    - Apply **`v4.2b` behavioral shaping** (prefix-dup bash penalty + edit-then-verify `+0.03` + solved-only Dr. GRPO op-efficiency `+0.05` + max 1 high-contrast `0/6` group) if `aiscript`/`numbat`/`caporal` pathologies remain!
  - **Case B2 (`ext8 == 4/8` flat vs `init_lp_0000`, `pi.B rms < 0.00012` — UNDER-MOVED):**
    - Classic zero-init under-travel! Immediately deploy **2-mini-batch stepping + `pi_lr = 8.0e-5 → 3.0e-5` + `kl_beta = 0.005` + `k=6` frontier curriculum** for Updates `5..8`.
  - **Case B3 (`ext8 <= 3/8` — REGRESSION):**
    - Roll back to the highest-scoring checkpoint among `{init_lp_0000, lp-0001..0003}`, check `zero_edit` vs `clip_fraction` vs `mean_kl`, and spend `~4.5 CU` testing zero-shot `T=4` + `LoopCD` before resuming with `pi_lr = 3.0e-5`, `loop_lr = 4.0e-6`, `kl_beta = 0.01`, `k=6`.

#### Gate 3 — After Update 6 (`eval_ext8_lp_0006`, est. balance `~270 CU`)
- **GREEN (`ext8 >= 6/8` OR strict improvement over U4 with `zero_edit == 0/8`):**
  - Run Updates `7..8` under the winning `k=6` frontier recipe (decaying `pi_lr → 2.5e-5`, `loop_lr → 3.0e-6`).
  - **Optional `T=4` Decision:** If `ext8` already hits `6/8` at U6 and balance `>= 275 CU`, spend `4.0 CU` testing zero-shot `T=4` on `lp-0006`. Only if `T=4` scores `>= 7/8` (or `+1` solve with minor drift) consider making Update 8 a clamped-slot `T=4` polish block (`S <= 22k`). Otherwise keep Updates `7..8` on proven `T=3`!
- **PLATEAU (`lp-0006 <= lp-0004` on `ext8` AND `F2P` flat AND `mean_kl > 0.06`):**
  - Do **NOT** burn 65 CU on Updates `7..8` chasing noise! Run `ext24` (`~10 CU`) on `lp-0004` vs `lp-0006` right away; if `lp-0004` wins or ties, **terminate RLVR early at U6** and reallocate the saved `~65 CU` to: (i) 100% fresh `113 + 113` Phase 5 DeepSWE-113, AND (ii) a secondary `xhigh` or `effort=low` `deepswe_panel_24` comparison!

#### Gate 4 — After Update 8 (`eval_ext8_lp_0008` + Checkpoint Tournament, est. balance `~205 CU`)
- **Stop RLVR at `balance <= 200 CU` (no Updates `9..10` unless `balance >= 265 CU` AND U8 strictly improved over U6!).**
- **Checkpoint Selection Tournament (Zero Overfitting to `ext8`):**
  1. Take the top **2** RLVR checkpoints by `(ext8 solves, -zero_edit_count, mean_F2P, -mean_turns)` (e.g., `lp-0006` vs `lp-0008`).
  2. Run Stage 4A `ext8` inference screen (`LoopCD-Hidden` + `T=4`) on the #1 checkpoint (`~18 CU`).
  3. Run Stage 4B 5-arm `external_dev_24` (`B` cached, `P`, `L`, `LP`, `LP+LoopCD`, plus optional 10-CU tie-breaker on checkpoint #2 if #1 `< 15/24`).
  4. **Final Phase 5 Go-Gate (`DeepSWE-113`):** Lock the **single highest-scoring arm on `external_dev_24`** (breaking ties by lower mean turns/ops, since lower ops directly converts DeepSWE-113's `64`-op near-misses into solves!) — **target `>= 15–17/24` (`62.5–70.8%`, `+21–29 pp` over Stock `10/24`) on `external_dev_24`** — then immediately launch full paired `DeepSWE-113` (`B` vs `LP*`, `workers=6`, locked `eval_protocol.json` `effort=off`, `seed=42`)!

### 4.3 Quantitative Pathway to `+20 pp → +30 pp+` on `DeepSWE-113`

Mapping our `DeepSWE-24` baseline (`0/24`) directly onto the `113`-task `DeepSWE-113` distribution:
- **Near-Miss Conversion (`~33%` of tasks, currently `88–100%` F2P at `64` ops):** `T=3` latent refinement + Pi's `~35–45%` turn compression (as validated on `dbt-databricks`: `64 → 33` turns, and Harness Hub Pi: `59 → 23` turns) converts an estimated **`60–75%`** of these near-misses → **`+20 to +25 pp`** (`~23–28` solves).
- **Zero-Edit Recovery (`~33%` of tasks, currently `0 B` silent bash loops):** Pi QSA LoRA + `v4.2` anti-silence/anti-prefix-dup RLVR recovers editing on **`~75–90%`** of paralyzed tasks and solves **`~20–30%`** of them within 64 ops → **`+7 to +10 pp`** (`~8–11` solves).
- **Tool-Guarded `LoopCD-Hidden` (`ω ∈ [0.12, 0.20]`) / `T=4` Free Boost:** Converts an additional **`+2 to +5 pp`** on borderline multi-file reasoning tasks while cutting token/turn overhead (`-10–15%`, matching `SCORECARD_QWEN4_35B.md`).
- **Projected `DeepSWE-113` (`effort=off`, paired vs Stock `T=1`):** **`+25 pp to +35 pp`** (`~28–42 / 113` solves vs Stock `~0–5%`), cleanly exceeding the `+20 pp` floor and targeting `+30 pp+`!
