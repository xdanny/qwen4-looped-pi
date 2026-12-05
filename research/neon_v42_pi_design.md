# Open-Channel v4.2-Pi Engineering Blueprint (`Qwen/Qwen4-35B-A3B` + Pi Coding Agent on DeepSWE-113)

> **Status:** Read-only architecture & training blueprint (0 code files modified, 0 Colab CU spent).  
> **Target codebase:** `src/qwen4_looped_pi/`, `vllm_qwen4_loop/`, `scripts/`  
> **MIT reference ported & extended:** Jason Titus's `refs/loopedqwen` (Open-Channel v4.1) and `refs/loopedqwen-next` (FP8 PyTorch port).

---

## Executive Verdict & Immediate Action on `task-1148`

**Verdict: Let `task-1148` finish Update 4 (`block_0004`, already at `8/8` rollout groups on disk), then PAUSE `task-1148` before Update 5 and immediately pivot to a fresh Open-Channel v4.2-Pi build.**

1. **Why continuing `v1` `T=2` RLVR past Update 4 is throwing ~72–110 CU at a closed loop:**
   - Direct tensor inspection of [checkpoints/stage1_v1/loop_only_s1/loop_adapter.safetensors](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/checkpoints/stage1_v1/loop_only_s1/loop_adapter.safetensors) and [checkpoints/rlvr_p2b/lp-0003/loop_adapter.safetensors](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/checkpoints/rlvr_p2b/lp-0003/loop_adapter.safetensors) proves our current Stage 1 + RLVR loop gates are **mathematically sealed**: `mean |tanh(g_state_0)| = 0.00087` (`0.087%`), and our extra zero-initialized `C` selector (`sigmoid(C @ z) ≈ 0.50`) halves that again to **`0.0435%` effective state carry** — **`~80×` smaller** than Jason's Qwen4-35B Open-Channel v4.1 checkpoint (`~3.55%` at Step 40, [SUSHI_QWEN4_35B.md:51](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SUSHI_QWEN4_35B.md:51)).
   - Consequently, our `T=2` carry gain peaked at **`+0.000368 nats`** (step 20) and **shrank to `+0.000259 nats`** once Core+Coda LoRAs unlocked at step 21 ([carry_ablation.json](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/checkpoints/stage1_v1/loop_only_s1/carry_ablation.json)) — **`20×` smaller** than Jason's **`+0.00755 nats` (`T=3`)** zero-LoRA gain ([SCORECARD_QWEN4_35B.md](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SCORECARD_QWEN4_35B.md)).
   - Meanwhile, our Stage 1 SFT corpus ([train_demos_27.jsonl](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/results/stage1_demo_collection/train_demos_27.jsonl)) stripped all `<think>` traces without preserving concise visible plans, leaving **`76.5%` (`511/668`) of non-final tool turns completely blank (`content == ""`)**. That prior collapsed `ext8` non-final visible text turns from **`102`** (stock `effort=off`) to **`13`** (Stage 1) and locked `aiscript` and `caporal` into `txt=0, edits=0` silent bash loops even after `rlvr_p2b` Update 3 recovered `dbt-databricks` (`10/11 F2P`, `43/43 P2P`, `8.9 KB` patch) and `numbat` (`13` edits, `8.3 KB` patch).
2. **Why finishing Update 4 (`block_0004`) before pausing is optimal:**
   - All 8 rollout groups in [results/rlvr_p2b/block_0004](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/results/rlvr_p2b/block_0004) are already complete on disk (`5` mixed groups: `mkdocs-include-markdown-plugin-46`, `pyairtable-422`, `eslint-plugin-playwright-369`, `eslint-plugin-boundaries-299`, `rust-phf-336`). Banking Update 4 adds verified solved `train_pool` trajectories and closes out the `v1` baseline curve, while stopping before Updates 5–6 saves **`~72–108 CU`** (`~36 CU`/update).
3. **Zero-CU Data Advantage Already on Disk:**
   - Across `stage1_demo_collection`, `results/rlvr`, and `results/rlvr_p2b` (`train_pool` only, strictly disjoint from `ext24` and `DeepSWE-113`), we **already have `106` verified solved episodes across `44` unique `train_pool` tasks (`582,973` assistant output tokens; `~1.6M` total trajectory tokens)** — including `31/31` `effort=high` solved trajectories containing full `reasoning` traces (`mean 15,059 chars/episode`) that we can distill locally on CPU at **0 CU** into crisp 1–2 sentence visible pre-tool plans.
4. **Budget Envelope:**
   - The full **Open-Channel v4.2-Pi** pipeline (0-CU concise-plan corpus synthesis → fresh zero-LoRA Phase A `T=2/3` (`25 CU`) → Phase A `ext8` gate (`8 CU`) → concise-plan Pi QSA warmup (`16 CU`) → 4 updates of `T=3` Depth-Contrastive GSPO RLVR + `ext24` gate (`155 CU`) → Phase 4 5-arm ablations (`60 CU`) → Phase 5 full paired DeepSWE-113 (`125 CU`)) totals **`389 CU`** out of our **`~450 CU`** spendable budget above the **`133.05 CU`** floor, preserving **`~61 CU`** of protected reserve.

---

## 1. Root-Cause Gap Analysis: `+0.00037 nats` (`T=2`) vs `+0.00755 nats` (`T=3`, `+18.3 pp` LCB v6)

### 1.1 Empirical Head-to-Head Comparison

| Dimension | Our `stage1_v1` + `rlvr_p2b/lp-0003` | Jason Open-Channel v4.1 (`Qwen4-35B-A3B`) | Quantitative Impact |
| :--- | :--- | :--- | :--- |
| **Phase A carry gain (held-out)** | **`+0.000368 nats`** (`T=2`, step 20) → shrinks to **`+0.000259 nats`** (step 100 after LoRA unlock) | **`+0.00755 nats`** (`T=3`, step 40, 0 LoRAs; [SCORECARD_QWEN4_35B.md](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SCORECARD_QWEN4_35B.md)) | **`20.5×` gap** (`29.2×` vs our step-100 ckpt) |
| **Downstream coding gain** | `ext8`: `3/8` (`+0/8` vs stock `effort=off` `3/8`) | LiveCodeBench v6: `48.33% → 66.67%` (**`+18.33 pp`** at `T=3`); BFCL `+3.33 pp`; AIME24 `+6.67 pp`; Micro `+24/681` | `T=2` was flat (`48.33%`); **entire jump occurs at `T=3`** |
| **Measured gate opening `mean \|tanh(g_state)\|`** | **`0.087%`** (`max 0.458%`), halved by `C` selector to **`0.0435%`** effective | **`~3.55%`** on Qwen4-35B Step 40 ([SUSHI_QWEN4_35B.md:51](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SUSHI_QWEN4_35B.md:51)); `9.1–9.5%` on Qwen3.8-27B v4 | **`~80×` weaker state carry** in ours |
| **Active LoRAs during Phase A** | `0` for steps `1..20` (`T=2` only), then **175 Core+Coda LoRAs (`11.32M` params)** unlocked at step 21 | **ZERO active LoRAs** through Step 60 (`ckpt_best` = Step 40, **0 LoRAs**!) | Our LoRAs absorbed `92.5%` of CE drop (`0.00347` total vs `0.00026` carry) |
| **Bridge parameter layout** | `7.64M` bridge (`entry_r=128`, `mixer_r=64`, extra `C` selector, `layer_tap`) + `11.32M` Core/Coda LoRA | **`12.15M` pure bridge** (`entry_r=128`, `mixer_r=128`, no `C` selector, `core_exit`) + **`0` LoRA** | Higher-capacity `core_exit` mixers, zero LoRA shortcut |
| **`g_state_base` LR & steps** | Flat **`1.0e-4`** for all bridge params; **15 CE + 5 KL steps** (`grad_accum=1`) | **`1.2e-3`** (`12×` base `1e-4`; `2.5e-3–5e-3` in v4 guide) for **40–60 pure-gate steps** (`grad_accum=4`) | **`12×` LR × `2.7×` steps × `4×` batch = `~32×` effective AdamW travel** |
| **Phase A training depth** | **100% `T=2`** during warmup (`training_sft.py:315`); `p3`/`rem1` stayed `0.0` until after LoRA unlock | **Mixed `T=2` & `T=3`** from Step 1 (`--train-passes 2,3`) | `T=3` refinement path was never opened before LoRA shortcut |
| **KL regularization** | Every 4th step **standalone KL with `lambda_kl = 1.0`** (`grad_norm` `0.48–1.15` = `15–40×` CE norm!) | Inline `lam_kl = 0.10–0.18` on `20–22%` retention packs alongside CE + margins | Our standalone KL literally yanked `g_state` back to `0` every 4 steps |
| **Carry forcing & depth margins** | None (`anchor_dropout = 0`, `lam_margin = 0`, `lam_prog = 0`) | `anchor_dropout = 0.08–0.15`, `lam_margin = 0.5–1.0` (vs `d=1`), `lam_prog = 0.4–1.0` (`T=3 < T=2`) | Ours had zero gradient forcing `T=3` to beat `T=2` or `T=2` to beat `T=1` |
| **Phase A token volume** | `27` demos, `grad_accum=1`, 15 CE warmup steps ≈ **`~50k–150k` tokens** (all `<think>` stripped) | `4,298` verified traces, `pack_len=8192 × grad_accum=4 × 40 steps` = **`1.31M` tokens** | **`10×–26×` more Phase A tokens** |

### 1.2 Exact Mechanistic Dissection of All 8 Failure Causes

#### Gap 1 — AdamW Displacement Ceiling (`12×` Too-Low `g_state` LR + 15 CE Warmup Steps)
In [training_sft.py:302-315](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_sft.py:302-315), every bridge parameter (1D gates AND 2D matrices `A, B, C`) shares a single flat LR `1e-4` across `warm = 20` steps (`15` CE steps and `5` standalone KL steps at `grad_accum = 1`). Under AdamW with `eps = 1e-8`, each coordinate moves at most `η` per step:
$$\max |\Delta g_{\text{state}}| \le N_{\text{CE}} \cdot \eta = 15 \times 10^{-4} = 0.0015 \implies \tanh(0.0015) \approx 0.15\%$$
Measured in `checkpoints/stage1_v1/loop_only_s1/loop_adapter.safetensors`: `mean |g_state_0| = 0.00087` (`max = 0.00458`). It was **mathematically impossible** for our gates to reach Jason's `3.55%–9.5%` open-channel operating regime in 15 CE steps at `1e-4`!

By contrast, Jason ([runpod_qwen4_35b_smart.py:310-314](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/scripts/runpod_qwen4_35b_smart.py:310-314), [model.py:984-1092](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen-next/src/looped_qwen_next/model.py:984-1092), [train_fp8_sft.py:539-540](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen-next/scripts/train_fp8_sft.py:539-540)) decouples gate optimizer groups with **separate per-group `clip_grad_norm_(..., 1.0)`**:
- `g_state_base`: `lr = 12 × base_lr = 1.2e-3` (up to `2.5e-3` on 27B; `wd = 0.0`) → in 40 steps can move up to `40 × 1.2e-3 = 0.048` (`tanh ≈ 4.8%`, matching the measured `3.55%` on Qwen4-35B!).
- `g_mix_base`: `lr = base_lr = 1.0e-4` (`wd = 0.0`).
- `mixer.gamma`: `lr = base_lr / sqrt(N_mixers) = 5.0e-5` (`N_mixers = 4`, `wd = 0.0`) so summed cross-pass variance stays `O(1)`.
- `*_pass`, `*_rem`, `delta_kappa*`, `norm*`: `lr = 0.4 × base_lr = 4.0e-5` (`wd = 0.0`) to prevent `3×` sign-step pileup across `base + pass + rem` and exponential `(1 + tanh(dkappa))^4` gain drift.
- `entry_a/b`, `mix_a/b`: `lr = base_lr = 1.0e-4` (`wd = 0.01`), clipped in a separate group so 2D matrix norms never throttle 1D gate gradients.

#### Gap 2 — Extra Zero-Initialized `C` Selector Halves Carry & Step-0 Gate Gradients
Compare our [loop_modules.py:61-80](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/loop_modules.py:61-80) against Jason's [looped_qwen38_flash.py:398-422](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/looped_qwen38_flash.py:398-422):
- **Ours (`HCWorkspaceEntry`):**
  $$z = \operatorname{SiLU}(A\,[\hat{a}; \hat{s}]), \quad \sigma_C = \operatorname{sigmoid}(C z) \in \mathbb{R}^{4}, \quad \Delta h = \sigma_C \odot \Big[\tanh(g_{\text{state}})(\operatorname{match}(v,a) - a) + \tanh(g_{\text{mix}})\,\operatorname{match}(B z, a)\Big]$$
  Because $C$ is initialized to $0$ (and stayed at `rms = 0.0034–0.0041`), $\sigma_C \approx 0.50$ throughout training! This **cuts both forward state carry AND $\partial \mathcal{L}/\partial g_{\text{state}}, \partial \mathcal{L}/\partial g_{\text{carry}}$ by `50%`**, and adds a dead sigmoid saturation path in both Entry and all 4 Mixers.
- **Jason v4.1 (no `C` selector):**
  $$h_{\text{in}} = a + \tanh(g_{\text{state}}) \odot (\hat{s} - a) + \tanh(g_{\text{mix}}) \odot \operatorname{rms\_match}_4(\delta, \operatorname{sg}(a))$$
  Full `1.0×` direct gradient flows into `g_state` and `g_mix` from Step 0.

#### Gap 3 — `norm_s` Cancellation Bug in Our `_match(v, a)` vs Jason's `mul_ref_rms`
In [loop_modules.py:72,78](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/loop_modules.py:72):
$$v = (1 + w_{\text{norm\_s}}) \odot \frac{s}{\operatorname{RMS}_4(s)}, \qquad \text{ours uses } \operatorname{match}(v, a) = v \cdot \frac{\operatorname{RMS}_4(\operatorname{sg}(a))}{\operatorname{RMS}_4(v)}$$
Dividing $v$ by $\operatorname{RMS}_4(v)$ **cancels any per-stream amplitude scaling learned by $(1 + w_{\text{norm\_s}})$**. Jason's Qwen4-35B Open-Channel v4.1 (`s_hat_mode = "mul_ref_rms"`, [looped_qwen38_flash.py:400](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/looped_qwen38_flash.py:400), [SUSHI_QWEN4_35B.md:51-58](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SUSHI_QWEN4_35B.md:51-58)) computes:
$$\hat{s} = \operatorname{GroupedRMSNorm}_s(s) \cdot \operatorname{RMS}_4(\operatorname{sg}(a)) = (1 + w_{\text{norm\_s}}) \odot \frac{s}{\operatorname{RMS}_4(s)} \cdot \operatorname{RMS}_4(\operatorname{sg}(a))$$
This preserves exact per-stream RMS alignment at init ($w_{\text{norm\_s}} = 0 \implies \operatorname{RMS}_4(\hat{s}) = \operatorname{RMS}_4(a)$) while allowing $(1 + w_{\text{norm\_s}})$ to modulate stream gain cleanly without redundant RMS recomputation.

#### Gap 4 — `mixer_source = "layer_tap"` (`r=64`) vs `"core_exit"` (`r=128`)
In [model.py:422-434](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/model.py:422-434), our 4 QSA mixers at layers `{15, 19, 23, 27}` receive `previous_taps[i]` (same-layer input from pass `p-1`) with `mixer_rank = 64`. At layer 15 in pass 2, `previous_taps[15]` is only 3 GDN layers past the entry anchor `a` — almost collinear with pass 2's own L15 input!
Jason's Qwen4-35B configuration ([runpod_qwen4_35b_smart.py:308](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/scripts/runpod_qwen4_35b_smart.py:308), [SUSHI_QWEN4_35B.md:16](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SUSHI_QWEN4_35B.md:16)) uses **`mixer_source = "core_exit"`** and **`mixer_rank = 128`**: every QSA mixer at `{15, 19, 23, 27}` directly injects the full **16-layer deep core exit `s_{p-1}` (output of L27)** into each QSA macro-block boundary. This delivers `2×` mixer projection rank, vastly stronger cross-depth feature feedback (16 layers ahead instead of 0–3 layers), AND **saves `1.0–1.5 GiB` of activation VRAM** during training because `previous_taps[15,19,23,27]` no longer needs to be stored across passes!

#### Gap 5 — 100% `T=2` Warmup + Early Core/Coda LoRA Unlock (`Step 21`) Hijacked Carry
In [training_sft.py:315](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_sft.py:315), `depth = 2 if post < 0 else ...` meant:
1. All 20 bridge warmup steps ran strictly `T=2`. `g_*_p3` and `g_*_rem1` had **literally zero gradient** before LoRA unlock!
2. At Step 21, we unlocked **630 Core+Coda LoRA tensors (`11,324,800` params across 20 layers)** while `|tanh(g_state)|` was still `0.087%`. Static rank-16 LoRAs immediately reduced held-out CE from `0.14469 → 0.14122` (`-0.00347 nats`), while **shrinking carry gain from `+0.000368` down to `+0.000259 nats`** (`92.5%` static LoRA shortcut!).
3. Even more striking: in Jason's Qwen4-35B run ([SCORECARD_QWEN4_35B.md](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/docs/SCORECARD_QWEN4_35B.md)), `ckpt_best` was **Step 40 while LoRAs were still completely frozen (`--freeze-lora-steps 60`)**! Zero active LoRAs gives **exact stock `T=1` invariance**, zero catastrophic forgetting on tool-calling/coding syntax, and forces 100% of loss reduction through the `T=2/T=3` recurrent workspace channel. And critically, on Jason's scorecard, `T=2` was flat on LiveCodeBench v6 (`48.33%` vs `48.33%` stock), whereas **`T=3` jumped `+18.33 pp` to `66.67%`**. Being stuck at `T=2` missed the exact depth threshold where recurrent code refinement kicks in.

#### Gap 6 — Destructive Standalone `lambda_kl = 1.0` Steps Yanked Gates Back to Zero
Inspecting [stage1_metrics.jsonl](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/checkpoints/stage1_v1/joint_s1_warmup/stage1_metrics.jsonl) and [training_sft.py:312,323](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_sft.py:312):
- Every 4th step executed a **pure KL step** (`loss = 1.0 * KL(p_{T=1} || p_{T=d})`) with **zero CE term**.
- Measured `grad_norm` on those pure KL steps spiked to **`0.48–1.15`**, which is **`15×–40×` larger** than CE steps (`grad_norm = 0.01–0.03`), often computed on tiny `1–265` token windows!
- Because $\operatorname{KL}(p_{T=1} \,\|\, p_{T=d})$ has its exact global minimum at **`g_state = g_mix = gamma = 0`**, every 4th step violently slammed the barely-opened gates back toward zero.
- Jason ([train_fp8_sft.py:526](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen-next/scripts/train_fp8_sft.py:526)) instead applies light **inline KL (`lam_kl = 0.10–0.18`)** on `20–22%` retention packs *jointly* with CE, plus a tiny stop-token Bernoulli KL (`lam_stop = 0.15`), stabilizing logit calibration without cancelling gate opening.

#### Gap 7 — Missing `anchor_dropout` (`force_carry`) and Dual Progressive Margins (`lam_margin`, `lam_prog`)
Without `anchor_dropout`, pass `p` receives `100%` of the Prelude anchor `a` on every step, so standard next-token CE can match `T=1` performance with `g_state = 0`. Jason's v4.1 closes this escape hatch with two orthogonal mechanisms:
1. **`anchor_dropout` (`p_drop = 0.10–0.15`, [looped_qwen38_flash.py:393-397](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/looped_qwen38_flash.py:393-397)):** Randomly zeros `p_drop` of anchor elements (inverted scaling `1/(1-p_drop)`) on pass `p >= 2`, mathematically forcing the entry bridge to reconstruct dropped information from `s_{p-1}` via `g_state` and `g_mix`.
2. **Dual Progressive Margins ([looped_head_optim.py:85-162](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/looped_head_optim.py:85-162)):**
   - **Carry Margin (`lam_margin`):** Penalizes $\operatorname{ReLU}(\mathcal{L}_{T} - \mathcal{L}_{\text{anchor-only}}^{\text{sg}} + m_{\text{carry}})$ so the looped pass must strictly beat the zero-carry (`d=1`) baseline by at least `m_carry` nats.
   - **Progressive Depth Margin (`lam_prog`):** On `T=3` steps, penalizes $\operatorname{ReLU}(\mathcal{L}_{T=3} - \mathcal{L}_{T=2}^{\text{sg}} + m_{\text{prog}})$ so pass 3 must strictly refine pass 2 instead of idling.

#### Gap 8 — `26×` Less Phase A Data + `<think>`-Stripping Destroying Visible Planning
Our Stage 1 trained on only `27` single-trajectory demos (`grad_accum = 1`) after [collect_sft_demos.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/scripts/collect_sft_demos.py) stripped all `reasoning` traces (`mean 15,059 chars/episode`), leaving `76.5%` of non-final assistant turns with zero visible text before tool calls. This simultaneously starved Phase A of token diversity (`~50k–150k` tokens vs Jason's `1.31M` tokens at Step 40) and poisoned our multi-turn coding agent with the `txt=0` silent bash-loop habit (quantified in Section 3.1).

---

## 2. Exact Open-Channel v4.1 Port Specification for `qwen4_looped_pi` & `vllm_qwen4_loop`

### 2.1 Core Bridge Equations (`HCWorkspaceEntryV42` & `HCCrossPassMixerV42`)

Drop all `C` selector matrices, switch `s_hat` to `mul_ref_rms`, switch `mixer_source` to `core_exit` with `mixer_rank = 128`, use `max_extra_passes = 3` (supporting `T ∈ {1, 2, 3, 4}` with exact pass/remaining-pass indexing `pi = min(p - 2, 2)`, `ri = min(T - p, 2)`), and add `anchor_dropout`, `force_carry`, and `control_t1` (`d=1`).

Let $H = 2048$, $M = 4$ (`hc_count`), $D = M \cdot H = 8192$, $\epsilon = 10^{-6}$, and for any tensor $u \in \mathbb{R}^{\dots \times 4 \times 2048}$ define per-stream RMS in FP32:
$$\operatorname{RMS}_4(u) = \sqrt{\frac{1}{H}\sum_{j=1}^{H} u_{\dots, m, j}^2 + \epsilon} \in \mathbb{R}^{\dots \times 4 \times 1}, \qquad \operatorname{rms\_match}_4(u, r) = u \cdot \frac{\operatorname{RMS}_4(\operatorname{sg}(r))}{\operatorname{RMS}_4(u)}$$

#### A. `HCWorkspaceEntryV42` (Replaces [loop_modules.py:42-81](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/loop_modules.py:42-81))
- **Parameters (`3,276,800` total, all stored FP32):**
  - `norm_s`, `norm_a`: `[4, 2048]` initialized to `0.0` (used as `(1 + w)`).
  - `entry_a`: `[128, 16384]` initialized $\mathcal{N}(0, 1/\sqrt{16384})$.
  - `entry_b`: `[8192, 128]` initialized $\mathcal{N}(0, 1/\sqrt{128})$ (**`delta_rms_match=True` init**, NOT `1e-3`).
  - `g_state_base`, `g_mix_base`: `[4, 2048]` initialized to `0.0`.
  - `g_state_pass`, `g_state_rem`, `g_mix_pass`, `g_mix_rem`: `[3, 4, 2048]` initialized to `0.0`.
- **Forward pass at pass $p \ge 2$ of total depth $T$ (inputs: anchor $a \in \mathbb{R}^{B \times S \times 4 \times 2048}$, previous core exit $s_{p-1}$):**
  1. **Control `d=1` (`anchor_only=True`):** Return `a` unmodified (exact zero-carry control with `T=1` output distribution).
  2. **Anchor dropout (training only, `anchor_dropout > 0`, `not force_carry`):**
     $$a_{\text{eff}} = \frac{a \odot \mathbf{m}}{1 - p_{\text{drop}}}, \quad \mathbf{m} \sim \operatorname{Bernoulli}(1 - p_{\text{drop}})$$
     Reference norm `ref_a = a.detach()` (always uses un-dropped anchor RMS!).
  3. **Normalized streams & `mul_ref_rms` target:**
     $$n_s = (1 + w_{\text{norm\_s}}) \odot \frac{s_{p-1}}{\operatorname{RMS}_4(s_{p-1})}, \qquad n_a = (1 + w_{\text{norm\_a}}) \odot \frac{a_{\text{eff}}}{\operatorname{RMS}_4(a_{\text{eff}})}$$
     $$\hat{s} = n_s \cdot \operatorname{RMS}_4(\operatorname{sg}(a)) \qquad (\text{exact } \texttt{s\_hat\_mode="mul\_ref\_rms"})$$
  4. **Low-rank cross-stream mixing (`r = 128`) with per-stream `delta_rms_match`:**
     $$\delta = \big(\operatorname{SiLU}(\operatorname{cat}(n_s, n_a) \, W_{A}^\top)\big) W_{B}^\top \in \mathbb{R}^{B \times S \times 4 \times 2048}, \qquad \tilde{\delta} = \operatorname{rms\_match}_4(\delta, \operatorname{sg}(a))$$
  5. **Additive pass/remaining gates & output:**
     $$g_s = g_{\text{state,base}} + g_{\text{state,pass}}[\min(p-2, 2)] + g_{\text{state,rem}}[\min(T-p, 2)]$$
     $$g_m = g_{\text{mix,base}} + g_{\text{mix,pass}}[\min(p-2, 2)] + g_{\text{mix,rem}}[\min(T-p, 2)]$$
     $$\text{If } \texttt{force\_carry}: \quad h_{\text{in}} = \hat{s} + \tanh(g_m) \odot \tilde{\delta} \quad \text{(hard } 100\% \text{ carry ablation)}$$
     $$\text{Else}: \quad h_{\text{in}} = a_{\text{eff}} + \tanh(g_s) \odot (\hat{s} - a_{\text{eff}}) + \tanh(g_m) \odot \tilde{\delta}$$

#### B. `HCCrossPassMixerV42` at QSA Layers `{15, 19, 23, 27}` (Replaces [loop_modules.py:84-110](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/loop_modules.py:84-110))
- **Source:** **`mixer_source = "core_exit"`** — every mixer at $i \in \{15, 19, 23, 27\}$ consumes `m_prev = s_{p-1}` (the full 16-layer core exit from L27 of pass $p-1$).
- **Parameters (`2,219,008` per mixer × `4` mixers = `8,876,032` total):**
  - `norm`: `[4, 2048]` init `0.0`.
  - `mix_a`: `[128, 8192]` init $\mathcal{N}(0, 1/\sqrt{8192})$; `mix_b`: `[8192, 128]` init $\mathcal{N}(0, 1/\sqrt{128})$.
  - `gamma`, `delta_kappa`: `[4, 2048]` init `0.0`.
  - `gamma_pass`, `gamma_rem`, `dkappa_pass`, `dkappa_rem`: `[3, 4, 2048]` init `0.0`.
- **Forward pass (inputs: current layer input $x \in \mathbb{R}^{B \times S \times 4 \times 2048}$, previous core exit $s_{p-1}$):**
  1. If `anchor_only`: return `x` unmodified.
  2. $u = (1 + w_{\text{norm}}) \odot \dfrac{s_{p-1}}{\operatorname{RMS}_4(s_{p-1})}$, $\quad \delta = \big(\operatorname{SiLU}(u \, W_{\text{mix\_a}}^\top)\big) W_{\text{mix\_b}}^\top$, $\quad \tilde{\delta} = \operatorname{rms\_match}_4(\delta, \operatorname{sg}(x))$.
  3. $\gamma = \gamma_{\text{base}} + \gamma_{\text{pass}}[\pi] + \gamma_{\text{rem}}[\rho]$, $\quad \delta\kappa = \delta\kappa_{\text{base}} + \delta\kappa_{\text{pass}}[\pi] + \delta\kappa_{\text{rem}}[\rho]$.
  4. $x_{\text{out}} = x + \tanh(\delta\kappa) \odot x + \tanh(\gamma) \odot \tilde{\delta}$.

#### C. Parameter Count Summary (`v1` vs `v4.2-Pi`)

| Component | `v1` Current | `v4.2-Pi` Phase A (Zero-LoRA) | `v4.2-Pi` Joint (Phase A + Pi QSA) |
| :--- | ---: | ---: | ---: |
| `HCWorkspaceEntry` | `3,211,776` (with `C`) | **`3,276,800`** (no `C`, `max_extra=3`) | **`3,276,800`** |
| `4 × HCCrossPassMixer` | `4,424,704` (`r=64`, `layer_tap`) | **`8,876,032`** (`r=128`, `core_exit`) | **`8,876,032`** |
| Core + Early-Coda Loop LoRA | `11,324,800` (630 tensors, shortcut!) | **`0`** (**Zero-LoRA!**) | **`0`** (keep zero unless Phase A plateaus!) |
| Pi QSA LoRA (`L15,19,23,27,31`, `r=32`) | `3,440,640` (40 tensors) | `0` (frozen/absent in Phase A) | **`3,440,640`** |
| **Total Adapter Params (BF16 size)** | `22,401,920` (`44.8 MB`) | **`12,152,832` (`24.3 MB`)** | **`15,593,472` (`31.2 MB`)** |

### 2.2 `LoopCD-Hidden` with `per_stream` RMS + Outlier & Span Gating (Inference-Time Free Boost)

Port directly from [looped_qwen38_flash.py:678-700](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/looped_qwen38_flash.py:678-700) and [loop_guards.py:257-334](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py:257-334) into `vllm_qwen4_loop/model.py` right after the final Core exit $s_T$ (before entering Coda `L28`):
- Given final exit $s_T \in \mathbb{R}^{S \times 4 \times 2048}$ and reference exit $s_{\text{ref}} = s_{T-1}$ (or $s_1$ for `ref="pass1"`), and per-token gate $\omega_t \ge 0$:
  1. **Outlier channel protection (FP32, `outlier_rms_thresh = 8.0`):** Compute per-stream RMS $\sigma_{t,m} = \operatorname{RMS}(s_{T,t,m})$; keep mask $M_{\text{out}} = (|s_{T,t,m,j}| \le 8.0\,\sigma_{t,m})$ so massive outlier channels are never amplified.
  2. **Extrapolation + `per_stream` RMS re-matching** (critical for Qwen4's 4-stream Hyper-Connections, where global flat RMS mixes stream norms and causes distortion!):
     $$\tilde{s}_{T,t,m} = s_{T,t,m} + \omega_t \cdot M_{\text{out}} \odot (s_{T,t,m} - s_{\text{ref},t,m})$$
     $$s_{T,t,m}^{\text{CD}} = M_{\text{out}} \odot \left(\tilde{s}_{T,t,m} \cdot \frac{\operatorname{RMS}_{\text{clean}}(s_{T,t,m})}{\operatorname{RMS}_{\text{clean}}(\tilde{s}_{T,t,m})}\right) + (1 - M_{\text{out}}) \odot s_{T,t,m}$$
  3. **Pi Coding-Agent Span Gating (`v4.2-Pi` improvement):** Jason proved `LoopCD` hurts non-thinking JSON/tool formatting if left on blindly (`thinking_gated=True` in `loop_guards.py`). For `effort=off` Pi coding agents, we apply `ω ∈ [0.15, 0.25]` **ONLY during visible planning / reasoning text (before `<tool_call>` opens)** and force **`ω = 0.0` strictly inside `<tool_call>...</tool_call>` JSON arguments** so exact-match `edit` strings and bash quoting retain 100% stock precision.

### 2.3 Detached Chunked-Head + Dual Progressive Margins + Pre-Backward Eviction (PyTorch Port)

Port [looped_head_optim.py:25-162](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen/looped_head_optim.py:25-162) and [_WeightedChunkedHeadFn in loop_math.py:765-875](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen-next/src/looped_qwen_next/loop_math.py:765-875) into a new `src/qwen4_looped_pi/head_optim.py`:
- **Why this matters on A100-80GB:** Qwen4-35B's vocabulary is $V = 248{,}320$. Materializing `[S, V]` FP32 logits at $S = 24{,}576$ costs **`24.4 GiB`** per pass (OOM!). Even PyTorch's naive autograd over chunked CE retains intermediate graph tensors until backward completes.
- **Exact algorithm (`DetachedProgressiveHeadLoss`):**
  1. Run trunk forward under gradient checkpointing to produce final Coda hidden states $h_T \in \mathbb{R}^{N \times 2048}$ (and when `T=3` with `lam_prog > 0`, also run Coda under `torch.no_grad()` on `s_2.detach()` to obtain $h_{T=2}^{\text{sg}}$; and on `s_1.detach()` under `torch.no_grad()` to obtain $h_{T=1}^{\text{sg}}$ — **zero extra Core passes, zero extra activation checkpoints, `<15%` forward wall-time!**).
  2. **Detached chunk loop (`chunk = 256` tokens → `[256, 248320]` FP32 = only `254 MiB` peak!) under `torch.no_grad()`:**
     - Compute exact scalar NLLs $\ell_T, \ell_{T=2}^{\text{sg}}, \ell_{T=1}^{\text{sg}}$, top-$K$ (`K=64`) + tail-mass forward KL against `h_{T=1}^{\text{sg}}` (`lam_kl = 0.12`), and Bernoulli stop-token KL (`lam_stop = 0.15` on `<|im_end|>`, `<|endoftext|>`, `</tool_call>`).
     - Compute exact hinge indicator gates for Dual Progressive Margins:
       $$c_{\text{margin}} = \mathbb{1}\big[\ell_T - \ell_{T=1}^{\text{sg}} + m_{\text{carry}} > 0\big], \qquad c_{\text{prog}} = \mathbb{1}\big[\ell_{T=3} - \ell_{T=2}^{\text{sg}} + m_{\text{prog}} > 0\big]$$
       $$\alpha_{\text{eff}} = 1.0 + \lambda_{\text{margin}}\,c_{\text{margin}} + \lambda_{\text{prog}}\,c_{\text{prog}}$$
       *(Because $\ell_{T=1}^{\text{sg}}$ and $\ell_{T=2}^{\text{sg}}$ are stop-gradient baselines, the exact gradient of $\mathcal{L}_{\text{CE}} + \lambda_{\text{margin}}\operatorname{ReLU}(\ell_T - \ell_{T=1}^{\text{sg}} + m_{\text{carry}}) + \lambda_{\text{prog}}\operatorname{ReLU}(\ell_{T=3} - \ell_{T=2}^{\text{sg}} + m_{\text{prog}})$ with respect to $h_T$ is simply $\alpha_{\text{eff}} \cdot \nabla_{h_T}\ell_T$! Note: for full differentiable `T=2` progressive margin where `T=2` also receives CE gradient, run `T=2` microsteps and `T=3` microsteps interleaved in the same `grad_accum=4` batch, e.g., 1× `T=2` + 3× `T=3`, so `T=2` never degrades while `T=3` strictly beats `T=2`!)*
     - Accumulate exact FP32 upstream gradient $G_h = \frac{\partial \mathcal{L}}{\partial h_T} \in \mathbb{R}^{N \times 2048}$ (`200 MiB` at $N=24{,}576$) directly into a preallocated buffer via `F.linear(d_logits.to(w_head.dtype), w_head.t())`.
  3. **Pre-Backward Eviction:** Explicitly `del logits_s, logits_t, d_logits, h_t1, h_t2` and call `torch.cuda.empty_cache()` **before** invoking `h_T.backward(G_h.to(h_T.dtype))`! This guarantees the `lm_head` chunk workspace never overlaps with trunk recomputation peak VRAM.

### 2.4 Decoupled Optimizer Groups & Per-Group Gradient Clipping

Port [model.py:984-1092](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/refs/loopedqwen-next/src/looped_qwen_next/model.py:984-1092) into `src/qwen4_looped_pi/training_sft.py` and `training_rlvr.py`:

| Param Group | Parameters | Phase A LR (`base=1.5e-4`) | Stage 1B Pi Warmup LR | Stage 2 RLVR LR (`T=3`) | Weight Decay | Clip Norm (Own Group) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`g_state_base`** | `entry.g_state_base` | **`2.4e-3`** (`16× base`) | `0` (frozen) or `1.5e-4` | **`3.0e-5`** (`3×` loop base) | `0.0` | `1.0` |
| **`g_mix_base`** | `entry.g_mix_base` | `1.5e-4` (`1× base`) | `0` or `3.0e-5` | `1.0e-5` | `0.0` | `1.0` |
| **`mixer_gamma`** | `mixers.*.gamma` | `7.5e-5` (`base / √4`) | `0` or `1.5e-5` | `5.0e-6` | `0.0` | `1.0` |
| **`pass_rem_dk_norm`** | `*_pass`, `*_rem`, `delta_kappa*`, `norm*` | `6.0e-5` (`0.4× base`) | `0` or `1.5e-5` | `4.0e-6` | `0.0` | `1.0` |
| **`bridge_2d`** | `entry_a/b`, `mix_a/b` | `1.5e-4` (`1× base`) | `0` or `3.0e-5` | `1.0e-5` | `0.01` | `1.0` |
| **`pi_qsa_lora`** | `pi_qsa.{15,19,23,27,31}.{q,k,v,o}` | **Frozen (`0`)** | **`1.2e-4`** | **`4.0e-5`** (cosine → `1.5e-5`) | `0.01` | `1.0` |

*Why `16×` (`2.4e-3`) on `g_state_base` in Phase A:* At `60` Phase A steps (`grad_accum=4`, `5` warmup + cosine decay), `g_state_base` travels `~0.04–0.09` (`mean |tanh(g_state)| ≈ 4%–8%`), landing squarely inside Jason's empirically verified open-channel sweet spot (`3.55%` on Qwen4-35B, `9.1%` on Qwen3.8-27B) without overshoot. Per-group clipping (`clip_grad_norm_(gate_group, 1.0)` separate from `bridge_2d` and `pi_qsa_lora`) eliminates 2D matrix gradient throttling of 1D gates.

### 2.5 Exact `vllm_qwen4_loop` Port Checklist (`qwen4_loop_pi_v2` Profile Schema)

Changes needed in [vllm_qwen4_loop/layers.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/layers.py) and [vllm_qwen4_loop/model.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/model.py):
1. **Remove `C` selector** from `HCWorkspaceEntry` and `HCCrossPassMixer`; update `s_hat` to `mul_ref_rms` (`ns * rms_per_stream(ref_af)`).
2. **Switch mixer input from `layer_tap` to `core_exit`:** Store only `prev_exit` (L27 output of pass `p-1`) and feed `prev_exit` into mixers at `{15, 19, 23, 27}` with `mixer_rank = 128` (eliminates `prev_taps` dict allocation inside CUDA-Graph captured decode!).
3. **Zero-LoRA fast path (`strip_zero_loras`):** When `loop_lora_rank == 0` (v4.2 Phase A & Joint), skip wrapping Core/Coda linear projections in `SlicedLoRALinear` altogether — only wrap the 5 Pi QSA layers (`{15,19,23,27,31}` if `pi_adapter` is loaded). Saves ~`8–12%` decode latency at `T=3`.
4. **Support `pi_pass_mode` (`"final_pass_only"` vs `"all_passes"`):** In `LoopedQwen4MoeModel`, `new_core_visit` already constructs per-pass virtual layer views `v` for pass `p = 1..T`. Attaching Pi QSA LoRAs only to pass `p == depth` (plus Coda `L31`) is a 2-line condition (`if pi_pass_mode == "all_passes" or p == depth`).
5. **Control `d=1` (`anchor_only`) & `LoopCD-Hidden` (`per_stream`, `outlier_rms_thresh=8.0`, tool-call span guard):** Controlled via `profile.json` fields (`anchor_only`, `loop_cd_omega`, `loop_cd_ref`, `loop_cd_mode="per_stream"`, `loop_cd_guard_tool_calls=True`) with zero GPU→CPU `.item()` host syncs so vLLM `FULL_DECODE_ONLY` CUDA graphs remain 100% intact.

---

## 3. v4.2-Pi Innovations for Multi-Turn Pi Coding Agents on DeepSWE-113 (`effort=off`)

### 3.1 Innovation A — Killing the `txt_turns=0` Silent Bash-Loop Trap

#### Quantitative Root Cause (Verified Across All 5 `ext8` Runs)

| Run (`ext8`, `effort=off` except row 2) | Solves | Total Non-Final Text Turns | `dbt-databricks` (`txt` / `edits` / `patch`) | `numbat` (`txt` / `edits` / `patch`) | `aiscript` (`txt` / `edits` / `dupB`) | `caporal` (`txt` / `edits` / `dupB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase1_baseline_ext8_off` (stock `T=1`) | `3/8` | **`102`** | `29` / `9` / `15.0 KB` | `26` / `7` / `2.7 KB` | `17` / `0` / `0` | `0` / `0` / `0` (1 turn) |
| `phase1_baseline_ext8_high` (stock `high`) | `4/8` | `63` (+`105` `<think>`) | `8` / `8` / `5.0 KB` | `9` / `13` / `13.3 KB` | **`8` / `6` / `0` (SOLVED)** | `18` / `6` / `0` (`5.0 KB`) |
| `stage1_eval_ext8_lp_t2` (after v1 SFT) | `3/8` | **`13`** (`-87%`!) | `1` / `3` / `2.9 KB` | `6` / `5` / `3.0 KB` | `4` / `2` / `0` | **`0` / `0` / `49`** |
| `rlvr/eval_ext8_lp_0003` (v1 + `out_pen`) | `3/8` | **`12`** (`-88%`!) | **`0` / `0` / `0 B`** (`dupB=31`) | **`0` / `0` / `0 B`** | **`0` / `0` / `3`** | **`0` / `0` / `24`** |
| `rlvr_p2b/eval_ext8_lp_0003` (GSPO, no `out_pen`) | `3/8` | `33` (partial recovery) | `8` / `11` / `8.9 KB` (`10/11 F2P`) | `10` / `13` / `8.3 KB` | **`0` / `0` / `10`** | **`0` / `0` / `0`** (`12.9k` tok!) |

**Exact causal mechanism:**
1. Stock Qwen4-35B at `effort=off` naturally uses **brief 1–2 sentence visible text before tool calls** as externalized working memory (`102` non-final text turns across `ext8`). When it has neither `<think>` nor visible planning text (`txt=0`), it suffers **0% edit rate across every single silent episode on `aiscript`, `caporal`, `dbt-databricks`, and `numbat`**.
2. In our Stage 1 SFT pipeline ([collect_sft_demos.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/scripts/collect_sft_demos.py)), we collected `31` `effort=high` trajectories (where the model planned inside `<think>`, `mean 15,059 chars/episode`, and therefore left visible `content` empty on `76.5%` of tool turns) and **stripped `<think>` completely without replacing it**. Supervised fine-tuning on `511/668` blank tool turns directly taught the policy to emit zero-text tool calls!

#### Concrete 3-Part Fix (0 CU Data Pipeline + Pi Warmup Loss + RLVR Anti-Silence Shaping)
1. **Zero-CU Concise-Plan Corpus Synthesis (`scripts/build_v42_concise_plan_corpus.py`, 0 CU):**
   - Harvest ALL **`106` verified solved `train_pool` episodes across `44` unique tasks** already on disk (`31` `effort=high` from `stage1_demo_collection` + `56` from `results/rlvr` + `19` from `results/rlvr_p2b`, plus `~8–10` more once `block_0004` finishes → **`~47–50` unique solved tasks, `~115` episodes, `~1.7M` trajectory tokens**, strictly `train_pool`-only with `5` held-out `dev` tasks!).
   - For the `31` `effort=high` trajectories, whenever a non-final tool-calling turn has `content == ""` and non-empty `reasoning`, extract a **concise 1–2 sentence visible plan (`20–65 tokens`)** directly from the terminal conclusion of its own `<think>` trace (e.g., *"The failure stems from backtick quoting in `format_add_column_list`; I'll read `column.py` lines 40–90 to inspect how column names are escaped."* — deterministic rule/extractive filter + optional local/offline summarizer, preserving exact tool calls byte-for-byte!).
   - For the `75` solved `effort=off` RLVR trajectories (`results/rlvr` + `results/rlvr_p2b`), **keep only episodes with `nonfinal_txt_ratio >= 0.30` and `dup_bash_ratio <= 0.15`** (or synthesize concise 1-sentence plans from the subsequent tool call + prior observation on blank turns), ensuring **≥80% of non-final tool turns in the training corpus contain concise 1–2 sentence visible plans (`20–65 tokens`)** and **0% are silent bash loops**.
2. **Stage 1B Concise-Plan Token Weighting:**
   - During Pi QSA LoRA warmup (`Stage 1B`), weight visible pre-tool planning text tokens at **`w_plan = 1.5`**, edit/write tool call tokens at **`w_edit = 1.5`**, and bash/read tool call tokens at `1.0`. This explicitly restores stock Qwen4's concise planning reflex while teaching Pi's exact 4-tool edit discipline.
3. **Stage 2 RLVR Anti-Silence & Anti-Spinning Shaping (`training_rlvr.py`):**
   - Keep `out_pen = 0.0` (never penalize concise planning tokens!).
   - Replace length penalty with **behavioral progress shaping** (bounded strictly inside `[-0.12, +0.08]` so binary verifier reward `R ∈ {0, 1}` always dominates):
     $$r_i = R_i + 0.05\,\mathbb{1}[\text{patch\_bytes}_i > 0 \land \text{edits}_i \ge 1] - 0.06\,\mathbb{1}[\text{nf\_txt\_ratio}_i < 0.20 \land \text{edits}_i = 0] - 0.06\,\min(1, 3 \cdot \text{dup\_bash\_ratio}_i)$$
   - Even in a `0/4` failed group where some rollouts plan+edit (`r = +0.05`) and others spin silently (`r = -0.12`), GSPO gets clean non-zero within-group contrast driving the policy away from silent loops! (Guard: weight shaping-only `0/4` groups at `0.25×` of mixed solve groups so verifier solves always dominate the gradient.)

### 3.2 Innovation B — First-Ever `T=3` Depth-Contrastive On-Policy GSPO RLVR

Jason Titus only ran SFT on Qwen4-35B-A3B; he never combined Open-Channel v4.1 with live containerized multi-turn coding RLVR. Combining `T=3` Open-Channel v4.2 with Pi QSA LoRA under GSPO RLVR introduces three subtle failure modes we must solve by design:

1. **Architectural Composition (`pi_pass_mode = "final_pass_only"` vs `"all_passes"`):**
   - Currently ([model.py:393-396](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/model.py:393-396)), Pi QSA LoRA (`L15,19,23,27,31`, `r=32`, `3.44M` params) runs on **every pass `p = 1..T`**. That creates two problems at `T=3`:
     1. Pass 1 becomes differentiable from `L15` onward, adding **`+13` gradient checkpoints (`+3.25 to +6.5 GiB` VRAM at `S=16k–32k`)** and `+22%` backward compute.
     2. Pass 1 mutates away from stock Qwen4-35B `T=1`, breaking clean attribution between `L0` (loop) and `P0` (Pi) and shifting the `d=1` anchor distribution seen by the v4.2 Open-Channel entry bridge!
   - **v4.2-Pi Design Choice: `pi_pass_mode = "final_pass_only"`** (apply Pi QSA LoRA on Core QSA `L15,19,23,27` **only on the final core pass `p == T`** plus Coda `L31`):
     - Passes `1 .. T-1` execute **pure frozen Qwen4-35B + v4.2 Open-Channel Bridge** (`Pass 1` stays 100% `torch.no_grad()`!).
     - At `T=3`, Pass 1 produces the exact stock Qwen4 representation, Passes 2–3 perform pure recurrent latent refinement through the v4.2 Open-Channel bridge, and the final pass (`p=3` + Coda `L31`) applies the Pi coding-agent policy adapter to translate refined latent state into concise plans and exact Pi tool calls!
     - **Triple win:** (i) saves **`13` activation checkpoints (`3.25–6.5 GiB` VRAM)** at `T=3`, (ii) reduces backward FLOPs by `~22%`, and (iii) preserves bit-exact `T=1` stock invariance on Pass 1 so the v4.2 Open-Channel entry bridge never sees anchor drift during RLVR!
     - *(Note: For the Phase 4 `P0` (`T=1`, Pi-only) ablation arm, `p == T == 1` naturally applies Pi QSA LoRA on the single pass — exact apples-to-apples symmetry!)*

2. **Preventing Gate Collapse During RLVR via Free-Coda Depth-Contrastive Regularization:**
   - Standard RLVR (`GSPO`) optimizes only $\log \pi_\theta(y \mid x; T=3)$. Without an explicit depth signal, the fast-moving Pi LoRA (`lr = 4e-5`) can absorb policy improvements while noisy RL gradients shrink or drift the v4.2 Open-Channel gates (`lr = 3e-5` on `g_state_base`, `1e-5` on bridge 2D).
   - **Zero-Extra-Core-Pass Depth-Contrastive GSPO Objective:**
     During each `T=3` sequence replay in `training_rlvr.py`, the forward pass **already produces** Pass 1 exit `s_1` and Pass 2 exit `s_2` on the way to Pass 3 exit `s_3`! Running Coda (`L28..39`, 12 layers) under `torch.no_grad()` on `s_2.detach()` costs `<15%` extra forward time and **`0 bytes`** of extra activation checkpoints, yielding exact per-token baseline NLLs $\ell_{T=2}^{\text{sg}}(y_t)$ on the exact same trajectory.
     For each rollout $i$ with GSPO sequence advantage $A_i$:
     $$\mathcal{L}_{\text{v4.2-RLVR}} = \mathcal{L}_{\text{GSPO}}(\theta; T=3) + \lambda_{\text{prog,RL}} \cdot \mathbb{1}[A_i > 0] \cdot \operatorname{ReLU}\!\Big(\bar{\ell}_{T=3}(y_i) - \bar{\ell}_{T=2}^{\text{sg}}(y_i) + m_{\text{prog,RL}}\Big) + \lambda_{\text{KL,RL}} \cdot \operatorname{KL}\!\big(\pi_{\text{Stage1B}, T=3} \,\|\, \pi_{\theta, T=3}\big)$$
     with $\lambda_{\text{prog,RL}} = 0.25$, $m_{\text{prog,RL}} = 0.002\text{ nats}$, $\lambda_{\text{KL,RL}} = 0.02$.
     - **Effect:** On every winning rollout ($A_i > 0$, verified solve!), the Open-Channel `T=3` bridge is explicitly rewarded for predicting the winning plan/edit tokens *strictly better than Pass 2 (`T=2`)*, while losing rollouts ($A_i < 0$) push the `T=3` policy away from failed actions via standard clipped GSPO (`clip = [0.8, 1.2]`, seq-level geometric mean ratio).

3. **Zero-Server-Thrash `T=3` Rollout Cadence + Mixed-Depth Generalization Check:**
   - Keep `vllm_qwen4_loop` serving **`T=3` continuously** during all 8 groups of each RLVR block (zero mid-block vLLM restarts!).
   - In the trainer update step (`training_rlvr.py`), optionally replay 1 out of every 4 winning trajectories at `T=2` (with `lam_margin` against `T=1`) so `T=2` stays sharp alongside `T=3` without needing extra `T=2` rollout CU.

### 3.3 Innovation C — Exact VRAM & Wall-Time Feasibility on 1× Colab A100-80GB (`T=3`, `S = 16k–24k–32k`)

#### Empirical Anchor Points (Measured Directly on Our Colab A100-80GB)
From [results/rlvr_p2b/iterations_history.json](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/results/rlvr_p2b/iterations_history.json):
- **Static post-Prelude-unload footprint (`L12..39` FP8 experts + BF16 dense + `lm_head` + adapters + AdamW states):** `26,174,091,776 bytes` = **`24.38 GiB`** (exact!).
- **Measured `v1` `T=2` RLVR peak** (with Neon's chunked QSA `q_chunk=512`, `fla` fused GDN, `head_chunk=128`, WITHOUT detached pre-backward eviction):
  - Update 2 (`max_ctx = 28k`): **`49.99 GiB`** (`53.68 GB`).
  - Update 3 (`max_ctx = 40k`, 41 differentiable layer visits): **`66.85 GiB`** (`71.78 GB` allocated, `67.97 GiB` reserved).

#### Exact Byte-Level VRAM Model at `T=3`
- **Per-visit gradient checkpoint input:** `[1, S, 8192]` BF16 = `16,384 bytes/tok` (`16 KiB/tok`):
  - `S = 8,192`: `128 MiB/visit` | `S = 16,384`: `256 MiB/visit` | `S = 20,480`: `320 MiB/visit` | `S = 24,576`: `384 MiB/visit` | `S = 32,768`: `512 MiB/visit`.
- **Differentiable layer visits (`Core = 16L`, `Coda = 12L`):**
  - **Phase A (`T=3`, zero-LoRA):** Pass 1 `no_grad` (`0`) + Pass 2 (`16`) + Pass 3 (`16`) + Coda (`12`) = **`44` visits**!
  - **Stage 1B / Stage 2 RLVR (`T=3`, `pi_pass_mode="final_pass_only"`):** Pass 1 `no_grad` (`0`) + Pass 2 (`16`) + Pass 3 (`16`) + Coda (`12`) = **`44` visits**!
  - **Stage 2 RLVR (`T=3`, `pi_pass_mode="all_passes"`):** Pass 1 from `L15..27` (`13`) + Pass 2 (`16`) + Pass 3 (`16`) + Coda (`12`) = **`57` visits**.
- **Two Exact VRAM Savings Ported in v4.2-Pi:**
  1. **`mixer_source = "core_exit"`:** Eliminates saving `previous_taps[15,19,23,27]` across passes → saves `4 × [1, S, 8192]` BF16 = **`1.0 GiB` at `16k`**, **`1.5 GiB` at `24k`**, **`2.0 GiB` at `32k`**.
  2. **Detached chunked-head (`C = 256`) + pre-backward eviction:** Peak logits = `256 × 248,320 × 4 B = 254 MiB` (evicted before trunk backward!). Retained `grad_h` = `[S, 2048]` FP32 = only `128 MiB` at `16k` / `192 MiB` at `24k`. Frees **`~1.5–2.5 GiB`** of peak overlap vs naive chunked autograd.
- **Single-layer recomputation transient peak (with Neon chunked QSA `q_chunk=512` + `fla` GDN + FP8 MoE dequant buffer):**
  - Empirically scales as `~3.2 GiB + 0.25 GiB × (S / 1024)` (`~7.2 GiB` at `16k`, `~9.2 GiB` at `24k`, `~11.2 GiB` at `32k`).

#### Complete A100-80GB Training VRAM Budget Table (`79.25 GiB` Usable)

| Mode & Sequence Length `S` | Static Post-Unload | Layer Checkpoints | Entry + Anchor + `grad_h` | Transient Peak (1 Layer + Allocator Frag) | **Estimated Peak Allocated** | **Headroom on 80GB A100** | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase A `T=3` (`S=8,192`, packed)** | `24.4 GiB` | `44 × 0.125 = 5.5 GiB` | `0.6 GiB` | `5.8 GiB` | **`36.3 GiB`** | **`+42.9 GiB`** | Trivial (can even pack `16k`!) |
| **Phase A `T=3` (`S=16,384`)** | `24.4 GiB` | `44 × 0.250 = 11.0 GiB` | `1.1 GiB` | `7.8 GiB` | **`44.3 GiB`** | **`+34.9 GiB`** | Rock solid |
| **RLVR `T=3` `final_pass_only` (`S=16,384`)** | `24.5 GiB` | `44 × 0.250 = 11.0 GiB` | `1.2 GiB` | `7.8 GiB` | **`44.5 GiB`** | **`+34.7 GiB`** | Rock solid |
| **RLVR `T=3` `final_pass_only` (`S=24,576`)** | `24.5 GiB` | `44 × 0.375 = 16.5 GiB` | `1.8 GiB` | `9.8 GiB` | **`52.6 GiB`** | **`+26.6 GiB`** | Very safe (target RLVR cap!) |
| **RLVR `T=3` `final_pass_only` (`S=32,768`)** | `24.5 GiB` | `44 × 0.500 = 22.0 GiB` | `2.4 GiB` | `12.0 GiB` | **`60.9 GiB`** | **`+18.3 GiB`** | Safe (even `36k` fits!) |
| **RLVR `T=3` `all_passes` (`S=24,576`)** | `24.5 GiB` | `57 × 0.375 = 21.4 GiB` | `1.8 GiB` | `9.8 GiB` | **`57.5 GiB`** | **`+21.7 GiB`** | Safe |
| **RLVR `T=3` `all_passes` (`S=32,768`)** | `24.5 GiB` | `57 × 0.500 = 28.5 GiB` | `2.4 GiB` | `12.0 GiB` | **`67.4 GiB`** | **`+11.8 GiB`** | Fits, tighter at `>36k` |

**Training cap rule:** With `pi_pass_mode = "final_pass_only"`, `T=3` RLVR fits up to **`S = 32,768`** at **`~60.9 GiB`** — **`6 GiB` LESS VRAM than our current `v1` `T=2` Update 3 (`66.85 GiB`)**! Setting `max_train_ctx = 28,672` (matching `rlvr_p2b` Update 2's sweet spot, with automatic anchor-trimming of long chains >`28k`) guarantees **`~56.7 GiB`** peak and **zero OOM risk**.

#### vLLM Serving VRAM & Latency at `T=3` on 1× A100-80GB (`max_model_len = 65536`)
- **Physical weights:** `~36.5 GiB` FP8 base (100% shared across passes via `new_core_visit`) + `0.03 GiB` v4.2-Pi adapters (`15.6M` params).
- **Virtual layers:** `T=1` = `40` (`10` QSA, `30` GDN) → `T=2` = `56` (`14` QSA, `42` GDN) → **`T=3` = `72` (`18` QSA, `54` GDN)**.
- **KV cache footprint (BF16 KV + BF16 indexer, `2` KV heads × `256` head dim + `1 × 128` indexer):** `18 × 2.3 KiB = 41.4 KiB/tok` → `2.65 GiB` per full `64k` sequence. With `gpu_memory_utilization = 0.92` (`73.6 GiB`), `~32 GiB` remains for KV cache → **`~790,000` cached tokens (`12×` full `64k` sequences concurrently)**!
- **Decode speed impact:** Virtual layer count rises `72 / 56 = 1.286×` (`+28.6%`), partially offset by removing `630` Core+Coda `SlicedLoRALinear` wrappers (`-8% to -12%`), yielding a net **`~15–20%` per-token latency delta** vs `v1` `T=2` — negligible compared to Podman test execution time, and completely dominated by shorter episodes when silent 64-turn bash loops are eliminated!

---

## 4. Retrain Fresh Phase A vs Warm-Start + Exact ~450 CU Budgeted Plan & Go/No-Go Gates

### 4.1 Why Fresh Zero-LoRA Phase A Strictly Dominates Warm-Starting `v1`

| Factor | Warm-Start from `v1` (`stage1_v1` / `lp-0003`) | Fresh Zero-LoRA `v4.2-Pi` Phase A |
| :--- | :--- | :--- |
| **Bridge topology compatibility** | Incompatible (`C` selector, `layer_tap`, `mixer_r=64`, `norm_s` bug, `0.087%` closed gates) | Native v4.1/v4.2 (`core_exit`, `mixer_r=128`, `mul_ref_rms`, no `C`, `max_extra=3`) |
| **LoRA shortcut trap** | Carrying `v1`'s `11.32M` Core+Coda LoRA kills gate opening (proven in `OPEN_CHANNEL_V4_GUIDE.md §4` and our step-20→100 regression `+0.00037 → +0.00026`) | **0 active LoRAs** in Phase A: 100% of gradient opens `g_state` and `mixer.gamma` cleanly |
| **Silent-turn prior** | `v1` weights already encode `76.5%` blank tool calls (`ext8` dropped `102 → 13` text turns) | Fresh base preserves stock `102` text-turn reflex; Stage 1B trains on ≥80% concise-plan corpus |
| **CU cost** | Still must retrain bridge + undo silent prior (`~20–25 CU` + higher failure risk) | **`25 CU` total** (reusing `106` solved on-disk `train_pool` trajectories at **0 CU**!) |

**Decision:** **100% Fresh Zero-LoRA Phase A.** Do NOT carry over any `v1` bridge or Core+Coda LoRA weights.

### 4.2 Exact Master CU Budget (`~450 CU` Spendable Above `133.05 CU` Floor)

> **Empirical rate calibration from our Colab A100-80GB runs:**
> - Active A100-80GB burn rate: **`~11.8–13.5 CU/hour`** (`~0.0035 CU/s`).
> - `ext8` eval (`8` tasks, 3 workers): `2.2–3.3 CU` (`~15 min`) → `ext24` eval (`24` tasks): `~8.5–10.0 CU` (`~45 min`).
> - Stage 1 SFT (`60` steps, `grad_accum=4`, `pack_len=8192`, `T=2/3` with Prelude unload + detached chunked-head): `~1.6–1.9 hr` → **`~20–23 CU`**.
> - Stage 2 RLVR update (`8` groups × `4` rollouts at `T=3` + 1 GSPO GPU update + `ext8` gate): `~2.6–2.9 hr` → **`~33–36 CU/update`**.
> - DeepSWE-113 single arm (`113` tasks, 3 workers, `effort=off`): `~0.52–0.55 CU/task` → **`~59–63 CU/arm`** (`~120–125 CU` for paired `B0` vs `LP-v42`).

| Stage | Exact Scope & Key Hyperparameters | Expected Wall Time | Budgeted CU | Cumulative CU | Mandatory Go / No-Go Gate |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **0. Prep & Corpus (Local CPU)** | Wait for `task-1148` Update 4 to complete, **PAUSE `task-1148`**; implement v4.2-Pi modules + `head_optim.py` + `vllm_qwen4_loop` v2 + unit/parity tests; synthesize concise-plan corpus from **`~115` solved on-disk `train_pool` episodes (`~47–50` unique tasks, `5` dev held out)**. | ~2–3 hr CPU | **`0.0 CU`** | `0.0 CU` | Unit tests pass: exact zero-init `T=3 == T=1` (`max_abs_diff < 1e-5`); detached chunked-head matches exact autograd `< 1e-4`; corpus has **`>= 80%`** non-final concise plans (`20–65 tok`) and **`0`** leaks into `ext24`/`DeepSWE-113`. |
| **1A. Fresh v4.2-Pi Phase A (Zero-LoRA Gate Opening)** | **0 LoRAs**; `12.15M` bridge only (`core_exit`, `r=128`, `mul_ref_rms`, no `C`). **`60` steps**, `grad_accum=4`, `pack_len=8192` (**`1.97M` tokens**), `75% T=3 / 25% T=2`, `g_state_base LR = 2.4e-3`, `base_lr = 1.5e-4`, per-group clip `1.0`, `anchor_dropout = 0.12`, `lam_margin = 0.6` (`m=0.005`), `lam_prog = 0.6` (`m=0.003`), inline `lam_kl = 0.12`, `lam_stop = 0.15`. Includes Boundary-12 anchor caching & eval at steps `20, 40, 60`. | ~1.8–2.0 hr | **`25.0 CU`** | `25.0 CU` | **HARD GATE 1A (held-out 5 dev tasks):**<br>• `mean \|tanh(g_state_base)\| >= 0.030` (`>= 3.0%`, `35×` higher than v1!)<br>• `carry_gain_t3 = nll(d=1) - nll(T=3) >= +0.0060 nats` (target `+0.008–0.015`)<br>• `prog_gain_t3 = nll(T=2) - nll(T=3) >= +0.0010 nats`<br>• `d=1` control matches stock `T=1` to `< 1e-5`.<br>*If `< 0.004 nats`: run 20 extra Phase A steps (`+8 CU`) at `g_state_base LR = 3.5e-3` before unlocking Pi.* |
| **1A-Gate. Zero-LoRA Live Agent Probe** | Serve best Phase A ckpt (`Step 40` or `Step 60`, **0 LoRAs!**) on `ext8` at **`T=3` (`ω=0`)** + **`T=3 + LoopCD (ω=0.20, tool-guarded)`** (`2 × 8` tasks). | ~35 min | **`8.0 CU`** | `33.0 CU` | **HARD GATE 1A-LIVE:**<br>• `T=3` solves **`>= 4/8`** on `ext8` (beating stock `3/8` with **0 LoRAs**!)<br>• **Zero** `txt=0` silent bash loops (`nonfinal_txt >= 50` across `ext8`)<br>• Confirm whether `LoopCD ω=0.20` helps or stays neutral (`keep ω` only if `>=` baseline). |
| **1B. Concise-Plan Pi QSA Warmup + `ext8` Gate** | Attach Pi QSA LoRA (`L15,19,23,27,31`, `r=32`, `3.44M` params, **`pi_pass_mode="final_pass_only"`**). **Freeze v4.2 Open-Channel bridge** (or `10×` lower LR `1.5e-5` with `lam_prog=0.4`). Train **`35` steps** (`grad_accum=2`, `pack_len=12288`) on concise-plan Pi trajectories (`w_plan=1.5, w_edit=1.5`) + inline `lam_kl=0.10` vs Stage 1A `T=3`. Run `ext8` eval (`T=3`). | ~1.1 hr | **`16.0 CU`** | `49.0 CU` | **HARD GATE 1B:**<br>• Held-out `carry_gain_t3` retains **`>= 85%`** of Gate 1A (`>= +0.005 nats`)<br>• `ext8` (`T=3`): solves **`>= 4/8`** (target `5/8`), **`0`** silent bash loops, `mean edits >= 4`, `dup_bash <= 10%`.<br>*If Pi warmup degrades `ext8` below Gate 1A zero-LoRA: start RLVR directly from Stage 1A + zero-init Pi QSA LoRA!* |
| **2. `T=3` Depth-Contrastive GSPO RLVR (4 Updates + `ext24` Gate)** | **`4` full RLVR updates** (`8` groups × `4` rollouts/update at **`T=3`**, `max_train_ctx=28,672`, detached chunked-head + `final_pass_only` Pi + `L_v4.2-RLVR` with `lam_prog_RL=0.25`, `lam_kl_RL=0.02`, `out_pen=0.0`, anti-silence/anti-dup shaping, decoupled LRs: `pi=4e-5`, `g_state_base=3e-5`, `bridge=1e-5`). Run `ext8` after Updates 1, 2, 3 (`~10 CU`) and **`ext24` mid-gate after Update 4 (`~10 CU`)**. | ~12.5 hr | **`155.0 CU`** | `204.0 CU` | **HARD GATE 2 (`ext24` after Update 4):**<br>• `ext24` solves beat stock `B0` (`T=1`, `effort=off`) by **`>= +4 tasks` (`>= +16.7 pp`)**<br>• Held-out `carry_gain_t3 >= +0.005 nats` & `prog_gain_t3 > 0`<br>• Silent 0-edit bash loops **`<= 1/24`**.<br>*Decision branch:* If Update 4 is still sharply climbing (`+2` solves over Update 2) and reserve allows, invest **`+34 CU`** from reserve for Update 5; otherwise lock best checkpoint (`lp-v42-best`) for Phases 4–5! |
| **3. Phase 4 — 5-Arm Controlled Ablations (`ext24` + `LoopCD` Sweep)** | Paired evaluation on **`ext24`** across **5 scientific arms** (~`10 CU`/arm, reusing `B0` if unchanged → `4–5` fresh runs = `~45 CU`) + `LoopCD` / `T=2 vs T=3` sweep on `ext8`/`ext24` (`~15 CU`):<br>1. **`B0`**: Stock `Qwen4-35B` `T=1` (`effort=off`)<br>2. **`P0`**: `LP-v42` with loop disabled (`T=1`, Pi QSA only)<br>3. **`L0`**: Stage 1A **Zero-LoRA** Open-Channel v4.2 (`T=3`, no Pi)<br>4. **`LP-d1`**: Full `LP-v42` with **`d=1` (`anchor_only=True`)** control (exact causality proof!)<br>5. **`LP-v42`**: Full `LP-v42` at **`T=3`** (+ best `LoopCD` `ω` if Gate 1A/2 validated it). | ~4.8 hr | **`60.0 CU`** | `264.0 CU` | **SCIENTIFIC PROOF GATE:**<br>• `LP-v42 (T=3) > LP-d1 (anchor_only)` — proves live coding gains come from **multi-pass open-channel state carry**, not static weights.<br>• `L0 (zero-LoRA T=3) > B0 (T=1)` — replicates Jason's zero-LoRA gain on live agentic SWE.<br>• `LP-v42 (T=3) > max(P0, L0)` — proves super-additive synergy of Open-Channel Loop + Pi RLVR. |
| **4. Phase 5 — Full Paired DeepSWE-113 Evaluation** | Full official **113-task paired DeepSWE-113** benchmark (`effort=off`, identical seeds/budgets/verifiers):<br>• Arm 1: Stock `Qwen4-35B-A3B` (`T=1`, `effort=off`) — `~60 CU`<br>• Arm 2: **`LP-v42-best`** (`T=3`, `effort=off`, optional `LoopCD`) — `~65 CU`. | ~9.5 hr | **`125.0 CU`** | **`389.0 CU`** | **FINAL DELIVERABLE:** Paired McNemar significance test on all 113 official DeepSWE tasks + per-language & token-efficiency breakdown + exact carry/depth causality from Phase 4. |
| **5. Protected Reserve / Optional RLVR Update 5** | Strictly above `133.05 CU` hard floor. Available for: (a) optional 5th `T=3` RLVR update (`34 CU`) if Gate 2 is still climbing steeply, OR (b) `L0` Zero-LoRA DeepSWE-113 arm (`~60 CU` partial/full) OR (c) retry buffer for transient Colab preemptions. | — | **`61.0 CU`** | **`450.0 CU`** | Hard balance floor `>= 133.05 CU` **never violated**. |

### 4.3 Concrete Failure Modes & Fast Fallback Triggers
1. **If Stage 1A Step 40 has `carry_gain_t3 >= +0.006 nats` AND `mean |tanh(g_state)|` plateaus before Step 60:** Stop Phase A early at Step 40 (matching Jason's exact Qwen4-35B `ckpt_best = Step 40`!) and save `~7 CU`.
2. **If `pi_pass_mode = "final_pass_only"` underperforms `"all_passes"` at Gate 1B (unlikely, since `L15..31` on the final pass already has `3.44M` rank-32 capacity):** Switching to `"all_passes"` is a 1-flag config change and still fits A100-80GB at `S = 24,576` (`57.5 GiB`, `+21.7 GiB` headroom) and `S = 32,768` (`67.4 GiB`).
3. **If Stage 1B Pi warmup suppresses `ext8` below Stage 1A Zero-LoRA:** Do NOT push forward with a degraded SFT LoRA — immediately initialize Stage 2 RLVR from **Stage 1A Zero-LoRA + fresh zero-initialized Pi QSA LoRA**, letting on-policy GSPO learn Pi adaptation directly without SFT drift.
4. **If `T=3` RLVR ever shows `carry_gain_t3` dropping below `+0.004 nats`:** Freeze the v4.2 Open-Channel bridge (`loop_lr = 0`) for the remaining RLVR updates and optimize Pi QSA LoRA alone on top of the locked Open-Channel `T=3` workspace (strictly guaranteeing carry preservation while saving `~5%` backward time).

---

## 5. Exact File-by-File Implementation Map (For Next Implementation Sprint)

When the orchestrator authorizes implementation (after pausing `task-1148` post-Update 4), modify only these files:
1. [src/qwen4_looped_pi/config.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/config.py): Add `schema_version = "qwen4_loop_pi_v2"`, `mixer_rank = 128`, `mixer_source = "core_exit"`, `s_hat_mode = "mul_ref_rms"`, `max_extra_passes = 3`, `loop_lora_rank = 0` (Phase A default), `pi_pass_mode = "final_pass_only"`, `anchor_dropout = 0.12`.
2. [src/qwen4_looped_pi/loop_modules.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/loop_modules.py): Implement `HCWorkspaceEntryV42`, `HCCrossPassMixerV42`, `outlier_guarded_loopcd_hidden_per_stream` (no `C` selector, `mul_ref_rms`, `delta_rms_match`, `anchor_dropout`, `force_carry`, `anchor_only`).
3. `src/qwen4_looped_pi/head_optim.py` *(new)*: PyTorch port of `DetachedProgressiveHeadLoss` (`chunk=256`, top-64 + tail KL, stop-token Bernoulli KL, Dual Progressive Margins `lam_margin` + `lam_prog`, pre-backward `del` + `empty_cache()`).
4. [src/qwen4_looped_pi/model.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/model.py): Wire `core_exit` tap (removing `previous_taps`), zero-LoRA Phase A mode (`loop_lora_rank == 0`), `pi_pass_mode = "final_pass_only"` (keeping Pass 1 `no_grad`!), `return_intermediate_exits=True` (exposing `s_1.detach()`, `s_2.detach()` for free-Coda `d=1` and `T=2` margin baselines), and decoupled parameter group builder `build_v42_param_groups(...)`.
5. [src/qwen4_looped_pi/training_sft.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_sft.py) & [scripts/colab_stage1_train.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/scripts/colab_stage1_train.py): Implement Stage 1A (zero-LoRA `T=2/3`, 60 steps, `grad_accum=4`, `pack_len=8192`, per-group grad clipping, Dual Progressive Margins, inline `lam_kl=0.12`) and Stage 1B (concise-plan Pi warmup with `w_plan=1.5, w_edit=1.5`).
6. [src/qwen4_looped_pi/training_rlvr.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/src/qwen4_looped_pi/training_rlvr.py), [scripts/colab_stage2_rlvr_update.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/scripts/colab_stage2_rlvr_update.py), & [scripts/run_rlvr_iterations.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/scripts/run_rlvr_iterations.py): Switch default rollout depth to `T=3`, integrate detached chunked-head + free-Coda Depth-Contrastive GSPO (`lam_prog_RL=0.25`), decoupled RLVR gate/Pi LR groups, `out_pen=0.0`, and anti-silence/anti-dup shaping.
7. [vllm_qwen4_loop/layers.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/layers.py) & [vllm_qwen4_loop/model.py](/home/codex/.xdg/share/t3code/scratch/2026-12-04-i-have-a-big-challenge-b3d6ce36/vllm_qwen4_loop/model.py): Mirror `v2` bridge (`core_exit`, `r=128`, no `C`, `mul_ref_rms`, `strip_zero_loras`, `pi_pass_mode`, `anchor_only` `d=1`, tool-call-guarded `LoopCD-Hidden` `per_stream`).
8. `scripts/build_v42_concise_plan_corpus.py` *(new)*: Deterministic 0-CU corpus builder synthesizing concise 1–2 sentence visible plans from all `~115` solved `train_pool` trajectories on disk.
