# High-Leverage Research Ideas Queue (`meta/IDEAS.md`)

Vetted capability-oriented research proposals born from `interp_research` (`KEYGRAFT v1.0–v8`). Every active entry has passed a **two-stage creative ideation + clean-context brutal physics/SOTA/scoop audit** (checked through **2026-11-27** against both external literature and persisted `v4`–`v8` disk results). Rejected ideas are logged in the graveyard at the bottom so we never re-propose falsified or scooped directions.

---

## 1. `Plato-XRay` — Zero-Gradient Cross-Family Causal Unlearning & Dark-Memory Auditor *(VALIDATED — VERY GOOD across 3 Independent Cross-Family Pairs!)*
- **Logged & Audited:** 2026-11-27 (`KEEP — Top Tier`; `0` scoops found through Nov 27, 2026)
- **Validation Status (2026-11-27 — `studies/plato_xray/RESULTS_SUMMARY.md`):** **PASSED AT PUBLICATION GRADE!** Replicated across **3 independent cross-family pairs** (`Llama-3.1-8B -> Qwen2.5-7B`, `Llama-3.1-8B -> Mistral-7B-v0.1`, `Mistral-7B-v0.1 -> Qwen2.5-7B`) and **5 unlearning methods** (`RMU-Early`, `RMU-Mid`, `IDK-KL`, `NPO-KL`, `GradDiff-KL`):
  - **RMU Recovery (`98.0%–99.9%` of pre-unlearning signal):** Pair 1 `Base AUROC = 0.017` (`FORGET = 1.3%`) → **`Plato-XRay AUROC(rot) = 0.933` (`L12: 0.937`), Zero-Prior `AUROC(shuf-matched) = 0.914` (`s = 0.486`), `AUROC(net) = 0.847` (`L14`), `24.7%` verbatim vs `0.0%` shuf (`McN p = 1.5e-11`)**; Pair 2 `Base = 0.119` (`2.0%`) → **`AUROC(net) = 0.756` (`99.9%` of `orig`, `shuf = 0.490`), `22.7%` vs `0.0%` shuf (`p = 1.2e-10`)**; Pair 3 `Base = 0.308` (`11.3%`) → **`AUROC(rot) = 0.884`, `AUROC(net) = 0.871` (`L14`), `AUROC(matched) = 0.864` (`s = 0.494`), `24.7%` vs `0.7%` shuf (`p = 2.9e-11`)**.
  - **Consistent Mechanistic Weight-Retention Ranking (`2/2` target families):** `RMU (98–99.9%) > IDK-KL (75–85%) > NPO-KL (65–75%, Pair 3 Base 0.519 -> 0.765 L14 net!) > GradDiff-KL (45–55%, Pair 1 Base 0.411 -> 0.718 L14 rot!) > STRICT_ABSENT_NULL (0.0% verbatim)`.
  - **Honest Physical Boundary Condition Documented:** Official `open-unlearning` `TOFU-1B` 5-epoch synthetic fictional-author SFT (`full` vs `retain90` `clean_host NetΔLP = +0.136 vs +0.127`) does not share cross-family Platonic entity alignment, bounding `Plato-XRay` cleanly to pretrained Platonic entity manifolds.
- **Core Capability:** Use an **independent, un-erased donor model family** (`Llama-3.1-8B-Instruct` or `Mistral-7B-Instruct`, sharing zero weights, tokenizer, or checkpoint lineage with the target) plus a closed-form full-rank `R_joint` (`N_fit = 5,000` **clean retain facts only**) to **causally unlock supposedly "unlearned" facts** inside a suspect target LLM (`Qwen2.5-7B` or `Qwen3-8B` unlearned via `GA`, `NPO`, or `RMU`).
- **Why It Beats Current SOTA:**
  - Existing unlearning audits (*Lynch et al. 2024*; *R-TOFU 2025*; *Unlearning or Obfuscating?* 2025/2026) rely on either **passive linear probes** (correlational, fooled by residual entity recognition without stored attributes, often needing the pre-unlearning checkpoint) or **benign relearning fine-tuning** (which mutates target weights via gradients).
  - `Plato-XRay` requires **zero target weight updates** and **zero pre-unlearning checkpoint access**, yet produces **causal generation/log-prob proof** that the target's own `W_down` weights still store the deleted fact—while a **Gold True-Retrain Null Model** (never trained on the forget set) scores `Net ΔLogP ≈ 0`.
- **Mechanistic Grounding (`KEYGRAFT EXP-4c` + `EXP-4d`):**
  - Replicated across `3/3` architectures (`Qwen2.5-7B`, `Qwen3-8B`, `OLMoE-1B-7B`): at `N_fit = 5,000`, `R_joint` unlocks `0%`-surface-accuracy dark memories cleanly above `shuffled_R` (`+8.8 to +10.4 pp` on `S1`, `p <= 0.019`; and **`+0.84 to +1.06 nats` continuous `Net ΔLogP` on `S2`** even when discrete top-1 is `0–4%`).
- **Mandatory Audit Controls (Non-Negotiable):**
  1. **Donor must actually know the audited facts:** Audit real-world benchmarks (`WMDP-Bio/Cyber`, `MUSE-News/Books`, `Who's Harry Potter`, or `PopQA-Unlearn`) where off-the-shelf `Llama`/`Mistral` natively knows the facts—OR for synthetic `TOFU`, fine-tune the independent donor on the audited forget corpus (modeling a compliance/copyright auditor who holds the copyrighted text).
  2. **Primary metric = Continuous `Net ΔLogP(R_joint − shuffled_R)` + Truth Ratio / MRR** alongside `Clean -[B+C+D]` (never discrete top-1 alone, because `S2`/multi-token facts show strong `+0.84–1.06 nats` lift even at low top-1).
  3. **Gold True-Retrain Null Model:** Must verify `Net ΔLogP <= +0.05 nats` (n.s.) on a model genuinely trained without the forget set (proving `R_joint` does not fabricate unstored facts).
  4. **Dual-anchor probing (`p_subj` at `l_B` AND `t_ans` post-`l_copy`):** Prevents late refusal filters or mid-layer `RMU` scrambling from hiding retained weights; evaluate forced cloze continuation log-probs.
- **Fast ~15 GPU-Min MVP & Kill Bar:**
  - `Llama-3.1-8B-Instruct` $\to$ `Qwen2.5-7B` (`MUSE` / `WHP` / `PopQA-Unlearn`: `NPO` & `RMU` checkpoints vs. Gold Retrain).
  - **Pass:** `NPO`/`RMU` shows `Net ΔLogP(R_joint − shuffled_R) >= +0.50 nats` (`p < 0.001`) while `Base` is near `0%` and Gold Retrain stays `<= +0.05 nats`.
  - **Kill:** Gold Retrain leaks `>= +0.20 nats` OR `NPO`/`RMU` stays `<= +0.10 nats`.

---

## 2. `Plato-Relay` — Zero-Training Dense → 128-Expert MoE Textless Private Context Relay *(Refined Scope)*
- **Logged & Audited:** 2026-11-27 (`KEEP — Refined Scope`; fixed two physics flaws from initial draft)
- **Core Capability:** A dense 8B reader (`Llama-3.1-8B-Instruct`) reads a private, distractor-heavy document unseen in pretraining, extracts the answer state up to `t_ans` **post-`l_copy`** (`L24–28/32`), and transmits **one full-rank rotated vector** (zero document tokens, zero trained bridge adapters) via closed-form `R_joint` (`N_fit = 5,000`) into a **30B 128-expert MoE (`Qwen3-30B-A3B`)** (`L38–44/48`), which formats/answers across diverse recipient continuation prompts.
- **SOTA & Literature Positioning (Checked 2026-11-27):**
  - *Plato's Key* (Nov 25, 2026) tested only static pretrained facts on dense models (`0` MoEs, `0` unseen in-context docs).
  - *Wenzel (`arXiv:2607.14103`, Jul 2026)* tested cross-family Procrustes latent agent channels (`Llama-3.1-8B ↔ Mistral-7B`) and reported an honest negative result (text beat latent by `3–10 pp`). *C2C* (ICLR 2026), *XKV* (2026), and *HyLaMAS* require **trained** KV mappers; *LatentMAS* (ICML 2026) requires **same weights/family**.
  - **Open niche:** Zero-training **Dense → 128E MoE** latent relay of unseen in-context documents, explicitly testing whether post-`l_copy` full-rank `R_joint` transmits richer compositional state than naive `lm_head` logit forwarding.
- **Critical Physics Fixes From Audit:**
  1. **Use FULL-RANK `R_joint` (`N_fit = 5,000`), NOT `Top-256`:** `EXP-3` proved `full > pca256` by `+9.5 to +10.8 pp` clean across `3/3` architectures—`Top-256` destroys entity-specific tail modes (`257..r_span`). Keep `pca256` strictly as a negative control.
  2. **Test `p_entity` (`L12`) vs. `t_ans` (`post-l_copy`) as a `2×2` (`Known-Entity Updated-Fact` vs. `Unseen-Entity Novel-Fact`):** Because `K4` on `TEST_TRULY_ABSENT` `S2` entities hits only `0–4%`, `p_entity` WILL fail on brand-new synthetic names (`"Zorgon Corp"`), whereas `t_ans` post-`l_copy` carries the extracted answer representation.
  3. **Mandatory `W_U^A → W_U^B` Logit-Projection Baseline:** At `~85%` depth (`l_copy`), a single `t_ans` vector risks acting as a noisy next-token logit translator—so we MUST test **mismatched/paraphrased recipient continuations** (e.g., asking the MoE to translate, categorize, or embed the relayed answer in a different sentence format) against a closed-form `W_U` logit projection and 1–2 token text handoffs.
  4. **Explicitly separate 1-token vs. multi-token targets** (don't pretend 1 vector encodes arbitrary multi-word surnames in one shot; test streamed token-by-token `t_ans` if needed).
- **Fast ~20 GPU-Min MVP & Kill Bar:**
  - `Llama-3.1-8B-Instruct → Qwen3-30B-A3B` (`n = 200` distractor-heavy unseen synthetic bios, varied recipient continuation templates).
  - **Pass:** Full-rank `t_ans` post-`l_copy` hits `>= 35%` clean accuracy (vs `< 3%` `shuffled_R`), beats `pca256` by `>= +5 pp`, AND **beats the `W_U` logit-projection baseline across mismatched query continuations by `>= +8 pp` (`McN p < 0.01`)**.
  - **Kill:** `W_U` logit projection matches or beats `R_joint` at `l_copy` (proving `t_ans` relay is just disguised logit forwarding).

---

## 3. `GRAFT-RL` — Same-Base Cross-Family RL Reasoning Transfer (`α ≪ 1` Soft-Additive `R_full3`) + `W_gate` Warm-Start *(Refined Scope)*
- **Logged:** 2026-11-26 (originated by Abay); **Audited & Refined:** 2026-11-27 (`KEEP — Refined Scope`)
- **Core Hypothesis:** Unlike absent factual entities (where `EXP-2`/`EXP-6`/`EXP-8` proved zero-donor entity-key bootstrap `e_boot` and high-rank `W_gate` defeat live cascades, and `EXP-9B` `A0_add_push_025` gave `-0.056 to -0.090 nats` on absent PopQA facts), RL reasoning fine-tuning modifies **sparse, full-depth, shared reasoning/verification circuits** already latent in both model families. We test whether projecting a **same-base** RL delta (`Qwen-RL − Qwen-Base`) into `Llama-3.1-8B-Base` via `R_full3^(ℓ)` + **`EXP-9B` `α²`-viability soft-additive ridge (`α ∈ {0.10, 0.25}`, `KL = 0.02–0.07`)** yields zero-gradient GSM8K/MATH gains or halves GRPO warm-start steps.
- **SOTA & Literature Calibration (Updated 2026-11-27):**
  - ***ARIADNE* (`arXiv:2610.32581`, Oct 2026):** *Correction from earlier note* — `ARIADNE` already transfers functional activation deltas across heterogeneous transformers via local Procrustes + ridge and reports `+1.15` on GSM8K. Must include an `ARIADNE`-style `down_proj`-only ridge baseline!
  - ***Transport & Merge* (`arXiv:2602.05495`)** already uses soft blending `α ≈ 0.05–0.15`; ***Cross-LoRA* (`arXiv:2508.05232`)** aligns SFT LoRAs; ***Small Vectors, Big Effects* (2025/2026)** showed cross-checkpoint RL steering often fails from trigger mismatch or acts only as a `"Step 1:"` mean-shift bias.
  - **Open niche:** Combining `R_full3` (`[h_in; d_attn; d_mlp]`) + `EXP-9B` pure-additive `α²`-viability (`α ∈ {0.10, 0.25}`) on **strictly same-base cross-family RL pairs**, plus clean isolation of `W_gate`-only vs `W_up`-only vs `all-linear` GRPO warm-start.
- **Mandatory Audit Controls (Non-Negotiable):**
  1. **Strict Same-Base RL Pair Only:** BANNED: `Qwen2.5-Math-7B-Instruct − Qwen2.5-7B-Base` (confounded by ~1T-token continued math pretraining!). MUST use identical pretraining base: e.g., `Qwen2.5-Math-7B-Instruct − Qwen2.5-Math-7B` (base) OR `Qwen2.5-7B-SimpleRL − Qwen2.5-7B-Base`.
  2. **Separate Arm A (Zero-Gradient) from Arm B (20-Step GRPO Warm-Start):**
     - **Arm A controls:** Must beat `shuffled_R`, **`mean_only` (`μ_Δ` without `R_full3`)**, `4-shot CoT prompt`, and `ARIADNE`-style `down_proj`-only ridge on GSM8K (`n=300`) / MATH-500 (`n=200`) at `KL_wiki <= 0.15` (`Ret_MMLU >= 92%`).
     - **Arm B controls:** 20-step GRPO from `Arm A`-init vs. cold `Llama-3.1-8B-Base`, testing `all-linear LoRA` vs `W_gate`-only vs `W_up`-only at **exact matched trainable parameter count**.
  3. **2-Minute Smoke Gate First:** Verify `R_full3` (`α = 0.15/0.25`) produces *positive* `ΔLogP` on GSM8K CoT solutions before running full eval/GRPO.
- **Fast ~30 GPU-Min MVP & Kill Bar:**
  - **Kill Arm A** if zero-gradient `R_full3` (`α=0.25`) fails to beat `mean_only (μ_Δ)` + `shuffled_R` by `>= +3.0 pp` on GSM8K (`p < 0.05`) at `KL_wiki <= 0.15`.
  - **Kill Arm B** if 20-step GRPO from `GRAFT-init` fails to beat cold 20-step `all-linear` GRPO by `>= +3.0 pp` (or `>= 2×` faster convergence), or if `W_gate`-only loses to `W_up`-only at matched params.

---

## Audited & Killed Graveyard (2026-11-27 — Do Not Re-Propose Without New Physics)

| Rejected Idea | Verdict | Blunt Metal-Verified Kill Reason |
|---|---|---|
| **`SignGateQ`** (Asymmetric `W_gate > W_up` PTQ quantization) | **KILL** | Conflates cross-fact `W_up` interference (`G01 < G00`) with within-model PTQ rounding noise: `Qwen3-30B-A3B` bulk `gate_over_up_ratio_mse = 0.992` (~1:1), `EXP-9A` `G10_full_flat_rms` crashes `-7.7 to -13.7 pp` below `G00`, and real PTQ SOTA (`llama.cpp` `Q3_K_M`/`imatrix`, `EXL3`, `MixLLM`) already protects `W_down` + routers while fusing `gate_up_proj` jointly. |
| **`GateFlip-Erase`** (`<1%` `W_gate` sign-flip reversible unlearning) | **KILL** | Directly falsified by `EXP-9A` (`H9A_2` on disk): `G10_topk_sign_only` lifts accuracy only `+0.00 to +1.14 pp` (`78–87%` of sign-only effect lives in the dense tail); single-layer rank-1 flips are bypassed by multi-layer redundancy/paraphrases and reversible unlearning fails relearning/probe audits by design. |
| **`MicroRoute-PEFT`** (`<1%` full-rank `W_gate`-only rows, `W_up`/`W_down` frozen) | **KILL** | Freezing `W_up`/`W_down`/`Attn` prevents storing new unseen values (`S2`), while `1%` full-rank `W_gate` rows uses `~18.8M` params (`Llama-8B`) / `~96.6M` params (`Qwen3-30B-A3B`) — more than `r=16 all-linear LoRA` with worse expressivity. |
| **`Hetero-Prefetch`** (`Llama-3B` prefetching `Qwen3-30B-A3B` MoE experts) | **KILL** | Running a separate 3B dense model doubles active FLOPs (`100%` overhead on a 3B-active MoE) for `<= 79%` overlap across mismatched tokenizers, while native `2 MB` pre-attention linear predictors (*APEX*, *Pre-Attention Expert Prediction*) already hit `93–97%` at `<0.1%` FLOPs. |
| **`Universal Neuron Atlas`** (Zero-SAE cross-family `W_gate` safety teleport) | **KILL** | Scooped by *CREST* (EMNLP 2026) and *Atlas-Alignment* (`2510.27413`); native 1D refusal extraction takes 2s on 16 prompts; contradicts `EXP-1a` (`0.060` median bulk, `4–8×` MoE sharding) and `EXP-9A` (`+0–1.1 pp` sparse sign flips). |
| **`Hetero-LatentMAS`** (Training-free `m=4` cross-family continuous CoT) | **KILL** | Injecting `m=4` virtual CoT tokens mid-stack lacks `L0..l_copy-1` KV-cache entries; `L0` injection hits `EXP-8` holonomy collapse (`0.014–0.021`) + `EXP-9B` negative `ΔLogP`; `Top-256` loses `-10 pp`; saturated by *LatentMAS*/*C2C*/*XKV* and *Wenzel (`2607.14103`)* negative Procrustes result. |
| **`Holonomy-Shield`** (`Top-256` + `<1%` `W_gate` lock vs. *Chasm* `2611.34278`) | **KILL** | *Chasm* attacks KV-cache mappers (`d_head = 128 < 256`, making `Top-256` a mathematical no-op!) and ships *HandoffGuard*; adversarial injections live inside `Top-256` semantic modes; `<1%` `W_gate` lock is `+0–1.1 pp` (`EXP-9A`). |
