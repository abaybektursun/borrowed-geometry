# V5.2 Master Plan (Rev 2 — Post Audit Gate 0: Codex + Claude Code Hardened)

**Date:** 2026-12-28  
**Audit Gate 0 Status:** Incorporated ALL 12 Codex must-fix items and ALL 10 Claude Code must-fix items before coding.

---

## 0. Global Engineering, Numeric, & Provenance Invariants (All E1–E4)

1. **Pure `fp32` Forward Passes for ALL KL, Ablation, & Fisher Measurements:**
   - Set `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False`.
   - Load models in **`torch.float32`** for all `E1`, `E2`, `E3` KL/transplant scoring, and `E4` Fisher passes (eliminates `bf16` logit noise floor `1e-4–7e-4`, eliminates `bf16` threshold ties, eliminates `bf16` hook-vs-swap rounding drift, and avoids degrading `fp16`-shipped Pythia-6.9B to `bf16`).
   - Only `E3` greedy decoding uses native `bf16` (with explicit `use_cache=True` and `gen_batch_size=8` since OLMo-3 has 32 KV heads / MHA and `config.use_cache=False`).
   - Never cast `bf16` weights to `fp16`.
2. **Haar Rotations in `fp64`:** Generate all Haar-orthogonal $R_{l,k} \in O(d_{\text{mlp}})$ via QR with Mezzadri (2007) sign correction in **`fp64`** (then cast to `fp32` for forward passes; assert `||R^T R - I||_F / sqrt(d) < 1e-12` in `fp64` and `< 1e-5` in `fp32`). Stream rotations one at a time on GPU (`Pythia-6.9B` `16384×16384` `fp32` = `1 GiB` per matrix, never hold 20 simultaneously).
3. **Strict Shard Provenance & Zero Stale Cache Reuse:** Embed 16-hex SHA-256 `config_hash` in every shard filename and assert exact match on load; log `resolved_commit_sha`, native HF shard dtype, `torch.__version__`, `transformers.__version__`, GPU model, and `git rev-parse HEAD`.
4. **Separate Mechanical Gates from Statistical Outcomes:** Hard-`assert` mechanical/numeric invariants (identity control, exact count, zero padding, zero KL truncation, partition completeness, EOS/contamination rates). Report scientific outcomes and statistical intervals honestly without post-hoc resampling.
5. **Zero-Leak Compute Policy:** Vast.ai spot/interruptible GPUs only (`--type=bid`), per-experiment `rsync`, `EXIT` trap teardown, `vastai show instances` = `0`. Zero LLM API calls.

---

## 1. E1 — Hardened Law 1: Pure `fp32` Single-Layer Multi-Rotation ($K=5$) + Energy-Matched Control + Pythia Replication
**Script:** `studies/clean_neuron_evolution/v5_physics/v5_2_e1_law1_hardened.py`  
**Output:** `studies/clean_neuron_evolution/results/v5_2/v5_2_e1_law1_hardened.json`

- **Models & Checkpoints (17 total, pure `fp32`):**
  - `olmo3-7b` (`allenai/Olmo-3-1025-7B`, `L=[4, 12, 20, 28]`): `stage1-step0`, `stage1-step4000`, `stage1-step28000`, `stage1-step1413814`.
  - `olmo2-1b` (`allenai/OLMo-2-0425-1B`, `L=[3, 7, 11, 14]`): `stage1-step0-tokens0B`, `stage1-step10000-tokens21B`, `main`.
  - `pythia-160m` (`EleutherAI/pythia-160m`, `L=[2, 5, 8, 10]`): `step0`, `step512`, `step2000`, `step7000`, `step143000`.
  - `pythia-6.9b` (`EleutherAI/pythia-6.9b`, `L=[4, 12, 20, 28]`): `step0`, `step512`, `step2000`, `step7000`, `step143000`.
- **Article-Grouped Disjoint WikiText Split (Zero Paragraph Leakage):**
  - Parse `wikitext-103-raw-v1` (`test`) into **complete Wikipedia articles** delimited by top-level `= Title =` headings (not raw rows/lines!). Shuffle articles deterministically (`seed=42`), split articles cleanly 50/50 into `cal_articles` vs `eval_articles` (`assert article_overlap == 0`). Pack each article independently into `seq_len = 192` blocks tagging every block with its `article_id` (`64 cal` blocks + `64 eval` blocks, `assert pad_count == 0`). Bootstrap strictly by **article cluster** ($B = 10{,}000$).
- **Exact Rank-Matched Thresholds + Energy-Matched Rotated Control (Key Area-Chair Defense):**
  - **Primary count-matched ($q = 0.922$):** Set exact global rank threshold $\tau_{\text{nat}}(l)$ and $\tau_{\text{rot}}(l, k)$ on `eval_ids` via exact `kthvalue` with deterministic tie handling (strict `<` + exact boundary index count so `actual_frac_nat == actual_frac_rot == 0.922` within `< 1e-5`!). Fit conditional bulk means $\mu^{\text{cond}}_{\text{nat}}(l)$ and $\mu^{\text{cond}}_{\text{rot}}(l, k)$ strictly on `cal_ids` (separately in each basis; empty-bulk fallback `0.0`). Also log held-out `cal_tau` fraction drift as a non-asserted diagnostic.
  - **NEW — Energy-Matched Rotated Control (`rot_energy_matched`, zero-ablation & `cond_mean`):** For each `(layer, rot_k)`, sort $|z^{(k)}|^2$ in ascending order and pick exact rank $k_{\text{energy}}$ whose cumulative removed energy $\sum_{m \le k_{\text{energy}}} |z^{(k)}_{(m)}|^2$ equals native's exact removed energy $\sum_{m \le k_{0.922}} |a_{(m)}|^2$ (for `cond_mean`, match removed centered energy $\sum (z-\mu^{\text{cond}})^2$)! This cleanly separates **pure activation kurtosis/energy concentration ($F_1$)** from **residual alignment/curvature privilege ($F_3$-like)**!
- **Single-Layer Identity Control (Every Rotation $k = 0 \dots 4$):**
  - Hook actual `down_proj` / `dense_4h_to_h` pre-input (preserving Pythia's bias natively!) with $(a R_{l,k}^\top) R_{l,k}$ in `fp32` (0 elements ablated). Hard-`assert kl_identity_control < 1e-7`.
- **Estimands & Paired Article-Cluster Bootstrap:**
  - Report exact removed energies $\mathbb{E}[M a^2]$ and $\mathbb{E}[M(a - \mu^{\text{cond}})^2]$ (and their ratio `F1_global_removed_energy`, matching the mask identically!), plus per-token KL vs `||a_t||_2` correlation diagnostic on `OLMo-3` final to explain `kl_nat_cond_mean > kl_nat_zero`.
  - Compute article-cluster paired bootstrap 95% CIs ($B=10{,}000$) with peak checkpoint **reselected inside each bootstrap draw** (preventing selection-bias inflation of `peak/step0` and `peak/final`!), plus across-rotation SD and `[min, max]` over $K=5$.

---

## 2. E2 — Hardened 3-Domain Single-Layer ($K=3$, Pure `fp32`) + 2×2 Padding-Only Bridge
**Script:** `studies/clean_neuron_evolution/v5_physics/v5_2_e2_domain_and_padding_bridge.py`  
**Output:** `studies/clean_neuron_evolution/results/v5_2/v5_2_e2_domain_and_padding_bridge.json`

- **Models & Layers:** `Olmo-3-1025-7B` (`main`, Base) and `Olmo-3.1-7B-RL-Zero-Math` (`main`), pure `fp32`, single-layer `[4, 12, 20, 28]`.
- **Part A — 3 Disjoint Unpadded Corpora (`64 cal` + `64 eval` × `192`, `assert pad_count == 0`, pinned-tokenizer census before model load):**
  - `D_pre` (article-grouped WikiText-103 `test`), `D_math` (problem-grouped GSM8K `test` halves), `D_code` (problem-grouped MBPP `train+val` cal vs `test` eval).
  - Exact rank-matched `q = 0.922` (`assert |actual_frac_nat - actual_frac_rot| < 1e-4` on ALL 48/48 cells!) + **energy-matched rotated control** + `K = 3` Haar rotations (`fp64` QR) + `identity_control` (`< 1e-7`) + cluster-level bootstrap 95% CIs for BOTH KL and Δ%NLL (explicitly capturing MBPP zero-NLL behavior).
- **Part B — Proper 2×2 Padding Factorial Bridge (Exact V5 Settings: `seq_len = 192`, Per-Neuron Thresholds, Same 64 cal + 64 eval GSM8K Problems, Same Single Layers & `K = 3`):**
  - Plus **Masking Equivalence Check:** `Arm 0 (unpadded_clean, B=1)` vs `Arm 1 (rightpad_masked, cal=real, score=real)` — check token-level logit parity first, then assert `< 1e-4` KL parity in `fp32`!
  - **2×2 Factorial on Right-Padded (`L=192`, `pad_id=100277`) with `attention_mask=None` (exact V5 setup) vs `attention_mask` present:**
    1. `(cal=real, score=real)` (clean baseline; also compare `mask=True` vs `mask=None` to confirm causal right-padding cannot alter preceding real tokens!)
    2. `(cal=all_with_pad, score=real)` (isolates threshold + mean-vector contamination alone; explicitly specify `mu_cond` computed on same calibration set as $\tau$)
    3. `(cal=real, score=all_with_pad)` (isolates scoring-support contamination alone)
    4. `(cal=all_with_pad, score=all_with_pad, mask=None)` (exact V5 reproduction — also run 4-layer simultaneous to directly reproduce V5's `~1.00×`!)

---

## 3. E3 — Hardened Law 3 Causal Transplants & Clean GSM8K Evaluation (Pure `fp32` KL, Clean `bf16` Decode)
**Script:** `studies/clean_neuron_evolution/v5_physics/v5_2_e3_causal_transplants_clean.py`  
**Output:** `studies/clean_neuron_evolution/results/v5_2/v5_2_e3_causal_transplants_clean.json`

1. **Byte-Verified Official Prompt, Clean Stopping & Disjoint Dev/Test Split:**
   - Official `rl_tokenizer.apply_chat_template([{"role": "user", "content": q.strip()}], tokenize=False, add_generation_prompt=True)` (`olmo_thinker_rlzero`, verified from `chat_template.jinja`), applied verbatim to BOTH `Base` and `RL-Zero-Math` with `add_special_tokens=False`.
   - `eos_token_id = 100257` (exact `config.json` EOS; report if `<|im_end|>` `100265` ever appears), `pad_token_id = 100277`, `use_cache = True`, `do_sample = False`, `max_new_tokens = 2048` (validate censoring rate on dev!), `gen_batch_size = 8` (`~8 GiB` KV cache in `bf16`).
   - Save for **ALL problems × ALL evaluated conditions**: `prompt_token_ids`, raw `generated_token_ids` (up to & including EOS), `n_gen_tokens`, `finish_reason`, `raw_text`, `gold`, `pred`, `correct`, `parse_source`, `first_vs_last_answer_agree`.
   - **Disjoint Splits:**
     - **Dev / Calibration Split:** `n_dev = 32` GSM8K `train` (`seed = 12345`). Used EXCLUSIVELY for: (a) mechanical pilot gates (`assert pilot_rl_eos_rate >= 0.85`, `assert pilot_rl_contamination_rate <= 0.05`, `assert pilot_rl_parse_rate >= 0.90`, `assert pilot_rl_pass > pilot_base_pass`), and (b) calibrating ALL per-layer thresholds $\tau_l$, SwiGLU post-RMSNorm scales, thinning probabilities $p_l$, and static top-7.8% neuron sets! (Zero leakage into test!)
     - **Test KL Split:** `n_kl = 128` GSM8K `test` (`seed = 42`). Fixed RL-Zero-Math greedy rollouts evaluated in **pure `fp32`** across ALL ~24 transplant/control arms!
     - **Test `pass@1` Split (High Power, Targeted Headline Arms):** `n_pass = 256` GSM8K `test` (`seed = 42`, superset of `n_kl = 128`) evaluated ONLY on the **6 decisive headline arms**: `base`, `rl_zero_math`, `full_mlp_weight_swap`, `non_mlp_only`, `zone1_top7.8`, `zone2_all92.2` (doubles statistical power while keeping total decode time `< 12 min`!).
2. **Pure `fp32` Live-Model Exact KL (Zero GB Logit Storage, Zero Truncation, Exact Identity):**
   - After greedy `bf16` generation finishes, free decode caches and load **BOTH `Base` (`29.2 GB`) and `RL-Zero-Math` (`29.2 GB`) in pure `fp32`** on the 80 GB GPU (`58.4 GB` total; `allow_tf32=False`)!
   - Compute `dW_l = W_rl_l - W_base_l` on-the-fly from the live `RL-Zero-Math` module (ZERO duplicate `dW` VRAM!! Total GPU memory `~62 GB < 80 GB`!).
   - Feed exact saved `prompt_token_ids_i + generated_token_ids_i` (`batch_size = 1`, zero truncation of generated sequence, `assert n_kl_truncated == 0`; explicitly report how many rollouts hit `max_new_tokens=2048` separately).
   - **Chunked `lm_head` KL** over `cot_mask` positions ONLY (explicitly aligning logits at `t-1` to predict completion tokens `t = len(prompt) .. len(full)-1` including first completion token and EOS; KL direction strictly `KL(P_rl || P_arm)` in `fp32`!).
   - **Pure `fp32` Additive Residual Hook:** Exact bypass at `m == 0` or `dW == 0` (`assert max_abs_logit_diff == 0.0`, `assert kl_to_base == 0.0`), AND at `m == 1` matches `full_mlp_weight_swap` to **`< 1e-6`** in layer outputs, logits, and KL!
3. **Explicit Zone Definition, Post-RMSNorm Perturbation Control, & Complete KL Arms:**
   - **Keep V5.1 per-neuron threshold definition (`kthvalue(dim=0)` calibrated on `dev` `cot_mask` tokens)** for 100% continuity with V5.1, AND explicitly label it **per-neuron dynamic activation-event gating** (distinct from static fixed-neuron subsets).
   - **Key random masks deterministically by `(problem_id, token_idx, layer_idx, seed)`** (never hook-call order!), and match `random_7.8` / `zone2_sub7.8_rand` to **Zone 1's EXACT per-token active count `k_t`**!
   - **Measure BOTH pre-norm `||Δy_l||_2` AND post-`post_feedforward_layernorm` residual write `||RMSNorm_l(y_l + Δy_l) - RMSNorm_l(y_l)||_2` (per-token median & RMS on `cot_mask`)** for EVERY arm and EVERY layer!
   - **Exact Perturbation-Matched Zone-1 vs Zone-2 Controls:**
     1. **Quadratic-solved output-energy thinning (`zone1_pthin_to_zone2` vs `zone2_all92.2`, $K=3$ seeds):** On `dev` `cot_mask`, compute per-layer $A_l = \sum \|v_j\|^2$ and $S_l = \|\sum v_j\|^2$, solve $p A_l + p^2 (S_l - A_l) = E_{\text{target}, l}$ for $p_l$, and report realized post-RMSNorm imbalance!
     2. **Post-RMSNorm Dose-Response Curve (Decisive Norm-vs-Closure Control!):** Scale `zone1_top7.8` ($\alpha \in \{0.5, 1.0\}$) and `zone2_all92.2` ($\alpha \in \{1.0, \beta_{\text{post-norm}}\}$ calibrated on `dev` to match Zone-1's per-token post-RMSNorm residual write!) so we plot **KL closure vs. realized post-RMSNorm residual-stream perturbation** directly!
     3. **Strongest count-matched adversary:** `zone2_sub7.8_top_band` (top `k_t` highest-$|a|$ Zone-2 events per token!), plus `zone2_sub7.8_rand` ($K=3$), `random_7.8` ($K=3$), `random_92.2` ($K=3$).
     4. **Static fixed-neuron bridge:** `static_top7.8_f1` vs `static_rand7.8` ($K=3$, selected on `dev`).
   - **SwiGLU 3-Way Matched on Post-RMSNorm Residual Write (`dev`-calibrated):** `gate_only`, `up_only`, `down_only`, `gate_and_down`, `gate_postnorm_matched`, `up_postnorm_matched` (reporting realized post-RMSNorm ratio on `test` `cot_mask`!).
   - **Non-MLP Complement Partition (`non_mlp_only` & `attn_only`):** Assert exhaustive disjoint state-dict partition (`mlp_keys ∩ non_mlp_keys == ∅`, `mlp_keys ∪ non_mlp_keys == all_keys`), cloned rollback snapshots, and `assert kl_full_model_roundtrip_to_rl < 1e-10` in `fp32`! Note explicitly that `post_feedforward_layernorm` belongs to `non_mlp_only`.

---

## 4. E4 — Hardened `C3` `bf16`-Rounding Null ($K=10$, Fast Gram SVD) + `C4` Pure `fp32` Exact Per-Token Fisher
**Script:** `studies/clean_neuron_evolution/v5_physics/v5_2_e4_bf16_null_and_fp32_fisher.py`  
**Output:** `studies/clean_neuron_evolution/results/v5_2/v5_2_e4_bf16_null_and_fp32_fisher.json`

- **Part 1 (`C3-Hardened` — Native Dtype Audit, Gram SVD, & $K=10$ `bf16`-Rounded Nulls):**
  - Covers all **9 transitions** (`OLMo-2`: `stage1->base`, `base->sft`, `sft->dpo`, `dpo->rlvr`, `base->rlvr`; `OLMo-3`: `base->sft`, **`sft->dpo`**, `dpo->rlvr`, `base->rl_zero_math`) across `L=[4, 12, 20, 28]` × 3 projs.
  - **Inspect & log exact native HF shard dtype** for every checkpoint (`OLMo-2` `stage1`/`base` are `F32`, `SFT`/`DPO`/`Instruct` are `BF16`!). Skip `bf16` ULP forensics on `F32→F32` (`stage1->base`); explicitly document `F32→BF16` cast for `base->sft`/`base->rlvr`; run full `bf16` ULP forensics + `bf16`-rounded nulls on all `BF16→BF16` transitions (`sft->dpo`, `dpo->rlvr`, `base->rl_zero_math`, `OLMo-3 base->sft`).
  - **Compute exact `fp64` geodesic AND chordal angles** for every transition of BOTH lineages.
  - **Fast Gram-Matrix Spectra (`eigh(ΔW^T ΔW)` on `4096×4096` GPU, `10×` faster than full SVD!):** Compute exact singular values & top-16 neuron-axis singular vectors for all 9 observed transitions + $K=10$ draws of Model A (global adaptive 25-step bisection `bf16`-rounded null) + Model B (per-neuron adaptive 25-step bisection `bf16`-rounded null, reporting nearest attainable error distribution — NO unrealistic `1e-3` worst-neuron assert!) + Model C (low-rank `bf16` rank-inflation check) + $K=10$ continuous isotropic nulls (report mean, SD, `[min, max]`, NOT 95% MC percentiles from $K=10$).
  - Report ALL kurtosis summaries transparently (`median_of_medians`, `mean_of_medians`, `mean_of_means`, `n_lt_3 / 12`, noting explicitly that Gaussian excess kurtosis is `0.0` so `< 3` is a mild-heavy-tail threshold, NOT Gaussianity!).
- **Part 2 (`C4-Hardened` — Pure `fp32` Exact Single-Token Fisher on WikiText & E3 Clean GSM8K CoT):**
  - Load `Olmo-3-1025-7B` in **pure `torch.float32`** with **non-reentrant activation checkpointing** (`use_reentrant=False`) and `requires_grad=True` ONLY on probe MLPs `[4, 12, 20, 28]` (`batch_size = 1` strictly for `F_exact_tok` and `F_true_sampled_tok` — zero cross-sequence gradient mixing!! Project `lm_head` ONLY at the single selected target position `s`!).
  - Compute and compare **ALL 4 cleanly named estimators** on BOTH `WikiText-103` (`128 × 192`) AND E3's clean `GSM8K CoT` (`64` sequences, capped only if `T > 1024` and logged):
    1. **`F_exact_tok` (PRIMARY):** Literal exact causal per-token empirical diagonal Fisher (`B=1`, `M = 256` stratified WikiText target tokens / `M = 128` GSM8K CoT target tokens, including all $t \le s$ causal attention paths & exact SiLU/product chain rule!).
    2. **`F_true_sampled_tok`:** Literal exact model-sampled conditional Fisher ($\tilde y_s \sim p_\theta(\cdot|x_{\le s})$, `B=1`, `M = 128` WikiText / `M = 64` GSM8K, strictly conditional on the selected prefixes).
    3. **`F_pos_local_diag` (Diagnostic):** Single-GEMM position-local outer product `(G_y^2)^T @ (X^2) / N_tok` (explicitly documented as a diagnostic with cross-target terms and missing cross-position terms, tested directly against `F_exact_tok`).
    4. **`F_seq_mean` (V5.1 Reconciliation):** Squared per-sequence mean-loss gradient (`B=1`).
  - **Split-half Spearman-Brown reliability ($r_{\text{SB}}$):** Reported as a measured quality indicator (NOT a destructive crash assert).
  - **Stratified & Aggregated Reporting:** Report within-layer `layer_macro_means`, `pooled` across all 44,032 neurons, AND parameterwise `Spearman(F_ij, ΔW_ij^2)` **stratified by `|W_A|` `bf16` exponent bin** alongside `Model A` `bf16`-null baseline (eliminating Claude Code's `|W|` ULP confounding!).
  - **CPU Unit-Test Exactness Gate:** Toy 2-layer `fp32` SwiGLU model with causal attention (`B=2`): `max_rel_err(F_exact_tok, bruteforce) < 1e-6`!

---

## 2. Stage 1–5 Execution & Dual-Audit Schedule
- **Stage 1:** Build & CPU unit-test `v5_2_e1..e4.py` in parallel → **Audit Gate 1 (Codex + Claude Code code review)** → fix any code bugs before spending GPU dollars.
- **Stage 2:** Run `E1–E4` on spot A100/H100-80GB (`E3 dev pilot` first, then full suite with per-exp `rsync` & guaranteed `EXIT` teardown → verify `0` Vast instances).
- **Stage 3:** Metal-level audit of `results/v5_2/*.json` → **Audit Gate 2 (Codex + Claude Code raw-data review)**.
- **Stage 4:** Remove obsolete V5 figures, rebuild `plot_v5_laws.py` + `V5_LAWS_OF_NEURON_EVOLUTION.md` + `tests/test_v5_2_manuscript_parity.py`, visually inspect all 4 PNGs.
- **Stage 5:** **Audit Gate 3 (Final Codex + Claude Code acceptance audit)** → fix any remaining issues until BOTH report zero P0 defects!
