# Pre-Registered Specification — Wave-3 Frontier Study (`studies/wave3_frontier/`)

**Status:** LOCKED BEFORE GPU BOOT (committed to `git` prior to launching any cloud run)  
**Date:** 2026-11-30  
**Scope:** Two greenfield co-headline pillars (**Track A: `ROSETTA-ATLAS v2`**, **Track B: `PLATO-BASIS-TEST v2`**) + one compact mechanistic companion (**Track C: `Workspace Dissociation k-Sweep`**), directly grounded in Gate-1 full-text literature verification (`0a1366f0`), Gemini 4 Carbon High formal derivations (`task-1120`), and dry Claude Code algebraic audits (`task-1121`).

---

## Track A — `ROSETTA-ATLAS v2`: Zero-Corpus Dense → Sparse MoE Neuron Porting & The MoE Router Amplification Law

### Frozen Architecture Ladder (Strict Sparsity Ordering $p_0 = K_r / E$)
- **Source Model A (Fixed):** `NousResearch/Meta-Llama-3.1-8B` (Dense, $d=4096$, $D_{\text{mlp}}=14{,}336$; layers `L16, L20`; `24` concepts × `3` monosemantic anchors = `72` anchors per layer).
- **Target Model B Roster (3 Sparsity Regimes, Zero Concept Passages Ever Shown to B):**
  1. **Dense (`p_0 = 1.000`):** `Qwen/Qwen2.5-7B` ($d=3584$, $D=18{,}944$; layers `L14, L18`). Also tests standardized `z`-score `W_gate` scoring `(a_b - mu_bg) / std_bg` to test hub-neuron suppression on Dense.
  2. **64-Expert MoE (`p_0 = 8/64 = 0.125`):** `allenai/OLMoE-1B-7B-0924` ($d=2048$, $E=64$, $K_r=8$, $D_{\text{total}}=65{,}536$; proportional mid/late layers `L8, L10` of 16).
  3. **128-Expert MoE (`p_0 = 8/128 = 0.0625`):** `Qwen/Qwen3-30B-A3B` ($d=2048$, $E=128$, $K_r=8$, $D_{\text{total}}=98{,}304$; proportional mid/late layers `L24, L30` of 48).

### Frozen Calibration & Ablation Controls
1. **Calibration Contrast (Zero Concept Labels, Strictly Snippet-Disjoint from `B_eval`):**
   - `prose_only`: `N_fit = 3,600` aligned neutral prose tokens (exact Wave-2 replication).
   - `mixed_60_20_20`: `N_fit = 3,600` aligned unlabeled tokens (`60%` neutral prose + `20%` generic multi-language code/JSON/SQL/HTML + `20%` generic math expressions; strict zero-string-overlap assertion against `A_discover` & `B_eval`).
2. **Methods & Baselines:** `oracle_b_native` (disjoint `B_oracle_sel`/`B_oracle_test`), `centroid_k1`, `rosetta_gate_cone_only`, `rosetta_atlas_k8`, `rosetta_z_standardized` (new hub-suppression ablation), `dravid_neutral_corr`, `static_w_gate`, `static_w_down`, `shuffled_r`.
3. **Exact Identical-Batch Causal Ablation (`k = 64` & `k = 256`):**
   - Fixes Wave-2 `bf16` batch-padding jitter (`P:3476` vs `P:3664`) by computing `clean` and `ablated` next-token log-probs on the **exact same `[pos + neg]` padded batch tensors**.
   - Mandatory Gate-3 runtime invariant: `max_abs_diff(clean_lp, empty_set_ablation_lp) == 0.0` (exact bitwise parity!).
   - Also records exact **Expert-Routing Overlap** (`top8_expert_jaccard` & `top1_expert_hit_rate` against `oracle_b_native` experts) and `routed_hit_count`.

### Pre-Registered Pass / Kill Criteria (Track A)
- **A-H1 (MoE Router Amplification Monotonicity):** Under `prose_only` calibration, median coalition top-5 AUROC obeys strict ordering `Dense (Qwen2.5-7B) < OLMoE-64E < Qwen3-128E`, with `OLMoE-64E` landing in `[0.65, 0.82]` and exceeding Dense by `>= +0.10` AUROC (`>= 2.5×` fraction `> 0.80`).
- **A-H2 (Code/Math Nullspace Rescue via Unlabeled Mixed `60/20/20` Calibration):** On `Qwen3-128E` (`L16->L24`), mean coalition AUROC across the 5 inverted code/syntax/math concepts (`python_code`, `math_equations`, `json_objects`, `sql_queries`, `html_markup`) jumps from `0.211` (`0.08–0.32`) to **`>= 0.65`** with `0/5` concepts remaining `< 0.50`, lifting overall 24-concept median coalition AUROC to **`>= 0.85`** (and reproducing `0/5` inversions + `>= 0.75` median on `OLMoE-64E`).
- **A-H3 (Clean Identical-Batch Causal Specificity):** At `k = 64` / `256` with zero padding jitter, `rosetta_atlas_k8` / `centroid_k1` achieves positive causal concept margin drop (`pos_drop > neg_drop`) strictly beating both `random_k` and `shuffled_r` (`p < 0.01` paired Wilcoxon across 24 concepts).

---

## Track B — `PLATO-BASIS-TEST v2`: The Gradient/J-Lens Sparsity Inversion Theorem & Multi-Family Clean Neurons vs SAEs

### Frozen Model Families, Layers & Official SAEs (100% Ungated HF)
1. **Family 1 — `NousResearch/Meta-Llama-3.1-8B` (SwiGLU, $d=4096, D_{\text{mlp}}=14{,}336$, pre-norm):**
   - Layers: **`L12, L16, L20`** (3-depth factual enrichment sweep).
   - Official `Llama-Scope` SAEs:
     - `mlp_out` (`blocks.{L}.hook_mlp_out`): **`fnlp/Llama3_1-8B-Base-LXM-8x`** (`32,768` latents) **AND** **`fnlp/Llama3_1-8B-Base-LXM-32x`** (`131,072` latents at `L16`!).
     - `resid_post` (`blocks.{L}.hook_resid_post`): **`fnlp/Llama3_1-8B-Base-LXR-8x`** (`32,768` at `L16`) **AND** **`LXR-32x`** (`131,072` at `L16`).
   - Cross-family donor for Plato perturbation: `Qwen/Qwen2.5-7B` (`L10, L13, L17`).
2. **Family 2 — `unsloth/gemma-2-9b` (GeGLU with `post_feedforward_layernorm`, $d=3584, D_{\text{mlp}}=14{,}336$):**
   - Layers: **`L10, L20, L30`** (3-depth sweep across 42 layers; proportional depths `24%, 48%, 71%`).
   - Official Google DeepMind `Gemma-Scope 9B` JumpReLU SAEs:
     - `mlp_out` (`post_feedforward_layernorm` output — **Gate-3 FVU-verified before running!**): **`google/gemma-scope-9b-pt-mlp`** `width_16k` (`L10/20/30`, canonical `average_l0 ~ 108–116`) **AND** `width_131k` (`L20`, `average_l0_93` & `average_l0_41`!).
     - `resid_post`: **`google/gemma-scope-9b-pt-res`** `width_16k` (`L20`, `average_l0_68`) **AND** `width_131k` (`L20`, `average_l0_114`).
   - Cross-family donor for Plato perturbation: `NousResearch/Meta-Llama-3.1-8B` (`L15`).
   - **Gemma-2 `post_feedforward_layernorm` Math (Exact):** Let $m = \text{MLP}(h_{\text{pre}})$ and $y = \text{PostFFNNorm}(m) = \gamma_{\text{post}} \odot \frac{m}{\text{RMS}(m)}$. For native GeGLU neurons, we evaluate BOTH: (a) **exact pre-norm MLP space** (patching top-$k$ `down_proj` columns directly inside `m` before `post_feedforward_layernorm`), AND (b) **linearized post-norm output space** (`y_clean - y_pert` matching `gemma-scope-9b-pt-mlp`'s exact `hook_mlp_out` site!).

### Frozen Perturbation Regimes (Eliminating OOD-FVU Confound!)
1. **Regime 1 — In-Distribution Counterfactual Entity Swap (`in_dist_cf`, Primary Apples-to-Apples Regime):**
   - Clean prompt `p_clean` (`e_clean` + 3-shot prefix $P$) vs Corrupt prompt `p_corrupt` (`e_corrupt` of same relation + **IDENTICAL** 3-shot prefix $P$; `N = 100` clean-known facts where `Base(p_clean)` is correct and `Base(p_corrupt)` is wrong!).
   - Patch residual stream at `L-1` from `p_corrupt`, then restore sparse top-$k$ basis delta at layer `L` (`subj_pos`).
   - Zero OOD shift: `|pert.fvu - clean.fvu| <= 0.06` verified at runtime!
2. **Regime 2 — Cross-Family Plato's Key Perturbation (`plato_xfamily`):**
   - Exact Wave-2 protocol (`Qwen -> Llama` and `Llama -> Gemma-2`, `N = 100`) to test OOD manifold robustness & directly replicate our Wave-2 findings.

### Frozen Selectors, Nulls & Diagnostic Metrics
- **Selectors (all at `k ∈ {16, 64, 256}` + matched-`f`):**
  1. `blind`: `argmax |Δc_j|` (0 target grads, uncheatable!).
  2. `jlens_signed`: `argmax (g · w_j) Δc_j` (1-backward supervised gradient — exact Arora & Wu RelP / J-Lens attribution!).
  3. `unsup_jlens`: `argmax ||J_top16 w_j||_2 |Δc_j|` (Carbon's sign-free unsupervised Jacobian-norm lens — tests whether removing gradient sign eliminates inversion!).
  4. `pure_noise_jlens`: `Δc ~ N(0, I_D)` selected by `jlens_signed` (direct proof of FGSM label-leakage!).
- **Nulls (EVERY cell logs BOTH `raw` unrescaled AND `norm_matched`, plus `mean_raw_norm` & `mean_scale`!):**
  1. `q2pi_D`: Exact `Q_{2Π} ∈ O(D)` in coefficient space (exact Wave-2 null).
  2. `q_resid_d`: Carbon's exact **Ambient Residual-Space Frame Rotation** `W_tilde = Q_resid @ W` (`Q_resid ∈ O(d_model)`, exact Gram preservation `W_tilde^T W_tilde == W^T W`, zero nullspace leakage!) with `s`-matched `L0` (`k_eff = min(k, s_+)`).
  3. `w_down_svd`: Orthonormal SVD of `W_down` (`D = d_model`).
- **Metrics:** Raw `delta_lp0_vs_perturbed`, `acc`, **Basis Advantage (`Native − Null`)**, **Ceiling-Normalized Compression Efficiency** $\eta_k = \Delta\text{lp}_0(k) / \Delta\text{lp}_0(\text{full\_recon})$, `clean.fvu`, `pert.fvu`, `mean_effective_nonzero_delta_c`, `mean_scale`.

### Pre-Registered Pass / Kill Criteria (Track B)
- **B-H1 (Universal J-Lens / 1-Backward Gradient Sparsity Inversion Law):** Across **BOTH** `Llama-3.1-8B` (SwiGLU) AND `Gemma-2-9B` (GeGLU), and on **BOTH** `in_dist_cf` AND `plato_xfamily` regimes:
  - Under norm-matched `jlens_signed`, `Q_{2Π}` beats or collapses Native advantage (inversion `< 0` on `mlp_out` or `>= 5×` collapse on `resid_post`), AND `pure_noise_jlens` achieves positive recovery (`>= +0.30 nats`) despite containing **0% factual signal**, proving supervised gradient selection leaks label information via 1-step FGSM.
  - Meanwhile, Carbon's sign-free `unsup_jlens` & `blind` produce **`0` inversions** (`Native > Q_{2Π}` on `100%` of privileged cells, `pure_noise` `<= 0`).
- **B-H2 (Multi-Family Clean Neurons vs `8x/16k` & `32x/131k` MLP SAEs — Exact Test of FVU vs True Privilege):**
  - On `in_dist_cf` (`|FVU_pert - FVU_clean| < 0.06`), test Carbon's exact prediction cleanly without spin:
    - Does **Native SwiGLU / GeGLU** still beat **`8x/16k` MLP SAEs** in raw Blind `|Δc|` across BOTH `Llama-3.1-8B` (`L12, L16, L20`) AND `Gemma-2-9B` (`L10, L20, L30`)?
    - When scaling to **`32x / 131k` MLP SAEs** (`L16M-32x` on Llama, `width_131k` on Gemma-2-9B), does `131k` SAE close the raw gap as `clean.fvu` drops (confirming FVU-driven gap), OR does Native SwiGLU/GeGLU STILL beat `131k` SAE even in `η_k` ceiling-normalized efficiency (proving non-FVU native privilege)? **Either outcome is reported verbatim with exact FVU + `η_k` curves!**
- **B-H3 (SVD Zero-Privilege Invariant):** Across all layers and both model families, `W_down SVD` Blind basis advantage over `Q_{2Π}` remains within `[-0.08, +0.08]` nats (`~0`).

---

## Track C (Companion Mechanism) — `Workspace Dissociation` (`J_KL` High-Rank Sweep `k ∈ {32, 128, 256, 512, 1024}`)
- **Model Pair:** `NousResearch/Meta-Llama-3.1-8B` (`L20, L24`) → `Qwen/Qwen2.5-7B` (`L11`, probe `L15`) with **full-rank Procrustes (`n_fit = 2,500`, `effective_rank >= 2,048`)**.
- **Exact Softmax-Weighted KL Jacobian:** $J_{\text{KL}} = (\operatorname{diag}(\sqrt{p}) - \sqrt{p}p^\top) \frac{\partial z}{\partial h_\ell}$ computed on top-`m = 1024` probability mass (exact randomized/chunked SVD in `fp64`), reporting cumulative Jacobian sensitivity share $\mathcal{E}_{J_{\text{KL}}}(k)$ alongside residual energy share $\mathcal{E}_\delta(k)$ at `k ∈ {32, 128, 256, 512, 1024}`.
- **Variance-Preserving Orthogonal Background Padding:** $\delta_{\text{pad}}(k) = P_{J,k}P_{J,k}^\top \delta_A + (I - P_{J,k}P_{J,k}^\top)\delta_{A,\text{bg}}$ (`rescale_factor == 1.0` everywhere, zero `25×` blowup!).
- **Pre-Registered Criterion (C-H1):** Even at $k^*$ where $\mathcal{E}_{J_{\text{KL}}}(k^*) \ge 0.90$ (removing `>= 90%` of local next-token KL sensitivity!), `B2` non-verbalized state transfer (`non_j_remainder`) retains **`>= 80%`** of full transfer (`Formal AUROC >= 0.85`), cleanly dissociating multi-step semantic workspace from single-step local logit readout Jacobian.
