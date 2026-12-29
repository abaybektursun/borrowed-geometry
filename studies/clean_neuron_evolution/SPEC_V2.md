# Pre-Registration Specification (`SPEC_V2.md`)

**Status:** DRAFT v1.0 (commit hash frozen prior to any confirmatory GPU run)
**Exploratory / Dev Set:** Prior OLMo-3-1025-7B 600-pole bank (`BANK/neurons/`).
**Confirmatory Sets:**
1. `Pythia-160M` (40–154 checkpoints, Lang Gao 240 neurons + 240 random layer-matched neurons)
2. Fresh held-out `OLMo-3-1025-7B` poles & document-disjoint corpus
3. `OLMo-2-1124-7B` (stationary Stage 1 checkpoints)
4. `Pythia-6.9B` (dense uniform checkpoints from 154 HF refs)

---

## 1. Mandatory Anti-Confound Defenses (Non-Negotiable Across All Experiments)

1. **Strict `fp32` / `fp64` Precision:** All residual-stream hooks, ablations, LayerNorm/RMSNorm folds, Shapley counterfactuals, and KL computations run in `fp32`; Procrustes SVDs and eigendecompositions run in `fp64`. Zero `bf16` ablations.
2. **Gate-0 Adapter Parity:** Unified `lib/mlp_adapter.py` (supporting `olmo3`, `olmo2` SwiGLU and `gpt_neox` biased GELU) must pass `max|a_recomp - a_model| / max|a_model| <= 1e-2` on every model before any run proceeds.
3. **3-Way Document-Disjoint Split (Zero Double-Dipping / Zero Winner's Curse):**
   - Deduplicate corpus at 13-gram level and enforce **$\le 1$ token per document** in all cluster evaluations.
   - $\mathcal{D}_{\text{select}}$: neuron, pole, and active-tier selection only.
   - $\mathcal{D}_{\text{cluster}} / \mathcal{D}_{\text{birth}}$: fit Ward centroids (in **both** driver space and independent upstream $h_\perp$ space) and detect birth checkpoints ($t_b$ requiring $\ge 2$ consecutive steps above threshold $\tau$).
   - $\mathcal{D}_{\text{eval}}$: assign held-out tokens to frozen centroids and measure all causal `I_marked`, KL, birth-jump, and Shapley metrics.
4. **Architecture-Agnostic Shapley + Procrustes + Norm/Angle Controls:**
   - Primary decomposition is 2-player Shapley $(\Delta_{\text{weight}}, \Delta_{\text{upstream}})$ with exact closure $|\Delta_{\text{weight}} + \Delta_{\text{upstream}} - \Delta a| < 10^{-5}$ and explicit interaction $I_{\text{int}}$, plus 3-player $(w_g, w_u, h)$ on SwiGLU.
   - Report both raw and orthogonal-Procrustes-aligned ($Q^*$ fit on held-out calibration corpus) swaps, separate cosine-angle change $\Delta\cos\theta$ from scale change $\Delta(\|w\|\|h\|)$, and subtract **matched-layer non-birth control neurons**.
   - Headline winner ($\Delta_{\text{upstream}}$ vs. $\Delta_{\text{weight}}$) must hold without sign-flip in both forward $(W_2, h_1)$ and backward $(W_1, h_2)$ counterfactuals.
5. **Random-Rotation MLP Basis Control (Basis-Privilege Ratio):**
   - Apply a fixed random orthogonal rotation $R_\ell \in O(d_{\text{mlp}})$ per layer across checkpoints; run the identical clustering, birth, and directional ablation (`R^T e_j`) pipeline on rotated virtual neurons.
   - Report Basis-Privilege Ratio (real / rotated) with 95% CIs on every headline claim.
6. **Active-KL-Mass Tiering & Both SwiGLU Poles:**
   - Never compute `q50–q99` over inactive/zero tokens. Partition active firing tokens by **cumulative causal KL mass** (`0–20%`, `20–50%`, `50–80%`, `80–100%` of $\sum_x \text{KL}_j(x)$).
   - Audit **both positive ($a_j > 0$) and negative ($a_j < 0$) poles** on SwiGLU (`OLMo-2/3`).
7. **Exact Causal Ablation + Short-Horizon KL + Off-Token Null:**
   - Final reported `I_marked` and KL use **exact `fp32` marked-token-only ablation** (`a × ∇` used only for screening after verifying $\rho > 0.90$ separately per architecture and tier).
   - Report both immediate KL at $t^*$ and downstream KL over $[t^*, t^* + 8]$ while intervening strictly at $t^*$.
   - **Off-token null gate:** Ablating $a_j$ at a random non-firing token $t_{\text{rand}}$ in the same sequence must yield `< 0.01` KL on every model.
8. **3-Level Lineage Stratification & Bidirectional Primacy:**
   - Stratify cross-cluster pairs into: **(L1)** surface/morphological, **(L2)** distributional/embedding neighbors (high PMI / cosine), **(L3)** true non-lineage (disjoint docs, distinct lemmas, embedding cosine $< 0.25$, low corpus PMI).
   - Test primacy bidirectionally ($A \to B$ vs. $B \to A$) and against unrelated-neuron young clusters ($A \to C_{\text{unrel}}$), matched on token frequency, activation magnitude, and cluster size.
   - Primary pretraining tests run **strictly within stationary Stage 1 pretraining** (annotated for LR/data-mix boundaries).
9. **Statistical Inference:**
   - Fixed layer grid (`25%, 50%, 75%` depth), $N \ge 200$ neurons/model, 1 primary endpoint per experiment.
   - Hierarchical bootstrap CIs resampling over **both neurons and documents**; BH-FDR control at $q < 0.01$.

---

## 2. Staged Experimental Sequence & Go/No-Go Decision Tree

### Stage 0 (CPU, 0 GPU-h): `exp3a_ward_cpu.py` + `tests/`
- Build `lib/{mlp_adapter,decomposition,ward_geometry,stats,banks}.py` and pass all unit/algebraic tests (Gate-0 parity, Shapley closure `< 1e-5`, synthetic pure-weight / pure-upstream / pure-rotation recovery).
- Validate clusterer-free Ward geometry + structured-twin nulls on existing `BANK/next/recount2/arrays.npz`.

### Stage 1 (~1–1.5 CU, Colab L4): `Exp 1` — Direct Causal Audit of `Pythia-160M` (40–154 ckpts)
- **Subjects:** Lang Gao's exact **240 neurons** (`LangGao/pythia-160m-neuron-evolution`) **AND** **240 random layer-matched Pythia-160M neurons** (measuring selection bias).
- **Primary Endpoint:** Do Lang Gao's "recursive generalization" neurons show $\Delta_{\text{birth}} > 0$ over distinct-token twins, $d_{\text{old}} > 0$ (bidirectional, freq-matched, L3), and $\Delta_{\text{weight}} > \Delta_{\text{upstream}}$?
- **Gate 1:**
  - If $\Delta_{\text{birth}} \gg 0 \land \rho_{\text{wt}} > \rho_{\text{ctrl}} \land d_{\text{old}} \gg 0$ → pivot Stage 2 to micro-step optimizer dissection of `H_RG`.
  - Otherwise → proceed to Stage 2.

### Stage 2 (~10 CU, Colab A100/G4): `Exp 2 + Exp 3B` — Combined `OLMo-3-7B` 16-Ckpt Sweep
- **Single-pass sweep** (pays the 16 × 14.6 GB HF download once, resumable per checkpoint) on **fresh held-out poles** (both $+$ and $-$ SwiGLU poles) + 3-way doc-disjoint split:
  - **Exp 2:** 2-player & 3-player SwiGLU Shapley $(\Delta_{\text{weight}}, \Delta_{\text{upstream}}, \Delta_{\text{wt},g})$ + Procrustes-aligned $R_{\text{frozen}}$ & $G(t_w, t_h)$ vs. matched-layer non-birth controls.
  - **Exp 3B:** Clusterer-free Ward geometry (driver space + $h_\perp$ space) + Random-Rotation Basis-Privilege Ratio + Active-KL-mass tiers (`0–20%`, `20–50%`, `50–80%`) + static SVD-PPMI/GloVe Residual Lineage Regression ($\beta_1, \beta_2$).
- **Gate 2:** Off-token null `< 0.01`; Shapley closure `< 1e-5`; positive-control monosemantic neurons pass Basis-Privilege Ratio `> 2.0`.

### Stage 3 (~30–36 CU, Colab A100/G4): `Exp 4` — Multi-Model & Dense-Checkpoint Replication
- **Models:** `Pythia-6.9B` (isolates scale `160M → 6.9B` under fixed GPT-NeoX/GELU/Pile) + `OLMo-2-1124-7B` (isolates training run/architecture under SwiGLU, reusing S3 final harvest).
- **Design:** 2-stage pole-tracked sweep across 16–32 dense checkpoints (resolving SPEC11's same-step ties) with full L1/L2/L3 non-lineage stratification, Random-Rotation Basis Control, Shapley + Procrustes grafting, and SVD-PPMI Residual Lineage Regression.
- **Confirmation Criterion:** Primary mechanistic verdict (`H_GEO` / `H_GEO+H_SP` vs. `H_RG` vs. `H_SP`) must replicate across **$\ge 3/4$ models** (with any `160M` vs. `6.9B` divergence explicitly accounted for by the scale control).
