# KEYGRAFT — Full-Text Literature & Scoop-Shield Audit (2026-11-26)

Verified in full text against the HTML of *Plato's Key* (`hazyresearch.stanford.edu/blog/2026-11-25-platos-key`), Anthropic's *Returning to the Neuron Basis Parts 1 & 2* (Nov 23, 2026), Goodfire's *Interpreting Inkling 2 Mini* (Nov 20, 2026), Deus Experiments' *Chantless* (Nov 2026), and all 12 closest 2025–2026 arXiv full texts.

## 1. Anchor Protocol (*Plato's Key*, Hazy Research, Nov 25, 2026)
- **Public artifacts:** Blog post only (no arXiv paper, no GitHub repo, no dataset file released as of Nov 26, 2026).
- **Models:** 12 base dense LLMs across 8 families (1.5B–27B). Reference pairs: `Llama-3.1-8B → Qwen2.5-7B` (`35%` rotated / `57%` self-swap), `Gemma-2-9B → Qwen2.5-7B` (`43%` / `59%`), `Gemma-2-9B → Llama-3.1-8B` (`41%` / `51%`), `Llama-3.1-8B → Gemma-2-9B` (`40%` / `56%`); median `41%` vs `55%` self-swap (`73%` retention), controls `≤2.2%`, chaining `99%`, `256` PCs `74%`, dark memories `18%` recovery (`267/1,463`, controls `≤1.1%`).
- **Dataset match:** `PopQA` (`akariasai/PopQA`) has **exact 16 relations** (`capital`, `capital of`, `country`, `place of birth`, `occupation`, `sport`, `religion`, `color`, `father`, `mother`, `author`, `director`, `composer`, `producer`, `screenwriter`, `genre`), paired with `Hernandez et al. LRE` (`evandez/relations`) for mechanistic cloze cross-checks.

## 2. Full-Text Scoop-Shield Matrix (12 Adjacent Papers)

| Paper | What It Moves / Aligns | Mechanism | Cross-Family LLMs? | Causal Absent-Fact Test? | Why KEYGRAFT Is Uncontested |
|---|---|---|---|---|---|
| **Dravid et al.** (`2606.03990`, *Rosetta Neurons*) | Pretrained MLP neuron activations | Mutual top-$k$ Pearson correlation (no rotation, no weights) | Yes | No | Purely correlational; never tests causal portability or Procrustes $R$. |
| **Atlas-Alignment** (`2510.27413`) | Gemma-2-2B SAE features $\to$ subject MLP/resid activations | Row-norm Orthogonal Procrustes for retrieval & steering | Yes | No | Fits direct SAE$\to$MLP activation map for steering; zero weight transplantation, zero test of residual $R$ inducing neuron portability, zero absent-fact test. |
| **Theseus** (`2602.12952`) | Fine-tuned weight deltas $\Delta W$ | Two-sided Procrustes sandwich $P_{\text{out}}\Delta W_A P_{\text{in}}^\top$ | No (ViT / T5 only) | No | Requires fine-tune $\Delta W$ and hidden-space Procrustes $P_{\text{mid}}$; no cross-family decoder LLMs, no pretrained neurons, no absent facts. |
| **Li & Shen** (`2606.23607`) | Full-model weight symmetries for LMC | Gradient-based dual matching | No (identical arch only) | No | Explicitly lists heterogeneous architectures as open limitation (App. A). |
| **Sweeney** (`2606.31963`, NeurIPS 2026) | Residual signed-permutation gauge $B_d$ | Hungarian matching (same-base descendants) | No (cross-gen fails) | No | Same-base discrete $B_d$ only; App. E.1 notes FFN hidden units are invariant to residual gauge. |
| **ARM** (`2601.07309`) | Fine-tuned MLP neurons (index overwrite) | None (same-base identical index copy) | No (Sec. 6 excludes) | No | Requires homologous same-base checkpoints; zero geometric alignment. |
| **McCann** (`2605.24577`) | Residual SAEs & steering vectors | Orthogonal Procrustes across random seeds | No (Pythia-70M seeds) | No | Same architecture, activation steering only, zero MLP weight grafting. |
| **APM** (`2608.13596`) | Structured weight slicing + micro-interp ($\alpha\le 0.08$) | Magnitude pruning (no rotation/alignment) | No (Qwen2.5 only) | No | Same family/tokenizer, no alignment, no factual neuron transplantation. |
| **Zhou et al.** (`2608.27115`) | Residual activations across monolingual 125M models | Procrustes + span activation patching | Yes (125M) | No (30 shared facts) | Activation patching on shared facts only; zero MLP neuron or weight tests. |
| **Wenzel** (`2607.14103`) | Residual/SAE activations for agent comm | Procrustes on 50–140 anchors | Yes (8B/7B) | No | Activation channel only; zero neuron basis or weight grafting. |
| **Öz et al.** (`2502.06849`) | Pruned vision ensemble neurons | Copy + post-graft fine-tuning | No (vision) | No | Same-arch vision ensembles with fine-tuning. |
| **Hazy Research** (`2607.10034`, *MLPs are Hebbians*) | Synthetically constructed fact-storing MLP | Closed-form Hebbian construction (1 model) | No | Synthetic only | Single-model theoretical ally; does not extract or graft pretrained cross-family neurons. |

## 3. Uncontested Niche
**0/12 papers** test whether *Plato's Key*'s residual-stream rotation $(R, s)$ (a) queries the same recipient MLP neurons & MoE experts (Phase 1, including resolving the *Plato's Key* vs. *Anthropic Part 1 App. D* subject-vs-answer localization collision), or (b) enables zero-gradient **weight-level transplantation of pretrained MLP neurons** across distinct LLM families on **genuinely absent facts** (failing all 3 dark-memory checks), pitted head-to-head against `Q_{2\Pi}`-rotated hidden coordinates and rank-share-matched SVD (Phase 2).

## 4. Spectral Symmetry & Statistical Origin (`arXiv:2602.15029`, Karkada et al., Jun 2026)
- **Full title:** *Symmetry in language statistics shapes the geometry of model representations* (Dhruva Karkada, Daniel J. Korchinski, Andres Nava, Matthieu Wyart, Yasaman Bahri).
- **Bridge to KEYGRAFT:** Proves that natural-language PMI factorization $\hat{\mathbf{W}}\hat{\mathbf{W}}^\top = \mathbf{M}^\star_{\text{top-}d}$ is unique up to a right-orthogonal transformation $R \in O(d)$ (deriving *Plato's Key*'s orthogonal Procrustes map & `256`-PC plateau from $O(N)$ collective eigenvalues + $\lambda_n \sim n^{-2}$ decay + Theorem 5 Kronecker orthogonality of continuous & binary attribute subspaces), AND shows helper-based collective reconstruction under missing direct co-occurrences (mathematical mechanism of dark-memory unlocking).
- **Direct testable prediction added to `analyze.py`:** Splits PopQA-16 along an orthogonal **Spectral-Symmetry axis** (`S1` continuous/macroscopic attributes incl. `Type-II` litmus `genre` vs. `S2` idiosyncratic 1-to-1 bindings incl. `Type-I` litmus `father`/`mother`), predicting high `pca256/full` retention, stronger dark-memory unlocking, and low-rank subspace (`svd_matched_rank_share`) competitiveness on `S1`, versus sharp `pca256` collapse and either sparse-neuron advantage (`A1`) or Davis–Kahan key-mixing breakdown (`B2`) on `S2`.

## 5. Additional Verified 2026 Citations & Experimental Hooks (Updated 2026-11-26)
- **Precision Novelty Claim:** Always state our Phase 2 claim precisely as **"zero-gradient Procrustes-rotated MLP weight transplantation on strictly verified absent facts, tested against basis-rotated ($Q_{2\Pi}$) and rank-share-matched SVD controls"** — cleanly distinguishing from:
  - **Transport and Merge (`arXiv:2602.05495`, Cui et al., Feb 2026):** Training-free cross-family OT blending ($\alpha \approx 0.05\text{--}0.15$) into existing target neurons (`Qwen2.5-7B → LLaMA-3-1B`, MMLU subsets `0.34 vs 0.32`); zero Procrustes rotation, no standalone donor modules, no absent-fact test, no $Q_{2\Pi}$/rank-share SVD controls.
  - **ARIADNE (`2610.32581`), Cross-LoRA (`2508.05232`), CNT (`2603.18449`), `2609.02404`, `2609.32821`, `2510.01706`:** None test cross-family Procrustes anatomy inside pretrained MoE routers, causal missing-neuron rescue vs $Q_{2\Pi}$, `Type-I/II × pos × depth` resolution vs Anthropic App. D, or Procrustes-rotated standalone SwiGLU grafts on strictly absent facts.
  - **Live speed signal:** `8W9aG/openinterpretability#6819` (posted Nov 25, 2026) proposes literally our E1.5 question (Procrustes-rotated `W_down` matching vs neuron-by-neuron) with zero results yet.
- **Bonus Experimental Hooks Folded Into KEYGRAFT:**
  - **Entity Cells (`arXiv:2604.01404`, Yona et al., Apr 2026):** Found single-neuron PopQA fact cells in `Qwen2.5-7B` base in **Layers 0–5** — ensure `POOL_VAL` / Phase 1–2 sweeps include early layers `L1–L5` alongside the `15–45%` band.
  - **Goodfire MoE definition (Nov 10, 2026):** Report Phase 1 E1.2 within-expert neuron metrics for BOTH unweighted `a_B` (primary, decoupling router weights) AND Goodfire's router-weighted `a_B * w_router`.

---

## 6. Post-Wave `v5–v8.1` Literature Reconciliation (Updated 2026-11-29)

Every additional reference introduced during `v5–v8.1` (`THEORY_SYNTHESIS.md`) is logged below alongside its exact boundary relative to `KEYGRAFT`:

- **SwiGLU Gate-vs-Up Asymmetry & Odd–Even SiLU Algebra:**
  - **Jantsch (`2603.19742`)**, **Dam (`2610.39068`)**, **Breslow (`2606.22172`):** Analyze SwiGLU gating selectivity and role separation within single models; none test causal cross-family Procrustes key-swap gate clamping (`G10` vs write-norm-matched `G01_norm_matched`) or the bulk-vs-causal double dissociation (`ratio_mse < 1` vs `+11.4..+40.0 pp`).
  - **Shi & Fu (`2608.06631`)**, **Theiss et al. (`2609.39078`):** Develop odd–even SiLU decompositions; `KEYGRAFT` builds on this algebra to derive the flat-RMS variance-overshoot threshold $\mathcal{R}_{\text{mse}}^{\text{odd}}(\text{flat}) = 1 - \frac{1-\gamma_1}{1-\rho_g}$ and test the within-model quantile-bin $\gamma_1(B)$ sweep (`Block A1`).
- **Neuron Basis Privilege & Gradient Attribution:**
  - **Gurnee et al. (Jul 2026, *J-lens*)**, **Arora (`2601.22594`)**, **Makelov (`2311.17030`)**, **Anthropic (Nov 23, 2026)**, **Goodfire (Nov 10, 2026):** Establish Jacobian/gradient neuron reading and single-model basis privilege; `KEYGRAFT` (`EXP-9A`, `Block B`) demonstrates the split between blind forward-deficit (`|Δm|`) native privilege vs write-norm-matched 5-layer `J-Lens` (`3/4` PopQA + OOD null, `1/4` PopQA `+3.71 pp, Holm p = 0.0470`).
- **Cross-Model Alignment, Plaquette Holonomy & Pullback Fisher Geometry:**
  - ***MATCHA* (`2610.09058`)**, **Grant & Wang (`2610.17117`)**, **Sevetlidis & Pavlidis (`2601.21653`)**, **Bhattacharya & Kolli (`2607.18348`)**, **Oskin (`2608.10251`):** Study cross-model subspace alignment and residual geometry; `KEYGRAFT` evaluates joint `R_joint` retention ratios (alongside raw held-out cosines `0.12–0.46`) and 4-edge inter-model plaquette holonomy (`8/8` at `n_fit=2,000 < d`; `1` pair at full rank `n_fit=5,000`).
  - ***FishBack* (`2605.17231`, Wang et al.)** & ***AlphaEdit* (`2410.02355`):** Characterize anisotropic pullback Fisher curvature and nullspace-constrained editing; `KEYGRAFT` applies anisotropic Fisher curvature to explain the `12/12` `blend`-vs-`add` shrinkage double-reversal (`perm p = 9.999e-5`, `10,000` draws).
- **Selective Activation Gating Baselines:**
  - ***CAST* (`2409.05907`)**, ***EnSToM* (`2505.16526`)**, ***HELIX* (`2602.17691`)**, ***Spherical* (`2602.08169`)**, ***GAPS* (`2609.01878`):** Prior conditional/entropy-gated activation steering methods; `KEYGRAFT`'s `POOL_FIT` entropy gating in `EXP-9B` is explicitly framed as a zero-leakage baseline built on this family, not a novel gating method.
