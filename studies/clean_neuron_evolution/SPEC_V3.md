# Pre-Registration Specification V3 (`SPEC_V3.md`)

**Status:** FROZEN v3.0 (supersedes `SPEC_V2.md`; incorporates all 6 verified bug fixes and 5 structural upgrades from the 4-auditor 3-model-family clean-context review).

---

## 1. Six Mandatory Bug Fixes Enforced Globally (Zero Cross-Script Drift)

All models run through ONE canonical script (`experiments/run_evolution_audit.py`) with identical mathematical definitions:
1. **Matched Feature Space for Rotated Controls (`ward_rot`):** Both real poles and Haar-random rotated virtual neurons ($R_\ell \in O(d_{\text{mlp}})$) are Ward-clustered in the **exact same orthogonalized residual space `h_perp`** at `t_final` (zero trajectory-space fallback!).
2. **Full-Rank `fp64` Procrustes + Held-Out `R²` Gate:** `n_cal >= max(2400, 3 * d_model)` (`12,288` tokens for `d_model = 4096`; `2,400` for `d_model = 768`) drawn strictly from `D_select`. Assert held-out Procrustes alignment `R²` on `D_eval` (reported explicitly; gate `R² > 0.85` on post-warmup pairs).
3. **Matched Post-Warmup Token Budgets + Angular Shapley:** Evaluate primary early→final evolution at matched post-warmup training fractions (**`5% → 100%`** primary, plus `2% → 100%` and `10% → 100%` sensitivity—never `0.06%` warmup!). Report BOTH raw `fp32` Shapley AND **radial-scale-invariant angular Shapley** (evaluating `f(W, h / ||h||)` and z-scored activations) so Post-Norm radial contraction cannot mask directional weight alignment. Compute counterfactuals in `fp64` so closure error `< 1e-10`.
4. **Exact Pole Alignment, OLMo Post-Norm Attribution, Bounded Nulls & Statistical Resolution:**
   - Strict pole-ID alignment across `mode_births`, `delta_dt_log`, `birth_minus_ctrl`, and bootstrap doc IDs (assert identical lengths & IDs).
   - OLMo-2/3 upstream driver attribution includes `post_feedforward_layernorm` (verified by `a * grad` vs. exact ablation Spearman `ρ > 0.90`).
   - Random-neuron null `i_null` normalized by `mean(|a_clean|)` (bounded, zero near-zero denominator blowups).
   - Off-token null ablates a **true random non-firing token** (`|a| < median(|a|)`) in the same sequence (gate: max `< 0.01` KL).
   - Consistent `0.5` tie handling on `b_real` everywhere; consistent `9`-token KL horizon `[t*, t*+8]`; `b_real` and twins both evaluated on `D_eval`.
   - `n_twin_draws = 2000` (min `p = 1/2001 = 5e-4`) so BH-FDR at `q = 0.05` and `q = 0.01` has genuine rejection power.
5. **Exact 3-Factor `BPR_kl` Decomposition (Codex Haar-Fisher Law + Matched-Norm Ablation):**
   - Compare matched cohorts (`48 real` vs. `48 rotated`, identical selection rule, 3 rotation seeds, hierarchical CIs).
   - Decompose `BPR_kl` into:
     - **F1 (Peak Activation Energy / Kurtosis):** `E[(a·e_j)^2] / E[(a·r)^2]`
     - **F2 (Write-Vector Norm):** `||w_out,j||^2 / ||W_out r||^2`
     - **F3 (Matched-Norm Circuit Alignment):** Fixed-norm directional intervention `δy = ε ŵ_out,j` vs. `ε (W_out r)/||W_out r||` at identical `||δy|| = ε`, plus Codex's analytical Haar-Fisher prediction `(||a||^2 tr(M) + 2 a^T M a) / (2 d (d+2))`.
6. **Large-Corpus Discovery (`~2M` tokens at `t_final`) + Stratified Panels + Adaptive $K$:**
   - Scan **8,000–10,000 deduplicated docs (`~1.5M–2.0M` tokens) ONCE at `t_final`** (3-way doc-disjoint split: `D_select` 20% / `D_cluster` 40% / `D_eval` 40%, `<= 1` tok/doc) so top-48 exemplars represent the **top `0.5%–1.5%` of documents** (not top 20%!), then replay earlier checkpoints only on the compact harvested documents!
   - Stratify into **Rare / High-Kurtosis Top-1% Tail** vs. **Probability-Sampled Bulk** (and on `Pythia-160M`, audit **ALL 14/14** Lang Gao `RG` neurons in causal ablations!).
   - Adaptive $K \in \{1..6\}$ via held-out OOS silhouette/ARI (separating $K=1$ monosemantic from $K \ge 2$ multi-mode).
   - Fix lineage regression to contrast **same-neuron mode pairs (`1`) vs. unrelated-neuron matched-frequency pairs (`0`)** (`N >= 160` pairs).

---

## 2. Five-Phase Execution & Verification Gates

- **Phase 1 (CPU):** Fix all bugs, build `experiments/run_evolution_audit.py`, and pass **`tests/test_planted_mechanisms.py`** proving high detection power on planted `H_RG` and low FPR on planted `H_SP`, `H_ALIGN`, `H_GEO`, pure rotation, and pure scaling.
- **Phase 2–3 (Spot A100-80GB):** Run canonical `run_evolution_audit.py` across **5 models**: `Pythia-160M`, `Pythia-6.9B`, `OLMo-1-7B` (Pre-LN SwiGLU), `OLMo-2-1124-7B`, `OLMo-3-1025-7B`.
- **Phase 4 (Spot A100-80GB):** Controlled **2×2 small-model factorial** (`{Pre-LN, Post-Norm} × {GELU, SwiGLU}`, 2 seeds/cell = 8 models) + **Direct Counterfactual Historical-Causation Replay** (removing ancestor-mode exposure during training to test whether descendant acquisition causally depends on ancestor recruitment).
- **Phase 5 (CPU):** Minimal solvable 2-layer Zipfian toy model (`experiments/toy_theory.py`), V3 publication figures, `THEORY_SYNTHESIS.md` (v3.0), `RESULTS.md` (V3), **0 running GPUs**, and a final dry parity audit.
