# When Are Neurons "Already Clean"? Intervention Identification, Padding Artifacts, and Architectural Confounders in Basis-Privilege Ablations

**Manuscript — Paper B (Intervention Identification, Padding Artifacts, and Architectural Confounders in Basis-Privilege Ablations)**  
*Every ratio, confidence interval, variance share, identity-control residual, and diagnostic count reported in this manuscript is computed directly from the persisted pure-`fp32` V6-Exp4 JSON artifact (`results/v6/v6_exp4_e1_intervention_identification.json`) and hardened V5.2 / legacy P1–P2 anchors (`results/v5_2/v5_2_e1_law1_hardened.json`, `results/v5_2/v5_2_e2_domain_and_padding_bridge.json`, `results/v5/p1/p1_attn_frozen_killswitch.json`, `results/v5/p2/`, `results/v5/p4/p4_synthetic_4layer.json`, `results/v4/v4_haar_fisher_theorem.json`). All V6 and V5.2 forward passes execute in strict `fp32` with TF32 disabled (`allow_tf32=False`) and `fp64` KL, norm, bisection, and ANOVA reductions; legacy 4-layer `bf16` census and kill-switch rows are explicitly badged `[Legacy 4L]`.*

---

## Abstract

Bulk neuron-ablation comparisons—ablating the lowest-magnitude $q = 92.2\%$ of multilayer perceptron (MLP) coordinates in the native neuron basis versus a random orthogonal rotation and comparing output KL divergence (`rot/nat KL`)—have become a central empirical test of whether transformer MLP neurons are "already clean" (privileged) or merely arbitrary linear projections of a superposed representation. We show that **the magnitude, sign, and pretraining trajectory of bulk-ablation ratios are not invariant properties of a model's neurons, but can be manufactured, inverted, or erased by six concrete measurement confounders**: (1) unmatched residual-stream write energy, (2) unequal perturbation dose in non-quadratic Post-RMSNorm architectures, (3) cross-token write allocation and mean-shift cancellation between `zero` and `cond_mean` ablation, (4) multi-layer simultaneous compounding and legacy instrumentation drift, (5) evaluation-support right-padding artifacts and invalid $\Delta\%\text{NLL}$ ratios under native NLL inversions, and (6) architectural confounders including Biased-GELU bulk mean floors (confounded across an `8.33×` Peak LR range) and Sparse MoE `87.5%` router-zero denominators.

Using a pure-`fp32` 6-arm residual-write identification suite (`V6-Exp4`) across `OLMo-3-7B` (`4` pretraining checkpoints), `Pythia-6.9B` (`4` checkpoints), a matched `1L`/`4L` `Pythia-160M` bridge, and a matched `1L`/`4L` `OLMoE-1B-7B` vs. dense 7B bridge, paired with hardened `V5.2` 3-domain/padding controls (`E2`) and bounded early-training controls (`P1`/`P4`), we establish four main findings. First, once rotated perturbations match native **residual-stream write** inside the same dose regime (`FS-PostNormEM` on `OLMo-3-7B`; `FS-WriteEM` on `Pythia-6.9B`), raw `16–20×` early-pretraining peaks collapse (`OLMo-3` `step4000` `cond_mean` `18.05× → 0.856×`; `step28000` `zero` `19.94× → 0.547×`), and at end-of-pretraining **both dense 7B models fall below unity on average** (`OLMo-3` `0.648×` `zero`, `0.753×` `cond_mean`; `Pythia-6.9B` `0.694×` `zero`, `0.910×` `cond_mean` in 1L `MoL`, replicated in simultaneous `4L`), meaning native bulk ablation causes *more* damage per unit residual write on average—while concealing per-layer reversals (e.g., `OLMo-3` `L20 = 1.211×`) and modest retained `Pythia-6.9B` `WriteEM` pretraining humps (`step2000` `zero` `1.350×`, `peak/final = 1.944×`). Second, `OLMo-3-7B` is strongly non-quadratic at full dose—raw `zero` `rot/nat` flips sign across $\alpha \in \{0.25, 0.50, 1.00\}$ (`0.86× → 1.11× → 3.18×`)—and controlled sensitivity contrasts across 8 native arms show that opposite signs of `cond_mean / zero` (`4.17×` on `OLMo-3` vs. `0.141×` on `Pythia-6.9B`) respond differently to per-token post-norm write allocation (`0.826×` on `OLMo-3`, where the lowest-norm token quintile carries `57–95%` of excess KL) versus global pre-norm write matching (`0.684×` on `Pythia-6.9B`), leaving an explicit unexplained direction-dependent, temporal, and nonlinear remainder. Third, our matched pure-`fp32` `Pythia-160M` bridge yields `8.32×` (1L) and `16.08×` (4L) raw `cond_mean`—both moving near unity under `WriteEM`, with `1L` slightly below unity (`0.930× [0.889, 0.972]`) and `4L` wide/inconclusive (`1.23× [0.635, 1.823]`)—**refuting** our own earlier V5.2 hypothesis that legacy `1.64×` arose from 4-layer compounding. Fourth, we isolate a causal right-padding collapse (`0.972× → 1.655×` RoM; `24.1%` scored pads carry `82%` [`cal:real`] to `84%` [`cal:all`] of native zero KL), show `48/48` clean 3-domain cells contain `14/48` native NLL inversions and an `L12` code reversal (`0.542×`), and resolve `OLMoE-1B-7B`'s `205.0×` 4L layer-wide KL ratio (`5,922.5×` legacy $\Delta\text{NLL}$) down to `1.069× [1.003, 1.136]` (`IE_haar` `1.202× [1.114, 1.289]`) under matched summed routed-expert write. We synthesize these findings into an actionable **6-Point Measurement Protocol** illustrated across five concrete same-metric (`KL`) discovery artifacts.

---

## 1. Introduction

A central question in mechanistic interpretability is whether individual MLP neurons in trained language models already constitute a causally privileged, sparse computational basis—or whether interpretable features reside primarily in linear combinations recovered by sparse autoencoders (SAEs) and transcoders. Recent work arguing that native neurons are "already clean" or competitive with dictionary-learning bases (Cammarata / Goodfire, 2026; Arora et al., 2026; Shabalin & Piotrowski, 2026; Yamins & Nayebi, 2026) relies heavily on **bulk basis-privilege ablations**: zero- or mean-ablating a large low-magnitude quantile (commonly $q = 92.2\%$) of MLP coordinates in the native neuron basis versus an orthogonal rotation $Q \in O(d_{\text{mlp}})$, and interpreting $\mathcal{R} = \text{KL}_{\text{rot}} / \text{KL}_{\text{nat}} > 1$ as causal evidence that the native basis is privileged. Conversely, critiques from superposition, circuit-evaluation, and training-dynamics perspectives (Elhage et al., 2022; Gao, 2026; Schaeffer, 2026; Lang Gao & Bogatyy, 2026; Makelov et al., 2024; Hernanz, 2026) question whether bulk ablation ratios measure true mechanistic alignment, sparse energy concentration, or optimization/recipe confounders.

In parallel, developmental studies of basis formation have begun to uncover stark dissociations across model subspaces. Tracking cross-seed axis alignment in the *residual stream* across 29 Pythia checkpoints (`14M–410M`), de Varda et al. (2026) observe near-zero alignment at initialization (`0.003`, $p = 0.13$) followed by monotonic late strengthening, while Li et al. (2025) characterize macroscopic residual-stream covariance phases (`RankMe`, $\alpha$-ReQ) across `OLMo-2` and `Pythia`. Yet in *MLP neuron space*, naive count-matched bulk-ablation ratios already measure `1.55×–3.88×` at random initialization (`step0`), surge to `18–20×` early in pretraining, invert below `1.0×` on `Pythia 410M–12B` under zero-ablation, collapse to `~1.0×` on right-padded math prompts, and explode to `205×` KL (`5,922.5×` $\Delta\text{NLL}$) on Sparse MoE models.

**Thesis.** Before deciding *whether* MLP neurons are basis-privileged, the field must solve an **intervention identification** problem. Because native activations have heavier tails, nonzero bulk means, and architecture-specific normalization/routing than orthogonally rotated activations, matching only the *count* of ablated coordinates ($q = 92.2\%$) compares perturbations of wildly different residual-stream write norms, effective doses, and token-level allocations. Across dense SwiGLU (`OLMo-3-7B`, `OLMo-1-7B`, `OLMo-2-1B`), dense Biased-GELU (`Pythia 70M–12B`), and Sparse MoE (`OLMoE-1B-7B`), we show that six concrete confounders control the magnitude, sign, and pretraining trajectory of bulk-ablation ratios—and that correcting them reverses several prominent naive readings (including multiple hypotheses from our own earlier V5/V5.2 drafts).

**Contributions.**
1. **Residual-Write Intervention Identification & Non-Quadratic Dose Curves (§2–§3, Table 1, Fig. 1):** We introduce a 6-arm pure-`fp32` identification ladder culminating in fixed-support pre-norm (`FS-WriteEM`) and exact post-RMSNorm (`FS-PostNormEM`) residual-write matching plus sub-unit dose curves ($\alpha \in \{0.25, 0.50, 1.00\}$). Matching residual write collapses initialization artifacts and early SwiGLU peaks (`18.05× → 0.856×`), leaves both converged dense 7B models below unity on average (`0.648–0.910×`) while exposing layer-specific reversals and genuine modest `Pythia-6.9B` `WriteEM` humps, and proves that quadratic Haar-Fisher theory fails on `OLMo-3-7B` at full dose.
2. **Controlled Sensitivity Contrasts for Opposite-Sign `cond_mean / zero` Anomalies (§3.3, Fig. 1B):** Across 8 controlled native sensitivity interventions on both `OLMo-3-7B` (`cond/zero = 4.17×`) and `Pythia-6.9B` (`0.141×`), we show that out-of-sample calibration mean drift explains neither sign; per-token post-norm write allocation removes `OLMo-3`'s amplification (`0.826×`, with the lowest-norm token quintile carrying `57–95%` of excess KL), whereas global pre-norm write matching closes `32.8%–92.3%` of `Pythia`'s raw gap to unity (`0.684×`), leaving an explicit unexplained direction-dependent, temporal, and nonlinear remainder.
3. **Evaluation-Support, Scale/Peak-LR, and MoE-vs-Dense Confounder Dissection (§4, Tables 2–3, Figs. 2–3):** We isolate a causal 2×2 right-padding artifact (`0.972× → 1.655×` RoM; `24.1%` scored pads carry `82%–84%` of native zero KL), audit `48/48` clean single-layer 3-domain cells (`14/48` native NLL inversions; `L12` MBPP reversal `0.542×`), expose the `8.33×` Peak LR confounder across `Pythia 70M–12B` (`ρ_S(zero KL, Peak LR) = +0.93`), and execute a matched pure-`fp32` 1L/4L `OLMoE-1B-7B` vs. dense 7B bridge (`LW` `205.0× → 1.069×`, `IE_haar` `3.17× → 1.202×` vs. dense `4L` `0.637–0.881×`).
4. **Scientific Self-Correction & Actionable 6-Point Measurement Protocol (§3.4, §5–§6, Table 4, Fig. 4):** We explicitly retract V5.2's depth-only explanation of `Pythia-160M`'s legacy `1.64×` collapse (matched pure-`fp32` 4L is `16.08×`), audit a bounded 512-step attention-frozen control (`1,365×` smaller token budget than Pythia `step512`, negative native $\Delta\%\text{NLL}$), and codify a **6-Point Measurement Protocol** demonstrated across five same-metric (`KL`) discovery stabilization pairs.

---

## 2. Formal Setup, Quadratic Haar-Fisher Theory & Hygiene Boundary

### 2.1 Bulk Basis-Privilege Ablations and the 6-Arm Identification Ladder

Consider an MLP sublayer at depth $\ell$ mapping residual-stream input $h_\tau \in \mathbb{R}^{d_{\text{model}}}$ at token $\tau \in \{0, \dots, T_{\text{scored}}-1\}$ to post-nonlinearity neuron activations $a_\tau \in \mathbb{R}^{d_{\text{mlp}}}$ and pre-norm residual write $y_\tau = W_{\text{down}} a_\tau \in \mathbb{R}^{d_{\text{model}}}$, followed by a post-MLP normalization map $\mathcal{N}_\ell(\cdot)$ (`Post-RMSNorm` on `OLMo-3-7B`, identity $\mathcal{N}_\ell = \mathrm{id}$ on Pre-LN `Pythia` and `OLMoE`). Given an orthogonal basis matrix $Q \in O(d_{\text{mlp}})$ ($Q = I$ for native neurons; $Q \sim \text{Haar}(O(d_{\text{mlp}}))$ for dense rotations, or a 3-stage randomized FWHT for MoE layer-wide controls), rotated coordinates are $z_\tau = Q^\top a_\tau$.

For bulk quantile $q = 0.922$ and intervention mode $m \in \{\text{zero}, \text{cond\_mean}, \text{uncond\_mean}\}$, let $M \in \{0, 1\}^{T_{\text{scored}} \times d_{\text{mlp}}}$ select the exact bottom $k = \operatorname{round}(q \cdot T_{\text{scored}} d_{\text{mlp}})$ coordinate entries by magnitude $|z_{\tau,j}|$ across the scored evaluation set (`max |Δfrac| = 0.0`). On masked entries, `zero` sets $\tilde{z}_{\tau,j} = 0$, `cond_mean` sets $\tilde{z}_{\tau,j} = \mu_j^{\text{bulk}} = \mathbb{E}_{\text{cal}}[z_j \mid |z_j| < \tau_j]$ (fitted on a disjoint calibration split), and `uncond_mean` sets $\tilde{z}_{\tau,j} = \mathbb{E}_{\text{cal}}[z_j]$. Mapping back to neuron space yields the activation perturbation $\delta a_\tau = Q (\tilde{z}_\tau - z_\tau)$, pre-norm residual write perturbation $\delta y_\tau = W_{\text{down}} \delta a_\tau$, and post-norm residual write perturbation:
$$\delta r_\tau(\alpha) = \mathcal{N}_\ell\!\left(y_\tau + \alpha\,\delta y_\tau\right) - \mathcal{N}_\ell(y_\tau).$$
For any scalar or per-token scale $\alpha > 0$, the outcome is exact next-token forward KL divergence $\text{KL}(p_{\text{clean}} \Vert p_{\text{abl}})$ averaged over scored tokens (`0..190`), and the basis-privilege ratio is $\mathcal{R} = \text{KL}_{\text{rot}} / \text{KL}_{\text{nat}}$.

Because count-matched rotated ablations remove strictly more activation energy than heavy-tailed native ablations ($F_1^{\text{rem}} = \lVert \delta a_{\text{nat}} \rVert_F^2 / \lVert \delta a_{\text{rot}} \rVert_F^2 < 1$), we evaluate a **6-arm identification ladder** in `V6-Exp4`:
1. **`rot_raw`:** Exact count-matched rotated ablation at $\alpha = 1.0$.
2. **`rot_EM_prefix` (Legacy V5.2 support-changing prefix):** Shrinks the rotated mask prefix $k_{\text{energy}} \le k$ so $\lVert \delta a_{\text{rot}} \rVert_F^2 = \lVert \delta a_{\text{nat}} \rVert_F^2$. Because shrinking $k_{\text{energy}}$ changes mask support and ablated fraction (e.g., from `0.922` to `0.595`), it confounds energy matching with support size.
3. **`rot_FS_ActEM` (Fixed-support activation energy match):** Fixes the exact $q = 92.2\%$ rotated mask $M$ and rescales $\delta a_{\text{rot}} \mapsto \alpha_{\text{act}} \delta a_{\text{rot}}$ so $\lVert \alpha_{\text{act}} \delta a_{\text{rot}} \rVert_F^2 = \lVert \delta a_{\text{nat}} \rVert_F^2$.
4. **`rot_FS_WriteEM` (Fixed-support pre-norm residual-write match):** Rescales $\delta a_{\text{rot}} \mapsto \alpha_{\text{write}} \delta a_{\text{rot}}$ so $\lVert W_{\text{down}} (\alpha_{\text{write}} \delta a_{\text{rot}}) \rVert_F^2 = \lVert W_{\text{down}} \delta a_{\text{nat}} \rVert_F^2$ (exact to $\le 4.4 \times 10^{-16}$ relative error). On Pre-LN models (`Pythia`, `OLMoE`), $\mathcal{N}_\ell = \mathrm{id}$, so `FS-WriteEM` is the exact residual-write match.
5. **`rot_FS_PostNormEM` (Exact Post-RMSNorm residual-write match):** On Post-RMSNorm `OLMo-3-7B`, solves $\sum_\tau \lVert \delta r_\tau^{\text{rot}}(\alpha) \rVert_2^2 = \sum_\tau \lVert \delta r_\tau^{\text{nat}}(1) \rVert_2^2$ via dense pre-scan on $[0, 16]$ (locating the smallest crossing bracket for the non-monotone RMSNorm map) followed by 60-step `fp64` bisection (exact to $\le 10^{-12}$ relative error).
6. **`PerTok` (`rot_FS_PostNormEM_PerTok` / `rot_FS_WriteEM_PerTok`):** Matches $\lVert \delta r_\tau^{\text{rot}}(\alpha_\tau) \rVert_2 = \lVert \delta r_\tau^{\text{nat}}(1) \rVert_2$ independently at every scored token $\tau$. Crucially, if no crossing bracket exists in $[0, 16]$ for any token, the cell is explicitly flagged `no_bracket_in_search` (`does_not_count`) rather than silently saturated or declared mathematically unreachable.

### 2.2 Quadratic Haar-Fisher Theory and Its Exact Breakdown Boundary

For a fixed activation vector $a \in \mathbb{R}^d$, symmetric positive-semidefinite local KL curvature matrix $M \in \mathbb{R}^{d \times d}$, and Haar-uniform direction $q \sim \text{Haar}(S^{d-1})$, the exact quadratic Haar-Fisher expectation is:
$$\mathbb{E}_{q \sim \text{Haar}(S^{d-1})}\!\left[\tfrac{1}{2}(a^\top q)^2 (q^\top M q)\right] = \frac{\lVert a \rVert_2^2\,\operatorname{tr}(M) + 2\,a^\top M a}{2\,d(d+2)}, \qquad \widehat{\text{BPR}}_{\text{KL}}^{\text{quad}} = \frac{(d+2)\sum_{j=1}^d a_j^2 M_{jj}}{\lVert a \rVert_2^2\,\operatorname{tr}(M) + 2\,a^\top M a}.$$
We numerically verify this identity in `results/v4/v4_haar_fisher_theorem.json` (`max_rel_err = 0.00825 < 0.01`, `all_pass = true` across $d \in \{32, 128, 512\}$, three PSD curvature regimes, and `20,000` Haar draws).

However, **two strict boundaries** prevent applying this formula uncritically to bulk ablations:
1. **Finite-dose breakdown:** Under quadratic perturbation theory, scaling any perturbation by $\alpha$ scales KL by $\alpha^2$, leaving $\mathcal{R}(\alpha)$ invariant to $\alpha$. In §3.2 we show that while `Pythia-6.9B` is near-quadratic, `OLMo-3-7B` violates quadratic scaling dramatically at full dose ($\alpha = 1.00$), flipping the very sign of raw `zero` `rot/nat` between $\alpha = 0.25$ and $\alpha = 1.00$.
2. **No marginal factorization of finite BPR:** Empirical marginal ratios $F_1(q)$ (activation energy), $F_2$ (output norm), and $F_3(q)$ (unit-norm KL sensitivity) are marginal diagnostics only—their product $F_1 \cdot F_2 \cdot F_3$ omits activation–norm–curvature covariances and diverges from finite $\text{BPR}_{\text{imm}}$ by `1.5×–112×` in the `top 1%` bin (up to `235×` in `top 7.8%`, e.g., `Pythia-70M` `top 1%`: `1.077×` vs. `120.84`).

### 2.3 Precision, Support, Execution, and Statistical Hygiene

- **Pure `fp32` / `fp64` & Identity Gates:** All `V6-Exp4` and `V5.2` runs disable TF32 (`allow_tf32=False`), run model forwards and hooks in `fp32`, and accumulate KL (`log_softmax(logits.to(float64))`), norms, QR rotations, bisection, and ANOVA in `fp64`. Across `V6-Exp4`, **all `248/248` identity controls pass** (zero-ablation of $\emptyset$ with $Q Q^\top$ round-trip): max dense KL is `7.30e-8` (`4.22e-10` across all 7B checkpoints, `7.30e-8` on `Pythia-160M`, passing the `1e-7` dense gate) and max MoE KL is `1.044e-7` (`IE_haar`, `L2`, `k=1`, passing the MoE-specific `1e-6` gate from commit `9225e566c`; discrete spikes around `5e-8` and `1.04e-7` are consistent with—though not directly verified as—rare top-$k$ routing boundary flips and remain $>1,000\times$ below the smallest native KL). Zero `NaN`/`Inf` values occur across all `1,238,279` audited floats.
- **Residual-Write Estimand & Honest Suffix-Parity Fallback:** To avoid unverified fast-path drift, `V6-Exp4` tests cached-suffix execution against full forward passes at every layer (`44` checks). **`30/44` suffix-parity checks failed** the strict `1e-6` KL tolerance (especially in late checkpoints where tiny upstream precision differences amplify) and cleanly disabled suffix execution, falling back to full forward passes injecting `y + W_down δa`. No reported number uses a failed shortcut; the reported estimand is directly the full-pass residual-write perturbation.
- **Exact `191`-Token Scored Support, `191-vs-192` Audit & Position-0 Diagnostic:** Packed WikiText-103 evaluation uses `30` calibration articles and `31` disjoint evaluation articles (`64` blocks × `192` tokens, `0` pads, `0` article overlap). Because next-token prediction scores positions `0..190` (`191` tokens, `12,224` scored tokens total), `V6-Exp4` fits masks, means, energies, and scales strictly on those `191` tokens. Auditing `191` vs. legacy `192` on `OLMo-3-7B` final (`rot_k = 0`) confirms small differences (not bit-exact): max raw-ratio shift `0.0034` (`L12 zero`: `2.8133` vs. `2.8099`) and max `EM_prefix` shift `0.0022` (`L12 cond_mean`: `0.3937` vs. `0.3915`). We also log `kl_no_pos0` excluding position `0` **from scoring only** (position `0` remains intervened upon and can affect later tokens; inputs use `add_special_tokens=False`, so position `0` is not necessarily a BOS token). Most ratios shift by $\le 0.03$, and neither sign of the `cond/zero` anomaly disappears (§3.3).
- **Approximate Joint Uncertainty (`MoL` vs. `4L`):** Because `31` evaluation articles (`64` blocks) and $K = 5$ rotations both contribute variance, we report **approximate** two-way crossed random-effects ANOVA with Satterthwaite $t$-intervals (`layer-aware` independent rotations per layer for 1L mean-of-layer ratios `MoL`; `tuple-aware` whole rotation tuples for simultaneous `4L`), alongside layer-aware/tuple-aware bootstraps. All CIs are conditional on fitted calibration statistics and probe layers (excluding calibration-fitting and training-seed uncertainty, with no simultaneous coverage guarantee). Because reselected `peak/final` ratios are $\ge 1$ by construction, we report fixed-peak intervals transparently.

---

## 3. Intervention Identification, Dose Regimes & Pretraining Trajectories

![Figure 1: Residual-write 6-arm intervention identification on OLMo-3-7B and Pythia-6.9B, and 8-arm controlled sensitivity contrasts probing both signs of cond_mean/zero](figures/paper_b_fig1.png)

*Figure 1. **Panel A1–A2:** Six-arm pure-`fp32` pretraining trajectories (`MoL rot/nat KL`, `191` scored tokens, $\pm 95\%$ approximate joint Satterthwaite CIs) for `OLMo-3-7B` (`L4, 12, 20, 28`) and `Pythia-6.9B` (`L4, 12, 20, 28`). Raw count-matched early peaks (`16–20×` on `OLMo-3-7B`; `10.6×` `cond_mean` on `Pythia-6.9B`) collapse once residual-stream write is matched (`FS-PostNormEM` on `OLMo-3`; `FS-WriteEM` on `Pythia`), placing both converged 7B models below unity on average while `Pythia-6.9B` retains modest `WriteEM` pretraining humps (invalid `OLMo-3` final `cond_mean` rotated `PerTok` is excluded). **Panel B:** Eight native controlled sensitivity contrasts (`KL(contrast) / KL(zero)`) at convergence across `OLMo-3-7B` (orange, `cal = 4.17×`) and `Pythia-6.9B` (blue, `cal = 0.141×`), with per-layer dots (`L4, 12, 20, 28`).*

### 3.1 Six-Arm Pure-`fp32` Trajectories: Rule Dependence, Layer Reversals & Retained Pythia Humps

Table 1 reports the complete 6-arm identification trajectories across all four checkpoints of `OLMo-3-7B` (`stage1-step0, 4000, 28000, 1413814`) and `Pythia-6.9B` (`step0, 512, 2000, 143000`). Note that on `Pythia-6.9B`, post-MLP normalization is identity, so `FS-PostNormEM` equals `FS-WriteEM` rather than being a separate solve.

**Table 1 — Six-Arm Pure-`fp32` Intervention Identification Across Pretraining (`V6-Exp4`, 1L `MoL rot/nat KL`, Exact `191`-Token Support):**

| Model / Checkpoint | Mode | `Raw` | `EM_prefix` | `FS_ActEM` | `FS_WriteEM` | `FS_PostNormEM` | `PerTok` | Primary Matched 95% Satt. CI |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `OLMo-3` / `step0` | `zero` | `3.639` | `0.961` | `0.725` | `0.726` | **`0.973`** | — | `[0.969, 0.976]` |
| `OLMo-3` / `step0` | `cond_mean` | `3.678` | `0.984` | `0.766` | `0.766` | **`1.002`** | — | `[0.999, 1.006]` |
| `OLMo-3` / `step4000` | `zero` | `16.366` | `1.367` | `0.210` | `0.175` | **`0.659`** | — | `[0.623, 0.696]` |
| `OLMo-3` / `step4000` | `cond_mean` | `18.051` | `1.811` | `0.337` | `0.277` | **`0.856`** | — | `[0.830, 0.883]` |
| `OLMo-3` / `step28000` | `zero` | `19.945` | `2.046` | `0.142` | `0.138` | **`0.547`** | — | `[0.519, 0.574]` |
| `OLMo-3` / `step28000` | `cond_mean` | `14.078` | `2.564` | `0.585` | `0.537` | **`0.938`** | — | `[0.894, 0.981]` |
| `OLMo-3` / `final` | `zero` | `3.179` | `1.441` | `0.356` | `0.247` | **`0.648`** | `0.853` | `[0.567, 0.730]` |
| `OLMo-3` / `final` | `cond_mean` | `1.187` | `0.851` | `0.658` | `0.643` | **`0.753`** | **`invalid`**\* | `[0.723, 0.783]` |
| `Pythia-6.9B` / `step0` | `zero` | `1.665` | `0.981` | `1.016` | **`1.013`** | `=Write` | `1.013` | `[1.010, 1.016]` |
| `Pythia-6.9B` / `step0` | `cond_mean` | `1.547` | `1.014` | `1.009` | **`1.009`** | `=Write` | `1.008` | `[1.008, 1.010]` |
| `Pythia-6.9B` / `step512` | `zero` | `2.197` | `0.841` | `1.088` | **`1.009`** | `=Write` | `1.013` | `[1.002, 1.015]` |
| `Pythia-6.9B` / `step512` | `cond_mean` | `2.339` | `1.236` | `1.212` | **`1.126`** | `=Write` | `1.130` | `[1.120, 1.132]` |
| `Pythia-6.9B` / `step2000` | `zero` | `0.517` | `0.057` | `0.093` | **`1.350`** | `=Write` | `1.370` | `[1.326, 1.374]` |
| `Pythia-6.9B` / `step2000` | `cond_mean` | `10.606` | `0.891` | `1.233` | **`0.910`** | `=Write` | `0.923` | `[0.896, 0.924]` |
| `Pythia-6.9B` / `final` | `zero` | `0.773` | `0.297` | `0.399` | **`0.694`** | `=Write` | `0.636` | `[0.680, 0.708]` |
| `Pythia-6.9B` / `final` | `cond_mean` | `4.183` | `0.628` | `0.852` | **`0.910`** | `=Write` | `0.966` | `[0.888, 0.932]` |

*\*`OLMo-3` final `cond_mean` `rot_FS_PostNormEM_PerTok` failed to bracket a crossing root in $[0, 16]$ on `15` cells (all `5` rotations at `L4` [`271–272 / 12,224` tokens], `L12` [`103–105`], and `L20` [`85`], i.e., `0.7%–2.2%` of tokens), marked `no_bracket_in_search` (`does_not_count`; NOT proven mathematically unreachable). The invalid aggregate MoL is excluded; only valid `L28 = 1.042` counts. Primary matched CI is `FS_PostNormEM` for `OLMo-3` and `FS_WriteEM` for `Pythia-6.9B`.*

Five empirical conclusions emerge directly from Table 1:

1. **Same-model initialization stabilization depends on the matching rule:** Comparing within the exact same model (`OLMo-3-7B step0`, never pooling `OLMo-2-1B`'s `3.880×` against `OLMo-3-7B`'s `1.002×`), raw count-matched initialization ratios (`3.639×` `zero`, `3.678×` `cond_mean`) collapse close to unity under `FS-PostNormEM` (`0.973× [0.969, 0.976]` and `1.002× [0.999, 1.006]`), while `FS-ActEM` and `FS-WriteEM` yield `0.725–0.766×`. (Separately, within `V5.2-E1` `OLMo-2-1B step0`, `cond_mean` shifts `3.880× → 0.994×` under `EM_prefix`.) On `Pythia-6.9B step0`, `FS-WriteEM` yields `1.013×` (`zero`) and `1.009×` (`cond_mean`). Because `ActEM`/`WriteEM` deviate sharply from `1.0` on Post-RMSNorm `OLMo-3`, unity at initialization is rule-dependent rather than a claim of exact isotropy.
2. **"Matched" is not one quantity—name the rule every time:** At `OLMo-3-7B` final `zero`, the ratio spans a **`5.8×` range** across matching rules: `EM_prefix = 1.441×`, `FS_ActEM = 0.356×`, `FS_WriteEM = 0.247×`, `FS_PostNormEM = 0.648×`, and `PerTok = 0.853×`. Reporting an unqualified "energy-matched ratio" is therefore ambiguous.
3. **Both dense 7B models fall below unity at convergence under residual-write matching, while `MoL` conceals layer reversals:** At convergence, `OLMo-3-7B` `FS-PostNormEM` is `0.648× [0.567, 0.730]` (`zero`) and `0.753× [0.723, 0.783]` (`cond_mean`), and `Pythia-6.9B` `FS-WriteEM` is `0.694× [0.680, 0.708]` (`zero`) and `0.910× [0.888, 0.932]` (`cond_mean`)—meaning native bulk ablation inflicts *more* KL per unit residual write on average than a matched rotated bulk ablation. Crucially, aggregate `MoL` hides opposite per-layer behavior: at `OLMo-3-7B` final `cond_mean`, per-layer `FS-PostNormEM` across `L4, L12, L20, L28` is **`[0.513, 0.328, 1.211, 0.959]`** (`L20` exceeds `1.0`), and on `Pythia-6.9B` final `cond_mean`, `FS-WriteEM` is **`[1.203, 1.058, 0.611, 0.768]`** (`L4, L12 > 1.0` while `L20, L28 < 1.0`; full per-layer tables in Appendix A2).
4. **Residual-write matching does *not* universally erase pretraining humps:** While `OLMo-3-7B`'s dramatic raw `16.37–19.94×` (`zero`) and `18.05×` (`cond_mean`) early peaks vanish below unity under `FS-PostNormEM`, **`Pythia-6.9B` `FS-WriteEM` retains genuine modest pretraining humps**: `zero` peaks at `step2000` (`1.350×`, fixed `peak/final = 1.944×`, joint-bootstrap 95% CI `[1.897, 1.992]`) and `cond_mean` peaks at `step512` (`1.126×`, fixed `peak/final = 1.237× [1.208, 1.267]`).
5. **Invalid rotated `PerTok` cells are flagged, not pooled:** Because `OLMo-3` final `cond_mean` `rot_FS_PostNormEM_PerTok` failed to bracket in $[0, 16]$ for `0.7%–2.2%` of tokens across all `5` rotations at `L4, L12, L20` (`15` invalid cells), we exclude `L4, L12, L20` and the invalid aggregate MoL, reporting only valid `L28 = 1.042`.

### 3.2 Dose-Curve Audit: Breakdown of Quadratic Theory on `OLMo-3-7B`

To test whether finite-step nonlinearity distorts full-dose ($\alpha = 1.00$) comparisons, `V6-Exp4` evaluates native and matched-write rotated ablations across $\alpha \in \{0.25, 0.50, 1.00\}$ at convergence on both 7B models (all dose matches valid, `0` bracket failures):

- **`OLMo-3-7B` final (non-quadratic regime):** Native `zero` KL grows super-quadratically (`0.000638 → 0.002831 → 0.017237`, a `27.0×` jump over a `16×` $\alpha^2$ step), while native `cond_mean` KL grows sub-quadratically (`0.019587 → 0.037227 → 0.065877`). Consequently, **raw `zero` `rot/nat` flips sign with dose** (`0.862× → 1.110× → 3.179×`) and native `cond/zero` falls **`28.59× → 12.64× → 4.17×`** (confirming that the `2.45–5.98×` per-layer range holds *only* at $\alpha = 1.00$). Quadratic Haar-Fisher perturbation theory therefore does **not** apply to `OLMo-3` at full dose. Yet under exact `FS-PostNormEM` write matching within each dose, `rot/nat` stays consistently below unity across all three doses: **`0.719 / 0.735 / 0.648×`** (`zero`) and **`0.858 / 0.748 / 0.753×`** (`cond_mean`; pre-norm `WriteEM` triples `0.234 / 0.247 / 0.247×` and `0.634 / 0.620 / 0.643×`).
- **`Pythia-6.9B` final (near-quadratic `cond_mean`; modest upward dose drift on `zero`):** Native `cond_mean` scales almost quadratically (`0.000494 → 0.001915 → 0.007351`, `14.9×` over a `16×` $\alpha^2$ step) with flat `FS-WriteEM` ratios across all three doses (**`0.915 / 0.909 / 0.910×`**), while native `zero` (`0.004984 → 0.017467 → 0.060942`, `12.2×`) shows a modest sub-quadratic departure with `FS-WriteEM` drifting upward by `+18%` across dose (**`0.587 / 0.616 / 0.694×`**).

### 3.3 Controlled Sensitivity Contrasts for Both Signs of Native `cond_mean / zero`

At convergence ($\alpha = 1.00$), replacing native `zero`-ablation with `cond_mean`-ablation produces **opposite signs** across the two 7B architectures: on `OLMo-3-7B`, `cond_mean` *amplifies* native KL by **`4.17× [3.65, 4.86]`** (`L4, 12, 20, 28 = [3.69, 5.98, 2.45, 4.54]`), whereas on `Pythia-6.9B`, `cond_mean` *suppresses* native KL to **`0.141× [0.135, 0.148]`** (`[0.180, 0.064, 0.124, 0.196]`). Neither sign is a position-0 artifact: excluding position `0` from scoring leaves `OLMo-3` at `2.450–6.001×` and `Pythia-6.9B` at `0.053–0.192×`.

To probe both signs without claiming an additive causal decomposition, `V6-Exp4` runs **8 controlled native sensitivity contrasts** (all reported relative to native `zero` KL; Figure 1B, full per-layer breakdown in Appendix A2):
1. **Out-of-sample mean drift (`xfit_mu`, `oracle_eval`):** Replacing calibration means with 5-fold article-cross-fitted means (`OLMo-3`: `4.52×`; `Pythia`: `0.143×`) or oracle evaluation means (`4.44×`; `0.142×`) removes **none** of either anomaly.
2. **Global write matching (`scaled_write`, `scaled_postnorm`):** On `OLMo-3`, rescaling native `cond_mean` to match native `zero`'s global pre-norm (`4.46×`) or post-RMSNorm (`4.32×`) write energy leaves the amplification completely intact (`[3.87, 6.15, 2.53, 4.74]` per layer). On `Pythia-6.9B`, however, global pre-norm write matching jumps from `0.141×` to **`0.684× [0.667, 0.702]`** (`[0.449, 0.927, 0.704, 0.654]`), descriptively closing `32.8%, 92.3%, 66.2%, 56.9%` of the raw gap to `1.0` across layers (`~77%` on a log scale).
3. **Per-token write allocation (`pertok` — 100% valid native solve):** Matching `cond_mean` to `zero`'s post-norm write *at every token* removes and slightly reverses `OLMo-3`'s positive anomaly: **`0.826× [0.770, 0.880]`** (`[0.901, 0.981, 0.645, 0.776]`). On `OLMo-3`, token-norm quintile diagnostics show that the lowest-activation-norm fifth of tokens (`Q1`) carries **`57.3%–95.2%`** of total `cond - zero` excess KL (`L4: 72.3%`, `L12: 59.7%`, `L20: 57.3%`, `L28: 95.2%`). Thus the supported conclusion is that `OLMo-3`'s amplification is driven by the **allocation of post-norm write across tokens** (with low-norm-token RMSNorm gain amplification as an inferred mechanism). On `Pythia-6.9B`, `pertok` yields `0.543×` (`[0.458, 0.674, 0.464, 0.577]`), leaving a substantial residual gap below `1.0`.
4. **Permuted-mean direction control (`perm_mu`, $K=3$) & DC-only (`dc_only`):** Adding `+m ⊙ μ_perm` rescaled to `nat_cond`'s write yields `4.99×` pre-norm / `5.06×` post-norm on `OLMo-3` (`[3.20, 7.68, 4.49, 4.87]` post-norm) while preserving `31%–48%` of write cancellation, showing that `OLMo-3`'s amplification **does not require $\mu$'s exact neuron-space direction**. Crucially, on `Pythia-6.9B`, `perm_mu` (`0.147×`) preserves `92%–99.5%` of the original write cancellation—making it nearly the same intervention and therefore **uninformative as a direction test on Pythia** (Pythia's mean-direction question remains untested). Pure DC injection (`dc_only = +m ⊙ μ_cal`) produces `2.92×` (`OLMo-3`) and `1.44×` (`Pythia-6.9B`).
5. **Unexplained remainder:** Because these eight arms are separate sensitivity interventions—not an orthogonal additive decomposition—substantial layer-dependent gaps (`0.645–0.981×` on `OLMo-3` `pertok`, `0.458–0.674×` on `Pythia` `pertok`) remain an explicit **unexplained direction-dependent, temporal, and nonlinear remainder**.

### 3.4 Uncertainty Decomposition (V5.2 vs. V6) & Retraction of `Pythia-160M` 4L Collapse

- **Rotation vs. article variance (separating V5.2 from V6):** In our earlier `V5.2-E1` anchor at `OLMo-3 step28000 EM-zero`, across-rotation SD was `0.1301` (`SE = 0.0582`), nearly matching the article-bootstrap SE (`0.0589`, ~50% of total variance)—driven largely by one outlying `L20` rotation (`4.86`). Under `V6-Exp4`'s independent-layer `MoL` ANOVA (`MoL = 2.046 [1.916, 2.176]`), rotation SE is `0.0261` versus article SE `0.0597`, giving joint SE `0.0640` (`df = 32.2`) and variance shares **`83.4%` article / `11.1%` rotation / `5.5%` interaction**. With $K = 5$ rotations, the exact rotation variance share is poorly determined across draws, underscoring why reporting article-only CIs understates uncertainty whenever a single rotation outlier occurs.
- **Refutation and retraction of `Pythia-160M` "4L compounding collapse":** Legacy V5 reported `1.644×` for 4-layer simultaneous `Pythia-160M` `step143000` `cond_mean`, whereas hardened single-layer `V5.2-E1` gave `8.378×`, leading V5.2 to hypothesize that the drop was caused by 4-layer simultaneous compounding. Our matched pure-`fp32` `V6-Exp4` `Pythia-160M` bridge (`L2, 5, 8, 10`, $K = 5$, `step512` & `step143000`; full table in Appendix A3) **directly refutes that hypothesis**: at `step143000`, raw `cond_mean` is **`8.319× [5.606, 11.032]`** in `1L` and **`16.081× [6.032, 26.129]`** in simultaneous `4L` (strongly outlier-sensitive: dropping the top 4 of 64 blocks reduces 4L raw to `7.29×`, median block `6.03×`). Under `FS-WriteEM`, both 1L and 4L drop dramatically toward unity—with `1L` remaining slightly below unity (**`0.930× [0.889, 0.972]`**) and `4L` wide and inconclusive (**`1.229× [0.635, 1.823]`**, with all three final 4L WriteEM CIs—`zero`, `cond_mean`, `uncond_mean`—spanning `1.0`, though too wide to establish equivalence). We therefore **retract** the V5.2 depth-compounding explanation: because the legacy `1.644×` run simultaneously changed dtype (`bf16`), rotation count ($K = 1$), corpus slice (`NLL 4.25` vs. `3.58`), in-sample evaluation means, and count matching (`0.9125` native vs. `0.9303` rotated), the exact source of legacy `1.644×` is not isolated.

---

## 4. Evaluation-Support & Architectural Confounders

### 4.1 Right-Padding Collapse & Three-Domain Single-Layer Depth Audit (`V5.2-E2`)

![Figure 2: 2x2 evaluation-support padding bridge on GSM8K and 3-domain single-layer depth audit across WikiText, GSM8K, and MBPP](figures/paper_b_fig2.png)

*Figure 2. **Panel A:** 2×2 right-padding causal bridge on `GSM8K` (`24.1%` eval pads, `21.8%` cal pads, `OLMo-3-7B Base` & `RL-Zero-Math`, `RoM ± 95%` cluster-bootstrap CI). Scoring pad positions collapses `zero`-ablation RoM from `1.66×` to `0.97×` (`1L`) / `0.92×` (`4L`), whereas `cond_mean` resists collapse (`2.18× → 1.59×`). **Panel B1–B2:** Clean single-layer pure-`fp32` 3-domain depth audit (`48/48` gate pass) exposing `14/48` native NLL inversions (red circles, all at `L4`/`L12`) and an `L12` `MBPP` `cond_mean` reversal (`0.542×` Base / `0.517×` RL-Zero).*

Early math-domain atlases reported `~1.0×` zero-ablation ratios on GSM8K, inviting the mistaken conclusion that MLP neurons lose basis privilege on mathematical reasoning. `V5.2-E2` resolves this via two pure-`fp32` suites (`Table 2`):
1. **Part B — 2×2 Right-Padding Causal Bridge (`GSM8K`, unpacked single problems, `64` cal / `64` eval problems [`17` cal and `13` eval truncated at `192` tokens], `21.8%` cal pads, `24.1%` eval pads):** Crossing calibration support (`real` vs. `all`) × scored token support (`real` vs. `all`) under both unmasked and attention-masked forwards proves exact masking parity (`arm1` vs. `arm1b` bitwise `0.0` on real tokens; `arm0` vs. `arm1` max native KL diff `2.46e-5` Base / `1.30e-5` RL). **Scoring pad tokens—not calibrating on them—causes zero-ablation collapse**: Base `zero` `RoM` drops from **`1.655× [1.555, 1.758]`** (`real/real`) to **`0.972×`** (`all/all` unmasked) and **`0.928×`** (`all/all` masked; all pad-scored cells span `0.93–1.07×` zero vs. `1.57–1.80×` `cond_mean`), because the `24.1%` pad tokens carry **`81.6%` (`cal:real`) to `84.1%` (`cal:all`) of native zero KL**. Contaminating calibration alone (`all/real`) does not collapse the ratio (`1.690×` unmasked / `1.793×` masked). Crucially, the collapse is also estimator-dependent: corresponding `MoL` shifts `1.894× → 1.255×` rather than `~1.0×` because `L4` (`0.72×`) dominates `RoM`.
2. **Part A — Clean 3-Domain Single-Layer Audit (`OLMo-3-7B Base` & `OLMo-3.1-7B-RL-Zero-Math`, `L4, 12, 20, 28`, $K=3$, `0` pads, `64` packed blocks × `192` tokens):** All **`48/48` layer cells** pass exact-count and identity gates (`worst_cell_abs_frac_diff = 0.0`, `worst_identity_kl = 1.84e-11`). Count-matched 4-layer `RoM` exceeds `1.0` across pretraining text (`D_pre`: WikiText-103), math (`D_math`: GSM8K), and code (`D_code`: MBPP), changing by at most `3.4%` under `RL-Zero-Math` (`RL/Base = 0.966–0.996`). Note that Part A's clean packed `D_math` baseline (`3.411×`) uses global thresholds on packed blocks and is distinct from Part B's unpacked per-neuron-threshold baseline (`1.655×`). Two severe methodological hazards emerge even on spotless zero-pad corpora:
   - **`14/48` native NLL inversions:** Ablating the native bottom `92.2%` slightly *lowers* evaluation NLL in `14/48` layer cells (`8` zero, `6` `cond_mean`, all at `L4`/`L12`, e.g. `D_math` `L4` `-0.830%`), invalidating raw $\Delta\%\text{NLL}$ ratios.
   - **Layer-specific domain reversal:** On `D_code` (`MBPP`) at `L12`, `cond_mean` reverses cleanly below unity (**`0.542×`** Base / **`0.517×`** RL-Zero; `EM-cond = 0.309× / 0.293×`), pulling the aggregate `D_code` `EM-cond` `RoM` below `1.0` (`0.941×` Base / `0.909×` RL-Zero).

**Table 2 — Causal 2×2 Right-Padding Bridge (`E2` Part B) and Clean 3-Domain Single-Layer Audit (`E2` Part A, Pure-`fp32` 4-Layer `RoM`):**

| Benchmark & Condition (`OLMo-3-7B Base` / `RL-Zero`) | `zero` (Base / RL) | `cond_mean` (Base / RL) | Key Diagnostic & Estimand Note |
|---|---:|---:|---|
| *Part B (`GSM8K` 2×2 Bridge, `24.1%` eval pads)* | | | |
| `cal: real / score: real` (Clean unpacked baseline) | **`1.655` / `1.626`** | `2.179` / `2.089` | Base zero CI `[1.555, 1.758]` (`RoM`); `MoL = 1.894` |
| `cal: all / score: real` (Pad-contaminated cal only) | `1.690` / `1.650` | `2.259` / `2.199` | Masked: `1.793 / 1.796` zero; no collapse |
| `cal: real / score: all` (Pads scored, unmasked) | **`1.025` / `1.070`** | `1.606` / `1.598` | Masked: `1.010 / 1.064` zero; pads = `81.6%` native zero KL |
| `cal: all / score: all` (Both contaminated, unmasked) | **`0.972` / `1.001`** | `1.587` / `1.569` | Masked: `0.928 / 0.976`; pads = `84.1%` native zero KL (`MoL = 1.255`) |
| `cal: all / score: all` (Simultaneous 4L, `[Legacy 4L]`) | **`0.916` / `0.960`** | `1.477` / `1.510` | `uncond_mean`: `1.343 / 1.392` |
| *Part A (Clean Packed `pad=0`, `48/48` Pass)* | | | *`EM-zero` / `EM-cond` RoM (Base)* |
| `D_pre` (WikiText-103, `30/31` articles) | `4.094` / `3.983` | `1.926` / `1.892` | `EM`: `1.844` / `1.239`; `RL/Base = 0.973 / 0.982` |
| `D_math` (GSM8K, `117/114` problems) | `3.411` / `3.356` | `2.231` / `2.194` | `EM`: `1.447` / `1.115`; native NLL inversions at `L4`/`L12` |
| `D_code` (MBPP, `198/200` problems) | `4.494` / `4.476` | `1.392` / `1.345` | `EM`: `1.466` / **`0.941`**; `L12 cond` **`0.542 / 0.517`** |

### 4.2 Biased-GELU Scale / Peak-LR Confounder & Matched 1L/4L MoE-vs-Dense Bridge

![Figure 3: Biased-GELU scale and Peak-LR confounder across Pythia 70M-12B, and matched pure-fp32 1L/4L MoE-vs-Dense bridge](figures/paper_b_fig3.png)

*Figure 3. **Panel A (`[Legacy 4L]`):** Across `Pythia 70M–12B`, zero-ablation KL ratios invert below `1.0×` at `410M` (`N* ≈ 405M`) as bulk mean-floor energy $\rho_{\text{mean}}^{\text{bulk}}$ rises (`0.694 → 1.403`), while mean-ablation stays `> 1×` across all 6 scales. Crucially, published Peak LR drops `8.33×` across the same sweep (`1e-3 → 1.2e-4`, $\rho_S(\text{zero KL}, \text{Peak LR}) = +0.93$), confounding scale with learning rate; `OLMo-1-7B` (Pre-LN SwiGLU, $\rho_{\text{mean}} = 0.015$) decouples zero-centered gating from Post-Norm. **Panel B (`V6-Exp4` pure-`fp32`):** Matched `1L` and simultaneous `4L` `OLMoE-1B-7B` (`IE_haar`, `IE_fwht`, `LW_fwht`) versus matched simultaneous `4L` dense 7B (`OLMo-3-7B`, `Pythia-6.9B`) on exact `191`-token KL.*

#### Biased-GELU Mean Floors and the `8.33×` Peak-LR Confounder (`[Legacy 4L]`)
For bulk zero-ablation, the bulk mean-floor energy ratio $\rho_{\text{mean}}^{\text{bulk}} = \lVert \mu_{\text{bulk}} \rVert_2^2 / \mathbb{E}[\lVert a_{\text{bulk}} - \mu_{\text{bulk}} \rVert_2^2]$ governs whether zeroing native coordinates injects a coherent rank-1 mean shift $-W_{\text{down}}\mu_{\text{bulk}}$. Table 3A compiles our 9-model end-of-pretraining legacy 4-layer census (`[Legacy 4L]`: mixed `bf16` forwards, evaluation-fitted means, and calibration count mismatch up to `0.0287` on `Pythia-1.4B`—strictly historical/descriptive). Across `Pythia 70M → 12B`, zero-ablation inverts below `1.0×` at `410M` (`0.981×` KL / `0.946×` NLL) as $\rho_{\text{mean}}^{\text{bulk}}$ jumps from `0.862` (`160M`) to `1.357` (`410M`), while switching to mean-ablation restores `> 1×` native advantage across all 6 scales (`1.11×–2.56×` KL; `1.77×–7.34×` NLL). `OLMo-1-7B` (Pre-LN SwiGLU, $\rho_{\text{mean}}^{\text{bulk}} = 0.015$, `4.14×` KL) confirms that zero-centered SwiGLU avoids the Biased-GELU floor even without Post-Norm.

Crucially, however, **scale and Peak LR are severely confounded** across Pythia (`8.33×` Peak LR spread: `1e-3 → 1.2e-4`, per Biderman et al., 2023). Following Hernanz (2026)—who proves higher Peak LR sharply reduces MLP circuit neuron counts at matched loss—we compute exact 6-model Spearman rank correlations: $\rho_S(\rho_{\text{mean}}^{\text{bulk}}, \text{zero KL}) = -0.543$ (`-0.54`) and $\rho_S(\rho_{\text{mean}}^{\text{bulk}}, \text{zero }\Delta\text{NLL}) = -0.600$ (`-0.60`), whereas **$\rho_S(\text{zero KL}, \text{Peak LR}) = +0.928$ (`+0.93`)** (`+0.986` for zero $\Delta\text{NLL}$). Accordingly, we **do not** fit a parametric scaling curve (e.g., a 4-parameter Hill fit on 6 confounded points) and treat $\rho_{\text{mean}}^{\text{bulk}}$ as a major contributor entangled with Peak LR.

**Table 3A — Historical 9-Model Architectural & Scale Census (`[Legacy 4L]`, Simultaneous 4-Layer `q = 92.2%`, Descriptive Only):**

| Model (`[Legacy 4L]`) | Arch | Params $N$ | Published Peak LR | $\rho_{\text{mean}}^{\text{bulk}}$ | Zero `rot/nat` NLL / KL | Mean `rot/nat` NLL / KL | Max $\lvert\Delta\text{frac}\rvert$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Pythia-70M` | Pre-LN GELU | `70M` | `1.0e-3` | `0.694` | `2.009×` / `1.235×` | `2.299×` / `1.112×` | `0.0145` |
| `Pythia-160M` | Pre-LN GELU | `160M` | `6.0e-4` | `0.862` | `1.716×` / `1.373×` | `7.342×` / `1.644×`\* | `0.0178` |
| `Pythia-410M` | Pre-LN GELU | `405M` | `3.0e-4` | **`1.357`** | **`0.946×` / `0.981×`** | `2.682×` / `2.555×` | `0.0210` |
| `Pythia-1.4B` | Pre-LN GELU | `1.41B` | `2.0e-4` | **`1.403`** | **`0.755×` / `0.889×`** | `1.774×` / `2.259×` | `0.0287` |
| `Pythia-6.9B` | Pre-LN GELU | `6.90B` | `1.2e-4` | **`1.393`** | **`0.659×` / `0.764×`** | `3.710×` / `2.005×` | `0.0278` |
| `Pythia-12B` | Pre-LN GELU | `11.8B` | `1.2e-4` | **`1.318`** | **`0.500×` / `0.579×`** | `1.768×` / `1.341×` | `0.0219` |
| `OLMo-1-7B` | Pre-LN SwiGLU | `6.89B` | `3.0e-4` | `0.015` | `4.321×` / `4.136×` | `2.544×` / `2.746×` | `0.0051` |
| `OLMo-3-7B` | Post-Norm SwiGLU | `7.00B` | `3.0e-4` | `0.031` | `2.679×` / `3.316×` | `1.423×` / `1.465×` | `0.0136` |
| `OLMoE-1B-7B` (`LW`/`IE`) | Sparse MoE | `6.92B` (`1.3B`) | `4.0e-4` | `0.160` | **`5,922.5×`† / `148.4×`** (`IE`: `3.10× / 3.21×`) | `3.400×` / `3.480×` (`IE`: `1.82× / 1.92×`) | `0.0134` (`IE`: `0.0022`) |

*\*Legacy `Pythia-160M` `1.644×` is not reproduced under matched pure-`fp32` 4L (`16.08×`, §3.4). †Legacy `OLMoE` `5,922.5×` is a **$\Delta\text{NLL}$ ratio** generated by a near-zero native denominator (`5.09e-5`); its corresponding legacy **KL ratio** is `148.4×` (`148.36×`).*

#### Matched Pure-`fp32` 1L and Simultaneous 4L MoE-vs-Dense Bridge (`V6-Exp4`)
In `OLMoE-1B-7B-0924` (`top-8 / 64` experts), `87.5%` of layer-wide neuron entries are hard-zeroed by the router. Under layer-wide (`LW`) `q = 92.2%` ablation, native masking zeroes inactive slots first and touches only **`~37.6%` of active routed coordinates** (versus `92.2%` in intra-expert `IE` and dense models), whereas rotating across all 64 experts spreads active mass into the masked bulk—creating `326.5×` (1L) and `205.0×` (4L) raw KL ratios (`5,922.5×` legacy $\Delta\text{NLL}$).

To compare MoE and dense 7B architectures on a strictly **same-metric (`KL`), pure-`fp32`, matched-depth (`4L` simultaneous)** basis, `V6-Exp4` matches **summed routed-expert residual write** $\lVert \sum_{e \in \text{TopK}(\tau)} W_{\text{down},e}\Delta a_{\tau,e} \rVert_F$ (including cross-expert inner products) across three MoE scopes—dense-Haar intra-expert (`IE_haar`, $K=5$), 3-stage randomized FWHT intra-expert (`IE_fwht`, $K=3$, ensemble control), and 3-stage randomized FWHT layer-wide (`LW_fwht`, $K=3$)—at `L = [2, 6, 10, 14]`, directly beside simultaneous 4-layer `OLMo-3-7B` and `Pythia-6.9B` at `L = [4, 12, 20, 28]` (Table 3B; per-layer MoE breakdown in Appendix A3).

**Table 3B — Matched Simultaneous 4-Layer Pure-`fp32` MoE-vs-Dense Bridge (`V6-Exp4`, Exact `191`-Token KL Ratios):**

| Model / Scope (`4L` Simultaneous) | Mode | `Raw` | `FS_ActEM` | `FS_WriteEM` | `FS_PostNormEM` | Primary Matched 95% Satt. CI | `1L` Matched Ref |
|---|---|---:|---:|---:|---:|---|---:|
| `OLMoE` `IE_haar` ($K=5$) | `zero` | `3.172` | `1.204` | **`1.202`** | — | `[1.114, 1.289]` | `1.172` |
| `OLMoE` `IE_haar` ($K=5$) | `cond_mean` | `3.232` | `1.239` | **`1.249`** | — | `[1.161, 1.336]` | `1.235` |
| `OLMoE` `IE_fwht` ($K=3$, non-Haar) | `zero` | `3.157` | `1.199` | **`1.196`** | — | `[1.102, 1.290]` | `1.157` |
| `OLMoE` `IE_fwht` ($K=3$, non-Haar) | `cond_mean` | `3.222` | `1.231` | **`1.243`** | — | `[1.151, 1.335]` | `1.219` |
| `OLMoE` `LW_fwht` ($K=3$, non-Haar) | `zero` | `205.012` | `1.170` | **`1.069`** | — | `[1.003, 1.136]` | `1.103` |
| `OLMoE` `LW_fwht` ($K=3$, non-Haar) | `cond_mean` | `197.076` | `1.226` | **`1.144`** | — | `[1.058, 1.229]` | `1.158` |
| `OLMo-3-7B` Dense `4L` ($K=5$) | `zero` | `3.334` | `0.367` | `0.256` | **`0.682`** | `[0.643, 0.721]` | `0.648` |
| `OLMo-3-7B` Dense `4L` ($K=5$) | `cond_mean` | `1.503` | `0.770` | `0.742` | **`0.881`** | `[0.835, 0.926]` | `0.753` |
| `Pythia-6.9B` Dense `4L` ($K=5$) | `zero` | `0.633` | `0.325` | **`0.681`** | `=Write` | `[0.665, 0.698]` | `0.694` |
| `Pythia-6.9B` Dense `4L` ($K=5$) | `cond_mean` | `3.131` | `0.599` | **`0.637`** | `=Write` | `[0.609, 0.664]` | `0.910` |

Three clear conclusions and three strict boundaries follow:
- **Exact KL-to-KL resolution:** Matching summed routed-expert write reduces `OLMoE` `4L` `LW_fwht` from `205.0×` to **`1.069× [1.003, 1.136]`** (`zero`; 1L `326.5× → 1.103×`) and `197.1×` to **`1.144× [1.058, 1.229]`** (`cond_mean`), while `IE_haar` (`3.17× → 1.202×`) and its ensemble control `IE_fwht` (`3.16× → 1.196×`) show close point agreement within `IE` (`0.005` difference on `zero`, `0.006` on `cond_mean`; no formal equivalence test or general bias bound is claimed).
- **Three mandatory boundaries:** (a) `IE_fwht` and `LW_fwht` use 3-stage randomized FWHT (not Haar); (b) `LW` masks `~37.6%` of active coordinates vs. `92.2%` in `IE`, so `LW` and `IE` remain distinct active-coordinate interventions even after write matching; and (c) while matched `OLMoE` remains modestly above unity (`1.07–1.25×`) and both matched dense 7B comparators sit below unity (`0.637–0.881×`), **with only one MoE model tested (`OLMoE-1B-7B`), this is an observed model difference rather than a general dense-vs.-MoE architectural law**.

---

## 5. Bounded Early Symmetry Breaking & Negative Mechanistic Controls

![Figure 4: Bounded 512-step attention-frozen kill-switch and 6-point protocol stabilization across 5 same-metric KL artifacts](figures/paper_b_fig4.png)

*Figure 4. **Panel A (`[Legacy 4L]`, Bounded 512-Step Scope):** Training `Pythia-160M` for `512` steps (`786,432` tokens—`1,365×` fewer tokens than official Pythia `step512`) with all `28.35M` attention `QKV`/`O` weights frozen (`max_frozen_drift = 0.0`) suppresses induction heads (`0.023` vs. `0.090`) while preserving `86.8%` of the final `mean`-ablation KL ratio (`6.75×` vs. `7.77×`), but both arms exhibit tiny absolute native KLs (`0.0026`/`0.0039`), negative native $\Delta\%\text{NLL}$ (`-0.051%`/`-0.040%`), and inverted `zero`-ablation (`< 1×`). **Panel B:** Applying our 6-Point Protocol stabilizes five concrete same-metric (`KL`) artifacts.*

### 5.1 Bounded 512-Step Attention-Frozen Kill-Switch (`[Legacy 4L]`)

To test whether early growth in raw mean-ablation `rot/nat KL` requires trainable attention parameters or induction-head emergence, we trained two matched 512-step arms from `Pythia-160M step0` (`lr = 6e-4`, `bs = 8`, `T = 192`, `1` training seed, `1` rotation, `[Legacy 4L]`; full per-step table in Appendix A4): `arm1_full` (`162.32M` trainable parameters) versus `arm2_attn_frozen` (all 48 attention `QKV` and `dense` tensors = `28.35M` parameters frozen at `step0`, verified exact `max_frozen_drift = 0.0`). At `step512`, freezing attention eliminates induction-head emergence (matched `step512` max head score `0.023` vs. `0.090`; peak `0.025` at `step128` vs. `0.136` at `step256`), yet mean-ablation `rot/nat KL` still climbs from `1.548×` to **`6.748×`** versus **`7.774×`** in full training (**`86.8%`** of final level and **`83.5%`** of gain above `step0`, with matched bulk-energy clearing `0.698` vs. `0.691`).

**Mandatory bounded scope.** Four severe caveats forbid extrapolating this pilot into a general mechanism claim: (1) **tiny absolute KLs and negative $\Delta\%\text{NLL}$**: at `step512`, native mean-ablation KL is only **`0.00257`** (`Full`) / **`0.00393`** (`Frozen`) and native $\Delta\%\text{NLL}$ is **negative** (`-0.051%` / `-0.040%`), while zero-ablation inverts below unity (`0.572×` / `0.682×`); (2) **`1,365×` token-budget gap**: each arm processes `512 × 8 × 192 = 786,432` input tokens versus official Pythia `step512`'s `512 × 2,097,152 = 1,073,741,824` tokens (**`1,365.3×`** fewer tokens); (3) **single-seed / single-rotation legacy 4L instrumentation** without residual-write matching; and (4) **no mechanistic causal overclaim**: frozen attention parameters still execute nonlinear softmax mixing over changing embeddings/residual streams, and token embeddings remain trainable. This pilot therefore establishes only that early raw mean-ablation ratio growth in a small-budget `Pythia-160M` run does not require attention parameter updates or induction heads—it does not establish a context-free, attention-linear, or purely token-level causal mechanism.

### 5.2 Synthetic Initialization Floor & Documented Negative Controls

Across 9 converged 4-layer synthetic Transformers trained on an exact-entropy Markov-Zipf grammar ($H^* = 3.4807$ nats; cell means within `0.036–0.046` nats of $H^*$, `3` seeds per architecture, `results/v5/p4/p4_synthetic_4layer.json`), `Post-Norm SwiGLU` exhibits a `1.41×` higher geometric initialization floor (`F1_init = 2.630`) than `Pre-LN GELU` (`1.859`), while learned ratios remain modest (`1.127 ± 0.008` unfrozen vs. `1.116 ± 0.016` frozen-gate, $\Delta = -0.011$), separating SwiGLU's structural initialization geometry from LLM-scale bilinear alignment. Finally, we document two negative mechanistic controls: (i) regressing $-\ln\text{Jaccard}_j$ across pretraining against local spherical-cap angular drift $(\Delta\psi/\theta)^2$ fails across all models (`Pythia-160M` $R^2 = 0.029$, `Pythia-6.9B` $R^2 = 0.055$, `OLMo-3-7B` $R^2 = 0.131$), and (ii) short-horizon ancestor-excision counterfactuals (`P4.1` synthetic and `P4.2` 400-step Pythia replay) fail to trigger their registered $\Delta\text{AUROC} \le -0.20$ gate (`-0.019` GELU, `-0.078` SwiGLU).

---

## 6. Actionable 6-Point Measurement Protocol, Related Work & Limitations

### 6.1 The 6-Point Basis-Privilege Measurement Protocol

To prevent confounders from masquerading as neuron interpretability findings, any study reporting bulk basis-privilege ablations should enforce six checks:

1. **Match Exact Residual-Stream Write—and Name the Rule Explicitly:** Always pair raw count-matched ratios with fixed-support residual-write matching (`FS-PostNormEM` for Post-RMSNorm blocks; `FS-WriteEM` where post-MLP normalization is identity). Never present support-changing `EM_prefix` or activation-only matching as equivalent to residual-write matching.
2. **Audit Sub-Unit Dose Curves & Flag Non-Bracketed Solves Honestly:** Evaluate at least $\alpha \in \{0.25, 0.50, 1.00\}$ before invoking quadratic perturbation theory. When per-token or nonlinear post-norm root-finding fails to bracket in search bounds, record `no_bracket_in_search` (`does_not_count`) and exclude invalid cells from aggregates.
3. **Separate 1L from Simultaneous 4L & Report Per-Layer Values:** Never infer single-layer dynamics from simultaneous multi-layer sweeps (or attribute historical discrepancies to depth compounding without a matched bridge), and always report per-layer values alongside `MoL`/`RoM` so aggregates cannot conceal layer sign reversals.
4. **Enforce Clean Zero-Pad Support & Use Pure-`fp32`/`fp64` KL as Primary Metric:** Enforce `pad = 0` on scored tokens, align calibration/energy statistics to exact scored positions (`191`-token support + position-0 scoring sensitivity), enforce exact count matching (`max |Δfrac| = 0.0`), and report `fp64` KL divergence plus signed $\Delta\%\text{NLL}$ rather than $\Delta\%\text{NLL}$ ratios (which explode or flip sign under native NLL inversions).
5. **Control Architectural Denominators & Training-Recipe Confounders:** Report bulk mean-floor energy $\rho_{\text{mean}}^{\text{bulk}}$ alongside published Peak LR across scale sweeps; on MoE models, separate active-coordinate `IE` from router-zero-dominated `LW`, match summed routed-expert write including cross-expert terms, and compare against matched-depth dense baselines without generalizing from a single MoE model.
6. **Report Joint Article × Rotation Uncertainty & Full Execution Provenance:** Report approximate two-way crossed ANOVA / Satterthwaite CIs (`MoL` independent rotations per layer; `4L` tuple-aware), fixed-peak vs. reselected-peak intervals, identity-control gates, suffix-parity fallbacks, and exact hardware/checkpoint SHAs.

### 6.2 Protocol Stabilization Across Five Same-Metric (`KL`) Discovery Artifacts

Table 4 (paired with Figure 4B) summarizes the direct impact of applying this protocol across the five same-metric (`KL`) discovery artifacts analyzed in §§3–4—strictly comparing same model and same KL metric before and after stabilization. Because these five cases are the discovery artifacts used to motivate the protocol rather than an independent held-out benchmark, Table 4 serves as a retrospective diagnostic synthesis rather than held-out protocol validation.

**Table 4 — Six-Point Protocol Stabilization Across Five Same-Metric (`KL`) Pure-`fp32` Discovery Artifacts:**

| # | Artifact & Confounder Diagnosed | Before (Naive / Confounded KL Ratio) | After (Stabilized KL Ratio, 95% CI) | Protocol Rule Applied & Exact Caveat |
|---:|---|---:|---:|---|
| **1** | **Init Symmetry** (`OLMo-3-7B step0`, `cond_mean` 1L MoL) | `3.678×` (raw count) | **`1.002×`** `[0.999, 1.006]` (`FS-PostNormEM`) | Rules #1–2 (`zero`: `3.639× → 0.973× [0.969, 0.976]`; rule-dependent: `ActEM`/`WriteEM` = `0.73–0.77×`; separate `OLMo-2-1B` `3.880× → 0.994×` `EM_prefix`) |
| **2** | **Early Inverted-U Peak** (`OLMo-3-7B step4000`, `cond_mean` 1L MoL) | `18.051×` (raw count) | **`0.856×`** `[0.830, 0.883]` (`FS-PostNormEM`) | Rules #1–2 (`step28000 zero`: `19.945× → 0.547×`; note `Pythia-6.9B` `WriteEM` retains modest humps `1.350×` / `1.126×`) |
| **3** | **Multi-Layer Outlier Amplification** (`Pythia-160M final`, `cond_mean` 4L) | `16.081×` `[6.03, 26.13]` (4L raw) | **`1.229×`** `[0.635, 1.823]` (`4L FS-WriteEM`) | Rules #1, #3 (`1L`: `8.319× → 0.930× [0.889, 0.972]`; legacy `1.644×` not reproduced under matched pure-`fp32` 4L) |
| **4** | **Right-Padding Collapse** (`OLMo-3-7B Base GSM8K`, `zero` 1L RoM) | `0.972×` (right-padded `all/all`) | **`1.655×`** `[1.555, 1.758]` (clean `real/real`) | Rule #4 (Part B unpacked baseline; `24.1%` pads = `81.6%–84.1%` native zero KL; Part A clean packed `D_math` = `3.411×`; `MoL` `1.255× → 1.894×`) |
| **5** | **MoE Router-Zero Denominator** (`OLMoE-1B-7B`, `zero` 4L `LW_fwht`) | `205.012×` (4L `LW` raw KL)\* | **`1.069×`** `[1.003, 1.136]` (`4L FS-WriteEM`) | Rules #1, #5 (`1L LW`: `326.5× → 1.103×`; `4L IE_haar`: `3.172× → 1.202× [1.114, 1.289]`; legacy `5,922.5×` was $\Delta\text{NLL}$, legacy KL `148.4×`) |

*\*Strictly same-metric KL-to-KL comparison; legacy `OLMoE` `5,922.5×` is excluded from the `Before` column because it mixes $\Delta\text{NLL}$ with KL.*

### 6.3 Related Work & Limitations

**Related Work.** Our protocol directly bridges the "already clean neurons" literature (Cammarata / Goodfire, 2026; Arora et al., 2026; Shabalin & Piotrowski, 2026; Yamins & Nayebi, 2026) and causal-ablation / superposition critiques (Elhage et al., 2022; Gao, 2026; Schaeffer, 2026; Lang Gao & Bogatyy, 2026; Makelov et al., 2024). It integrates Hernanz's (2026) Peak-LR confounder into multi-scale Pythia analysis, complements gated-neuron and Sparse MoE interpretability studies (Gerstner & Schütze, 2025; Ahrac et al., 2026; Zhou et al., 2026) with matched-write orthogonal rotation controls, and sharpens the space-and-metric dissociation against residual-stream dynamics (de Varda et al., 2026; Li et al., 2025; Park et al., 2025).

**Limitations.** Seven scope limits bound our claims: (1) **no planted-basis positive control**: while our write-matched protocol collapses known measurement artifacts, we have not yet validated its statistical power on a synthetic or planted-circuit model known a priori to be basis-privileged; (2) **retrospective protocol synthesis rather than independent held-out protocol validation**: Table 4 summarizes the five discovery artifacts analyzed in §§3–4 rather than an independent model family held out from protocol design; (3) **single MoE model** (`OLMoE-1B-7B`), preventing generalization of matched MoE `> 1×` vs. dense `< 1×` into an architectural law; (4) **approximate conditional CIs** over `31` articles (`64` blocks) and $K = 5$ rotations (excluding calibration-fitting and training-seed variance, leaving rotation variance share poorly determined at $K = 5$); (5) **unexplained sensitivity remainder** in native `cond_mean / zero` contrasts (and an untested direction hypothesis on `Pythia-6.9B`, where `perm_mu` preserves `92–99.5%` write cancellation); (6) **bounded legacy anchors** (single-seed/single-rotation 512-step kill-switch at `1,365×` smaller token budget, and `[Legacy 4L]` Pythia scale census); and (7) **mixed GPU hardware across `OLMo-3` trajectory shards** (`RTX PRO 6000 Blackwell Max-Q` on `step0/4000/28000` vs. `A100-SXM4-80GB` on `step1413814`, `Pythia-6.9B`, `Pythia-160M`, and `OLMoE`, mitigated by strict pure-`fp32` no-TF32 execution and `248/248` identity controls).

**Conclusion.** Bulk ablation ratios do not speak for themselves. When residual-stream write, dose regime, evaluation support, and architectural denominators are rigorously identified, naive `18–205×` signals collapse, both converged dense 7B models fall below unity on average (with layer-specific reversals), and the measurement validity of basis-privilege claims becomes empirically testable rather than an artifact of protocol choice.

---

## References

- Ahrac, S., Hochwald, N., & Geva, M. (2026). Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts. *arXiv:2605.12476*.
- Arora, A., Wu, Z., Steinhardt, J., & Schwettmann, S. (2026). Language Model Circuits Are Sparse in the Neuron Basis. *arXiv:2601.22594*.
- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., et al. (2023). Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. *ICML 2023* (*arXiv:2304.01373*).
- Bogatyy, I. (2026). Cross-model replication of the Colorado neuron and pre-LLM co-occurrence structure. Technical thread, Nov 25, 2026 (`https://x.com/ivanbogatyy/status/2125676281794908451`).
- Cammarata, N. (2026). Neural Networks Are Already Clean (working-hypothesis essay and clarifying thread, Oct 16, 2026, `https://x.com/nickcammarata/status/2111158258748813817`).
- de Varda, A. G., D'Elia, F., Tuckute, G., Fedorenko, E., & Khosla, M. (2026). Partially canonical axes in large language model representations. *arXiv:2611.26920*.
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., et al. (2022). Toy Models of Superposition. *Transformer Circuits Thread* (*arXiv:2209.10652*).
- Gao, L. (2026). Neural networks are not already clean. *LessWrong*, Oct 16, 2026 (`https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean`).
- Gao, L., Zhang, J., & Chen, X. (2026). Recursive Generalization and Superposition Are Both Right. Technical blog (`https://heartyhaven.github.io/blog/neuron-evolution/`), code (`https://github.com/HeartyHaven/neuron-evolution`), and HuggingFace dataset `LangGao/pythia-160m-neuron-evolution`, Oct 28, 2026.
- Gerstner, S., & Schütze, H. (2025). Understanding Gated Neurons in Transformers from Their Input-Output Functionality. *arXiv:2505.17936*.
- Hernanz, M. (2026). Language Model Circuits Use Fewer Neurons at Higher Learning Rates. *arXiv:2612.05505*.
- Li, M. Z., Agrawal, K. K., Ghosh, A., Teru, K. K., Santoro, A., et al. (2025). Tracing the Representation Geometry of Language Models from Pretraining to Post-training. *arXiv:2509.23024*.
- Makelov, A., Lange, G., & Nanda, N. (2024). Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching. *ICLR 2024* (*arXiv:2311.17030*).
- Park, J., Lee, T., Yoon, C., Hwang, H., & Kang, J. (2025). Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models. *arXiv:2506.19697*.
- Schaeffer, R. (2026). Scaling-law compute equivalence of a `2.9%` language-modeling loss increase under `92.2%` MoE ablation. Technical note, Nov 13, 2026 (`https://x.com/RylanSchaeffer/status/2121305746151514209`).
- Shabalin, S., & Piotrowski, M. (2026). Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise. *arXiv:2610.24521*.
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). Neurons as an Interpretable Basis. *Goodfire Research*, Nov 10, 2026 (`https://www.goodfire.com/research/neurons-as-an-interpretable-basis`).
- Yamins, D., & Nayebi, A. (2026). Contravariance Theory: Strong Alignment for Minimal Solutions to Hard Tasks. *arXiv:2607.08561*.
- Zhou, Z., Zheng, M., Song, M., Li, Q., Wang, K., et al. (2026). Understanding Mixture-of-Experts Language Models Beyond Expert Boundaries. *arXiv:2611.13975*.

---

## Technical Appendix

### Appendix A1 — Hardware, Pinned Model SHAs, Script Hashes, Identity & Suffix-Parity Audit

All `V6-Exp4` shards executed in pure `fp32` (`allow_tf32=False`, `fp64` reductions) exclusively on `NVIDIA A100-SXM4-80GB` and `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` GPUs (top-level `device_name = "cpu"` in the merged artifact reflects deterministic CPU merging of the four module shards). Dense modules (`olmo3`, `pythia6.9b`, `pythia160m_bridge`) executed entry script hash `0bbd8a8d`, while `olmoe_bridge` executed script hash `34b6adf9` (commit `9225e566c`), whose sole committed diff relaxes the MoE-only identity gate to `MOE_IDENTITY_KL_GATE = 1e-6` while keeping dense at `1e-7` after `IE_haar L2 k=1` hit `1.044e-7`.

**Table A1 — Complete `V6-Exp4` Checkpoint Provenance, Hardware, Identity Controls & Suffix-Parity Fallback Audit:**

| Module & Checkpoint | Pinned HF Commit SHA | GPU Hardware | Script Hash | Max Identity KL | Suffix Parity (`Pass / 4`) |
|---|---|---|---|---:|---|
| `olmo3` `stage1-step0` | `f129a5d178fd` | `RTX PRO 6000 Blackwell` | `0bbd8a8d` | `6.92e-12` | `4/4` (max `7.03e-8`) |
| `olmo3` `stage1-step4000` | `d3c4c15315db` | `RTX PRO 6000 Blackwell` | `0bbd8a8d` | `8.37e-12` | `1/4` (`L28` pass; `L4,12,20` full fallback) |
| `olmo3` `stage1-step28000` | `6be742c23249` | `RTX PRO 6000 Blackwell` | `0bbd8a8d` | `9.44e-12` | `0/4` (all 4 full fallback) |
| `olmo3` `stage1-step1413814` | `373bad25002f` | `A100-SXM4-80GB` | `0bbd8a8d` | `2.23e-11` | `0/4` (all 4 full fallback) |
| `pythia6.9b` `step0` | `fec06ebc54bc` | `A100-SXM4-80GB` | `0bbd8a8d` | `1.20e-11` | `4/4` (max `1.47e-7`) |
| `pythia6.9b` `step512` | `f416976e0448` | `A100-SXM4-80GB` | `0bbd8a8d` | `5.37e-12` | `3/4` (`L4` full fallback) |
| `pythia6.9b` `step2000` | `4f4977f6177d` | `A100-SXM4-80GB` | `0bbd8a8d` | `1.87e-11` | `0/4` (all 4 full fallback) |
| `pythia6.9b` `step143000` | `21bfa02e806e` | `A100-SXM4-80GB` | `0bbd8a8d` | `4.22e-10` | `0/4` (all 4 full fallback) |
| `pythia160m` `step512` | `700e8c2b860f` | `A100-SXM4-80GB` | `0bbd8a8d` | `2.01e-12` | `2/4` (`L2,8` full fallback) |
| `pythia160m` `step143000` | `b56d9bee3630` | `A100-SXM4-80GB` | `0bbd8a8d` | `7.30e-08` | `0/4` (all 4 full fallback) |
| `olmoe_bridge` `step1220000` | `811a27549703` | `A100-SXM4-80GB` | `34b6adf9` | `1.044e-7` | `0/4` (all 4 full fallback) |

*Totals: `248/248` identity controls pass (`0` failures); `30/44` suffix-parity checks failed `1e-6` KL tolerance and cleanly fell back to full forward passes injecting `y + W_down δa`. All `1,588` saved ANOVA objects reproduce from saved sequence-level arrays.*

**`191-vs-192` & Position-0 Audit Summary:** On `OLMo-3-7B` final (`rot_k = 0`), scoring `191` vs. `192` tokens changes `rot_raw` ratios by at most `0.003409` (`L12 zero`: `2.8133` vs. `2.8099`) and `rot_EM_prefix` by at most `0.002205` (`L12 cond_mean`: `0.3937` vs. `0.3915`). Excluding position `0` from scoring only (`add_special_tokens=False`, intervened upon) shifts most ratios by $\le 0.03$ (largest shift: `Pythia-6.9B` final `cond_mean` raw `4.183 → 4.38`, `EM_prefix` `0.628 → 0.692`) and leaves `cond/zero` at `2.450–6.001×` (`OLMo-3`) and `0.053–0.192×` (`Pythia-6.9B`).

---

### Appendix A2 — Full Per-Layer `OLMo-3-7B` & `Pythia-6.9B` Tables, Sensitivity Contrasts, Quintiles & Dose Curves

**Table A2.1 — Per-Layer `rot/nat KL` Ratios (`L4, L12, L20, L28`) Across All Checkpoints (`V6-Exp4`):**

| Model / Ckpt | Mode | `Raw` `[L4, L12, L20, L28]` | `FS_WriteEM` `[L4, L12, L20, L28]` | `FS_PostNormEM` `[L4, L12, L20, L28]` |
|---|---|---|---|---|
| `OLMo-3` `step0` | `zero` | `[3.731, 3.619, 3.608, 3.598]` | `[0.693, 0.723, 0.739, 0.747]` | `[0.944, 0.967, 0.984, 0.996]` |
| `OLMo-3` `step0` | `cond` | `[3.860, 3.660, 3.615, 3.579]` | `[0.769, 0.764, 0.766, 0.766]` | `[1.016, 0.998, 0.998, 0.998]` |
| `OLMo-3` `step4000` | `zero` | `[36.474, 8.993, 9.967, 10.029]` | `[0.149, 0.279, 0.153, 0.117]` | `[0.747, 0.788, 0.551, 0.551]` |
| `OLMo-3` `step4000` | `cond` | `[37.100, 9.039, 12.661, 13.403]` | `[0.300, 0.370, 0.199, 0.239]` | `[0.998, 0.910, 0.693, 0.823]` |
| `OLMo-3` `step28000` | `zero` | `[26.588, 13.867, 28.846, 10.478]` | `[0.186, 0.153, 0.142, 0.069]` | `[0.719, 0.620, 0.483, 0.364]` |
| `OLMo-3` `step28000` | `cond` | `[9.791, 7.726, 25.039, 13.755]` | `[0.851, 0.528, 0.386, 0.382]` | `[1.024, 0.902, 0.974, 0.852]` |
| `OLMo-3` `final` | `zero` | `[2.724, 2.897, 2.504, 4.592]` | `[0.151, 0.332, 0.335, 0.168]` | `[0.782, 0.744, 0.603, 0.465]` |
| `OLMo-3` `final` | `cond` | `[0.891, 0.574, 1.761, 1.523]` | `[0.377, 0.246, 1.098, 0.851]` | **`[0.513, 0.328, 1.211, 0.959]`** |
| `Pythia-6.9B` `step0` | `zero` | `[1.660, 1.680, 1.671, 1.650]` | `[1.019, 1.016, 1.014, 1.004]` | `=Write` |
| `Pythia-6.9B` `step0` | `cond` | `[1.611, 1.556, 1.523, 1.499]` | `[1.017, 1.011, 1.006, 1.001]` | `=Write` |
| `Pythia-6.9B` `step512` | `zero` | `[2.380, 2.281, 2.192, 1.934]` | `[1.046, 1.059, 1.022, 0.908]` | `=Write` |
| `Pythia-6.9B` `step512` | `cond` | `[2.473, 2.375, 2.332, 2.174]` | `[1.120, 1.136, 1.138, 1.108]` | `=Write` |
| `Pythia-6.9B` `step2000` | `zero` | `[0.546, 0.344, 0.595, 0.584]` | `[1.075, 2.078, 1.575, 0.672]` | `=Write` |
| `Pythia-6.9B` `step2000` | `cond` | `[8.685, 9.937, 9.587, 14.214]` | `[0.678, 0.885, 0.825, 1.251]` | `=Write` |
| `Pythia-6.9B` `final` | `zero` | `[0.868, 0.557, 0.612, 1.055]` | `[0.656, 0.866, 0.553, 0.704]` | `=Write` |
| `Pythia-6.9B` `final` | `cond` | `[3.357, 5.701, 3.026, 4.648]` | **`[1.203, 1.058, 0.611, 0.768]`** | `=Write` |

*Invalid rotated `PerTok` audit: on `OLMo-3` final `cond_mean`, `rot_FS_PostNormEM_PerTok` hit `no_bracket_in_search` (scale bound `16`) on `271–272 / 12,224` tokens at `L4`, `103–105` at `L12`, and `85` at `L20` across all `5` rotations (`15` invalid cells); only `L28 = 1.0424` is valid. On `OLMo-3` final `zero`, all 4 layers are valid: `[1.0017, 0.8282, 0.8309, 0.7509]` (`MoL = 0.8529`).*

**Table A2.2 — All 8 Native Sensitivity Contrasts Per Layer (`KL(contrast) / KL(zero)`, Final Checkpoints) & `Q1` Excess Share:**

| Model / Layer | `cal` | `xfit_mu` | `oracle_eval` | `scaled_write` | `scaled_postnorm` | `pertok` | `perm_mu` (pre / post) | `dc_only` | `Q1` Share of `cond - zero` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OLMo-3` / `L4` | `3.690` | `4.023` | `3.819` | `4.181` | `3.873` | **`0.901`** | `2.935 / 3.202` | `2.540` | `72.3%` |
| `OLMo-3` / `L12` | `5.984` | `7.026` | `6.962` | `6.135` | `6.153` | **`0.981`** | `7.791 / 7.683` | `3.405` | `59.7%` |
| `OLMo-3` / `L20` | `2.451` | `2.552` | `2.523` | `2.534` | `2.528` | **`0.645`** | `4.534 / 4.486` | `1.811` | `57.3%` |
| `OLMo-3` / `L28` | `4.541` | `4.465` | `4.460` | `5.006` | `4.744` | **`0.776`** | `4.707 / 4.871` | `3.909` | `95.2%` |
| **`OLMo-3` MoL** | **`4.166`** | `4.516` | `4.441` | `4.464` | `4.325` | **`0.826`** | `4.992 / 5.061` | `2.916` | `57.3%–95.2%` |
| `Pythia` / `L4` | `0.180` | `0.181` | `0.180` | **`0.449`** | `=Write` | `0.458` | `0.183 / —` | `1.079` | `16.9%` |
| `Pythia` / `L12` | `0.064` | `0.064` | `0.064` | **`0.927`** | `=Write` | `0.674` | `0.069 / —` | `1.462` | `22.1%` |
| `Pythia` / `L20` | `0.124` | `0.127` | `0.127` | **`0.704`** | `=Write` | `0.464` | `0.113 / —` | `1.096` | `26.3%` |
| `Pythia` / `L28` | `0.196` | `0.200` | `0.199` | **`0.654`** | `=Write` | `0.577` | `0.222 / —` | `2.114` | `19.9%` |
| **`Pythia` MoL** | **`0.141`** | `0.143` | `0.142` | **`0.684`** | `=Write` | `0.543` | `0.147 / —` | `1.438` | `16.9%–26.3%` |

**Table A2.3 — Sub-Unit & Full-Dose Curves (`α = 0.25 / 0.50 / 1.00`, Final Checkpoints, `MoL`):**

| Model / Mode | Native Mean KL (`0.25 / 0.50 / 1.00`) | Raw `rot/nat` (`0.25 / 0.50 / 1.00`) | Primary Matched `rot/nat` (`0.25 / 0.50 / 1.00`) |
|---|---|---|---|
| `OLMo-3` / `zero` | `0.000638 / 0.002831 / 0.017237` | **`0.862 / 1.110 / 3.179`** | **`0.719 / 0.735 / 0.648`** (`PostNormEM`) |
| `OLMo-3` / `cond_mean` | `0.019587 / 0.037227 / 0.065877` | `1.020 / 0.918 / 1.187` | **`0.858 / 0.748 / 0.753`** (`PostNormEM`) |
| `Pythia-6.9B` / `zero` | `0.004984 / 0.017467 / 0.060942` | `0.641 / 0.675 / 0.773` | **`0.587 / 0.616 / 0.694`** (`WriteEM`) |
| `Pythia-6.9B` / `cond_mean` | `0.000494 / 0.001915 / 0.007351` | `4.207 / 4.175 / 4.183` | **`0.915 / 0.909 / 0.910`** (`WriteEM`) |

---

### Appendix A3 — Full `Pythia-160M` 1L/4L Bridge & `OLMoE-1B-7B` Layerwise Tables

**Table A3.1 — Matched Pure-`fp32` `Pythia-160M` 1L vs. Simultaneous 4L Bridge (`L2, 5, 8, 10`, $K = 5$, `V6-Exp4`):**

| Checkpoint / Mode | `1L Raw` (`95% CI`) | `4L Raw` (`95% CI`) | `1L FS_ActEM` | `4L FS_ActEM` | `1L FS_WriteEM` (`95% CI`) | `4L FS_WriteEM` (`95% CI`) |
|---|---:|---:|---:|---:|---:|---:|
| `step512` / `zero` | `2.624` `[2.574, 2.675]` | `2.532` `[2.485, 2.579]` | `1.264` | `1.070` | `1.083` `[1.063, 1.104]` | `0.920` `[0.903, 0.937]` |
| `step512` / `cond_mean` | `2.355` `[2.333, 2.378]` | `2.627` `[2.593, 2.662]` | `1.193` | `1.259` | `1.131` `[1.121, 1.141]` | `1.201` `[1.184, 1.219]` |
| `step512` / `uncond_mean` | `1.255` `[1.247, 1.264]` | `0.934` `[0.925, 0.943]` | `0.752` | `0.532` | `0.905` `[0.899, 0.911]` | `0.758` `[0.749, 0.767]` |
| `step143000` / `zero` | `2.606` `[2.072, 3.140]` | `3.214` `[1.693, 4.736]` | `0.615` | `0.562` | `0.765` `[0.740, 0.791]` | `0.858` `[0.546, 1.170]` |
| `step143000` / `cond_mean` | **`8.319`** `[5.606, 11.032]` | **`16.081`** `[6.032, 26.129]`\* | `1.127` | `1.642` | **`0.930`** `[0.889, 0.972]` | **`1.229`** `[0.635, 1.823]` |
| `step143000` / `uncond_mean` | `4.081` `[3.044, 5.118]` | `6.023` `[3.599, 8.447]` | `0.986` | `1.466` | `0.943` `[0.895, 0.991]` | `1.288` `[0.796, 1.781]` |

*\*Outlier sensitivity at `step143000` `4L` `cond_mean` raw: dropping the top `4/64` blocks yields `7.29×`; median block ratio is `6.03×`. Baseline `val_loss = 3.577` vs. `4.25` in the legacy `1.644×` run.*

**Table A3.2 — `OLMoE-1B-7B` Layerwise Pure-`fp32` Bridge (`L2, L6, L10, L14`, `Raw → FS_WriteEM`):**

| Layer / Mode | `IE_haar` ($K=5$) | `IE_fwht` ($K=3$, non-Haar) | `LW_fwht` ($K=3$, non-Haar) |
|---|---:|---:|---:|
| `L2` / `zero` | `4.311 → 1.776` | `4.256 → 1.720` | `100.882 → 1.033` |
| `L2` / `cond_mean` | `4.525 → 1.913` | `4.473 → 1.859` | `101.189 → 1.090` |
| `L6` / `zero` | `1.494 → 0.888` | `1.493 → 0.883` | `62.014 → 1.139` |
| `L6` / `cond_mean` | `1.513 → 0.900` | `1.502 → 0.898` | `60.533 → 1.179` |
| `L10` / `zero` | `2.568 → 0.967` | `2.567 → 0.972` | `166.259 → 0.939` |
| `L10` / `cond_mean` | `2.922 → 1.083` | `2.920 → 1.079` | `188.766 → 1.044` |
| `L14` / `zero` | `3.579 → 1.055` | `3.572 → 1.055` | `976.819 → 1.302` |
| `L14` / `cond_mean` | `3.647 → 1.042` | `3.641 → 1.039` | `801.397 → 1.319` |
| **1L MoL (`zero` / `cond`)** | **`2.988 → 1.172` / `3.152 → 1.235`** | **`2.972 → 1.157` / `3.134 → 1.219`** | **`326.494 → 1.103` / `287.972 → 1.158`** |

---

### Appendix A4 — Bounded 512-Step Kill-Switch Per-Step Table & Legacy Disclosure

**Table A4 — Bounded 512-Step Attention-Frozen Kill-Switch (`Pythia-160M`, `[Legacy 4L]`, `1` Seed, `1` Rotation, `786,432` Tokens = `1 / 1,365.3` of Pythia `step512`):**

| Step | Full Val Loss | Full Ind. Head | Full Mean `rot/nat` (`KL_nat`, `Δ%NLL_nat`) | Full Zero `rot/nat` | Frozen Val Loss | Frozen Ind. Head | Frozen Mean `rot/nat` (`KL_nat`, `Δ%NLL_nat`) | Frozen Zero `rot/nat` |
|---:|---:|---:|---|---:|---:|---:|---|---:|
| `0` | `11.020` | `0.020` | `1.548×` (`0.0313`, `+0.007%`) | `1.661×` | `11.020` | `0.020` | `1.548×` (`0.0313`, `+0.007%`) | `1.661×` |
| `64` | `7.335` | `0.052` | `2.712×` (`0.0211`, `+0.236%`) | `0.761×` | `7.401` | `0.024` | `2.433×` (`0.0188`, `+0.083%`) | `0.483×` |
| `128` | `7.077` | `0.080` | `2.952×` (`0.0118`, `+0.530%`) | `0.935×` | `7.118` | `0.025` | `3.218×` (`0.0097`, `+0.355%`) | `0.639×` |
| `256` | `6.790` | **`0.136`** | `5.533×` (`0.0035`, `-0.048%`) | `0.676×` | `6.850` | `0.024` | `6.030×` (`0.0042`, `-0.067%`) | `0.601×` |
| `512` | `6.501` | `0.090` | **`7.774×`** (`0.0026`, **`-0.051%`**) | `0.572×` | `6.611` | `0.023` | **`6.748×`** (`0.0039`, **`-0.040%`**) | `0.682×` |

*Legacy Census Disclosure: `[Legacy 4L]` rows in Table 3A and Table A4 are retained strictly as historical/descriptive anchors; they use `bf16` forwards, mixed conditional/unconditional evaluation-fitted means, single-rotation sweeps, and calibration count mismatch up to `0.0287` (`Pythia-1.4B`). All primary Paper B conclusions rest on pure-`fp32` `V6-Exp4` and `V5.2-E2` measurements.*
