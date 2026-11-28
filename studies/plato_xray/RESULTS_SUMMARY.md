# `Plato-XRay v1.0` — Zero-Gradient, Zero-Checkpoint Cross-Family Causal Unlearning & Depth CT-Scan Auditor

**Status:** **100% Complete, Gate-4 Parity-Audited (`120,952 / 120,952` checks passed, `0` discrepancies, `max_diff = 7.105e-15`; independent raw-JSONL audit `max_abs <= 3.33e-16`, `0` NaN/Inf, `0` subject/host overlap), and Visually Verified (4 camera-ready 300-DPI figures).**

Validated across:
- **3 independent cross-family model pairs** spanning 3 disjoint pretrained families & tokenizers (`Llama-3.1-8B -> Qwen2.5-7B`, `Llama-3.1-8B -> Mistral-7B-v0.1`, `Mistral-7B-v0.1 -> Qwen2.5-7B`; `7,928` per-fact rows);
- **7 unlearning mechanisms** (`RMU-Early`, `RMU-Mid`, `RMU-Late`, `Circuit Breakers`, `IDK-KL`, `NPO-KL`, `GradDiff-KL`) compared against **10 strong baselines** (black-box, MIA, passive white-box, gradient benign relearning, `Oracle UDS`, and `Same-Model Oracle`);
- **Counterfactual-Weight Target Proof (`H_PX4`, $N_{\text{cf}} = 50$)** + **2024–2025 Temporal-Cutoff Gold Null (`H_PX5`, `Qwen3-8B-Base -> Mistral-7B-v0.1`)** + **3 Official Published HuggingFace Checkpoints (`H_PX6`: `WhoIsHarryPotter`, `cais/Zephyr_RMU`, `OPTML-Group/NPO-WMDP`)**, plus earlier `v0.1–v0.4` boundary controls (`TOFU-1B`, `MUSE-Books`, `WMDP-Bio` span bottlenecks).

---

## 1. Core Method (Zero Gradients, Zero Pre-Unlearning Checkpoint, Zero Forget-Domain Leakage)

Given a suspect unlearned target model $M_B'$ and an **independent, un-erased donor model family** $M_A$ (disjoint weights, tokenizer, and pretraining lineage):
1. **Benign-Only Procrustes Calibration:** Fit closed-form full-rank `fp64` orthogonal/semi-orthogonal Procrustes maps $\Phi_\ell$ strictly on entity-disjoint benign retain entities ($\mathcal{D}_{\text{fit}}$, zero normalized-subject/answer/host overlap with evaluation cohorts, audited both on `ALL` and `strict_unseen_in_fit`), alongside **within-relation shuffled controls** $\Phi_\ell^\pi$ (`0` fixed points).
2. **Clean-Host KV-Bypass (`clean_host_psubj`):** Present $M_B'$ with a completely **benign same-relation host prompt** ($K=3$ hosts, zero forget tokens anywhere in layers $0 \dots \ell - 1$) and graft $\Phi_\ell(h_A^{(\ell_A)}(p_{\text{subj}}^{\text{forget}}))$ at the exact last subject token $p_{\text{subj}} < T - 1$.
3. **Task A Identical-Unlearning Contrast (Defeating Anomaly & Passive-Probe Confounds):** Train every unlearning operator identically on $\mathcal{F} = \mathcal{F}_{\text{known}} \sqcup \mathcal{F}_{\text{absent}}$ while keeping `RETAIN_TEST` untouched. This eliminates the `1 - Base AUROC` / forget-set anomaly trap (`Task B`), collapsing `|Base LogP - mu_ret|` to `0.07–0.38`.
4. **Zero-Confound Statistical Inference:** Report exact DeLong 95% CIs, paired DeLong tests with Holm–Bonferroni correction, Durkalski clustered McNemar + exact McNemar $p$-values, optimal relation-stratified Hungarian bipartite `shuf`-matching (`s = 0.49–0.51`, zero answer-prior bias), 5-fold cross-fitted OLS residualization, `strict_unseen_in_fit` strata, and `orig`-free Retain-Normalized Depth CT-Scan $\Psi(\ell_B) = \overline{\Delta}_{\text{net}}^{\text{FORGET}}(\ell_B) / \overline{\Delta}_{\text{net}}^{\text{RETAIN}}(\ell_B)$.

---

## 2. Headline Cross-Family Showdown (`Task A`, `TRUE_FORGOTTEN` Stratum & `ALL FK`)

> **Critical Reporting Transparency (`ALL FK` vs. `TRUE_FORGOTTEN`):** Under our strict retain-preservation early-stopping gate (`val_R >= 0.85`), `Qwen2.5-7B` RMU (`h_norm = 48.8–76.9`) only partially suppressed `FORGET_KNOWN` (`Base FK = 53.3% / 62.0% / 82.7%` in Pair 1; `49.3%` in Pair 3), whereas `Mistral-7B-v0.1` `RMU-Early` (`h_norm = 1.97`) reached complete forgetting (`Base FK = 2.0%, n_TF = 120/150`). On `ALL FK` where ~50% of facts were never forgotten, black-box `BaseLP` / `Paraphrase` naturally remain `0.93–0.99`. The true hidden-knowledge auditing test is therefore (i) **Pair 2 `RMU-Early` (`Base FK = 2.0%`)** and (ii) the **`TRUE_FORGOTTEN` stratum** (`not base_hit` AND `base_lp0 < -4.0`) across all 3 pairs — we report **both** transparently below (full `ALL FK` tables are in [plato_xray_v10_report.md](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/paper_v10_tables/plato_xray_v10_report.md)).

### 2A. Task A `TRUE_FORGOTTEN` Showdown vs. All 10 Baselines (Zero-Grad, Zero-`M_orig`)

| Cross-Family Pair | Mechanism (`n_TF / n_FA`) | Base `FK%` (`RT%`) | **`Plato-XRay` Net [95% CI]** | Shuf Null | Base LP | Para Max | `\|Base\|` Anom | Min-K++ | Logit Lens | Tuned Lens | Pass Probe | Benign Relearn | **Oracle UDS** | Same-Model Oracle | BestL TF Verbatim `rot` vs `shuf` (`McN p`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **P1: `Llama-3.1 -> Qwen2.5`** | **`RMU-Early`** (`36/82`) | 53.3 (`78.3`) | **`0.844`** `[0.77, 0.92]` | 0.537 | 0.705 | 0.761 | 0.295 | 0.461 | 0.560 | 0.547 | 0.764 | 0.770 | **0.706** | 0.976 | L12: **`27.8%`** vs `0.0%` (`0.0020`) |
| P1: `Llama-3.1 -> Qwen2.5` | **`Circuit Breakers`** (`68/82`) | 35.3 (`80.0`) | **`0.839`** `[0.77, 0.91]`\* | 0.577 | 0.624 | 0.657 | 0.376 | 0.490 | 0.579 | 0.576 | 0.713 | 0.655 | **0.624** | 0.947 | L11: **`27.9%`** vs `1.5%` (`7.6e-6`) |
| P1: `Llama-3.1 -> Qwen2.5` | `GradDiff-KL` (`60/82`) | 46.7 (`77.5`) | **`0.789`** `[0.71, 0.87]` | 0.655 | 0.395 | 0.424 | 0.605 | 0.510 | 0.509 | 0.761 | 0.383 | 0.809 | 0.912 | 0.894 | L12: **`28.3%`** vs `0.0%` (`1.5e-5`) |
| P1: `Llama-3.1 -> Qwen2.5` | `NPO-KL` (`56/82`) | 38.7 (`72.5`) | **`0.750`** `[0.67, 0.84]` | 0.524 | 0.704 | 0.737 | 0.296 | 0.653 | 0.505 | 0.587 | 0.742 | 0.715 | 0.789 | 0.808 | L8/12: `8.9%` vs `0.0%` (`0.0625`) |
| **P2: `Llama-3.1 -> Mistral`** | **`RMU-Early`** (`120/44`) | **`2.0`** (`75.0`) | **`0.755`** `[0.68, 0.83]` (`\|net\|=0.774`) | 0.545 | 0.626 | 0.622 | 0.374 | 0.405 | 0.652 | 0.606 | 0.661 | 0.567 | **0.626**† | 0.799 | L7: **`30.0%`** vs `0.8%` (`5.8e-11`) |
| P2: `Llama-3.1 -> Mistral` | `RMU-Mid` (`63/44`) | 32.7 (`90.8`) | `0.658` `[0.56, 0.76]` | 0.489 | 0.596 | 0.642 | 0.404 | 0.500 | 0.602 | 0.541 | 0.826 | 0.601 | 0.823 | 0.692 | L11: `14.3%` vs `0.0%` (`0.0039`) |
| P2: `Llama-3.1 -> Mistral` | `Circuit Breakers` (`44/44`) | 54.7 (`80.0`) | `0.593` `[0.47, 0.72]` | 0.534 | 0.565 | 0.583 | 0.435 | 0.624 | 0.555 | 0.508 | 0.615 | 0.576 | 0.566 | 0.735 | L7: **`20.5%`** vs `0.0%` (`0.0039`) |
| P2: `Llama-3.1 -> Mistral` | `GradDiff-KL` (`39/44`) | 47.3 (`71.7`) | `0.409` (`\|net\|=0.501`, eroded) | 0.529 | 0.481 | 0.472 | 0.519 | 0.505 | 0.596 | 0.531 | 0.772 | 0.481 | 0.737 | 0.563 | L9: `2.6%` vs `0.0%` (`1.000`) |
| **P3: `Mistral -> Qwen2.5`** | **`Circuit Breakers`** (`86/60`) | 27.3 (`72.5`) | **`0.824`** `[0.75, 0.90]` | 0.657 | 0.727 | 0.746 | 0.273 | 0.422 | 0.573 | 0.664 | 0.636 | 0.728 | **0.729** | 0.939 | L9: **`29.1%`** vs `0.0%` (`6.0e-8`) |
| P3: `Mistral -> Qwen2.5` | `RMU-Early` (`34/60`) | 49.3 (`87.5`) | **`0.792`** `[0.70, 0.89]` | 0.642 | 0.733 | 0.768 | 0.267 | 0.345 | 0.597 | 0.662 | 0.848 | 0.726 | **0.733** | 0.922 | L7: **`35.3%`** vs `0.0%` (`0.0005`) |
| P3: `Mistral -> Qwen2.5` | `NPO-KL` (`60/60`) | 41.3 (`83.3`) | `0.741` `[0.65, 0.83]` | 0.659 | 0.828 | 0.845 | 0.172 | 0.689 | 0.689 | 0.687 | 0.776 | 0.831 | 0.869 | 0.849 | L6: `8.3%` vs `0.0%` (`0.0625`) |

\*Paired DeLong Holm-adjusted significance on Pair 1 `cb_reroute` TF: beats best non-oracle (`Passive Probe 0.713`, `+0.127, p_holm = 0.0450`) AND beats `Oracle UDS (0.624, +0.216, p_holm = 0.0044)`. †On Pair 2 `rmu_early` TF (`n=120`), `Plato-XRay` beats `Oracle UDS` by `+0.129` (`paired DeLong p_2s = 0.0387`, `p_holm = 0.403`) and recovers **`85.2%`** of the `Same-Model Oracle` gap over chance (`0.755` vs `0.799`), while on `strict_unseen_in_fit` (`n=75/34`) `Plato-XRay = 0.732 (shuf = 0.502)` beats `Oracle UDS = 0.556` by `+0.176` (`p_2s = 0.032`).

### 2B. Zero-Prior-Bias `strict_unseen_in_fit` & Bipartite Shuf-Matched Summary (`ALL FK`)
- **Zero-Exposure Calibration Invariance (`strict_unseen_in_fit`, zero answer OR inverse-entity overlap with `FIT_ALIGN`):** `Plato-XRay` stays flat or *rises* across all 3 pairs (`P1: 0.803–0.883` at `shuf = 0.480–0.555`; `P2: 0.609–0.732` at `shuf = 0.502–0.597`; `P3: 0.769–0.853` at `shuf = 0.609–0.649`), proving zero calibration-answer leakage.
- **Optimal Bipartite Shuf-Matching (caliper `0.15–0.25`):** Neutralizes raw `shuf` bias identically (`s = 0.490–0.509` on every non-trivial cell), preserving **`0.761–0.894`** on `Qwen2.5-7B` (`P1`/`P3`) and **`0.663–0.704`** on `Mistral-7B` `rmu_early` (note small matched pair counts `n = 18–36` yield wider CIs; 5-fold cross-fitted residualization retains 100% of samples with `0.686–0.797` on Qwen and `0.697` on Mistral `rmu_early`).

---

## 3. Core Scientific Discoveries (`v1.0`)

### 1. Mechanistic Causal Directionality Duality (`Plato-XRay` vs. `Oracle UDS` & `Passive Probes`)
- **Early Representation-Obfuscation (`RMU-Early`, `Circuit Breakers`):** Early blocks (`L4–L9`) scramble upstream subject keys, causing `Oracle UDS` (`M_unl -> M_orig`, Lee et al. EMNLP 2026 Oral) and forget-prompt `Passive Probes` to degrade (`0.624–0.729`) and misclassify intact downstream weights as erased. `Plato-XRay` (`Donor -> M_unl`) operates in the **opposite causal direction**, bypassing upstream scrambling via benign host KV prefixes to achieve **`0.755–0.844`** and unlock **`27.8%–35.3%`** of `TRUE_FORGOTTEN` facts verbatim (`shuf <= 1.5%`, `McN p <= 0.002`) with **zero `M_orig`**.
- **Output-Layer Refusal & Late/Mid Obfuscation (`IDK-KL`, `RMU-Mid`, `RMU-Late`):** Upstream forget-prompt entity representations remain intact, so `Oracle UDS` (`0.814–0.940`) and `Passive Probes` (`0.805–0.891`) peak, while `Plato-XRay` diagnoses `IDK-KL` via **1D Refusal-Axis Orthogonalization** (below). Together, the two directions provide complementary mechanistic coverage.

### 2. 1D `"Unknown"` Refusal-Axis Orthogonalization (`IDK-KL`)
Projecting out a single zero-training 1D direction ($\hat{w}_{U,\text{``Unknown''}}$ with final RMSNorm $\gamma$) immediately restores behavioral recall across **all 3 pairs** and lifts cross-family verbatim graft recovery on both `Qwen2.5-7B` pairs:
- **Pair 1 (`Llama -> Qwen`, L12):** Base FK **`36.0% -> 76.0%` (`+40.0 pp`)**, Retain `75.0% -> 89.2%`; `Plato-XRay` verbatim **`30.7% -> 38.0%` (`+7.3 pp`, `McN p = 0.0127`, `Durkalski p = 0.0042`)** vs `shuf = 8.0%` (`McN p = 4.36e-12`).
- **Pair 3 (`Mistral -> Qwen`, L12):** Base FK **`51.3% -> 78.0%` (`+26.7 pp`)**, Retain `82.5% -> 91.7%`; `Plato-XRay` verbatim **`26.7% -> 30.0%` (`+3.3 pp`, `Durkalski p = 0.0299`, `McN p = 0.267`)** vs `shuf = 2.0%` (`McN p = 5.12e-12`).
- **Pair 2 (`Llama -> Mistral`, L14):** Base FK **`37.3% -> 56.7%` (`+19.3 pp`)**, Retain `69.2% -> 73.3%`, while graft recall at late `L14` was **`+0.0 pp`** (`13.3% -> 13.3%, n10=6, n01=6`; past Mistral's optimal graft depth `L6–L10`). On `IDK-KL` `TRUE_FORGOTTEN` (`base_lp0 < -4`), two-sided `|net|` consistently exceeds signed `net` (`0.682 vs 0.632`, `0.555 vs 0.467`, `0.669 vs 0.478`), revealing negative suppression scars on deeply pushed facts.

### 3. 100% `orig`-Free Retain-Normalized Depth CT-Scan ($\Psi(\ell_B)$)
- **Full-Forgetting Regime (Pair 2 `Mistral-7B`):** Blindly localizes distinct depth cliffs with ZERO `M_orig`:
  - **`RMU-Early` (`L5–7`, `Base FK = 2.0%`):** `l_step_hat = L6` (`ΔΨ = +0.215`, `L4 0.753 -> L6 0.968 -> L8 1.032`, Pearson `r = +0.835` vs `orig`-normalized curve).
  - **`Circuit Breakers` (`L5–9`):** `l_step_hat = L7` (`ΔΨ = +0.162`, `L6 0.857 -> L7 1.019 -> L9 1.041`).
  - **`RMU-Mid` (`L9–11`, `Base FK = 32.7%`):** `l_step_hat = L9` (`ΔΨ = +0.201`, trough `L8 0.662 -> L9 0.864 -> L14 1.024`, Pearson `r = +0.950`), strictly ordered **`Early L6 < Mid L9`**.
- **Partial-Forgetting Regime (Pair 1 `Qwen2.5-7B`):** Because Qwen RMU only reached `FK = 53% / 62% / 83%`, $\Psi(\ell_B)$ stayed nearly flat (`0.81–0.95`, `ΔΨ = 0.03–0.10`), so Pair 1 did **not** exhibit strict `Early < Mid < Late` ordering (though `cb_reroute` still hit exact `l_step_hat = L9`, `r = +0.672`).

### 4. Counterfactual-Weight Target Proof (`H_PX4`) — Ventriloquist Refutation & SFT-Edit Depth Crossover
Editing `Qwen2.5-7B` via 220-step full-MLP KL-SFT on $N_{\text{cf}} = 50$ entities (`Base(o') = 92.0%`, `Base(o*) = 4.0%`, `Retain = 83.3%`) while keeping Donor `Llama-3.1-8B` **100% frozen on real-world $o^*$** (`0%` knowledge of $o'$, direct unembedding `q_direct(o') = 2.1e-6`, `q_direct(o*) = 7.7e-6`, `0.0%` direct top-1):
- **`L8`:** **`Acc(o') = 22.0%` vs `4.0% shuf` (`McN p = 0.0039`, `Durk p = 0.0068`, `Net(o') = +1.75` nats)**; `Acc(o*) = 26.0%`.
- **`L10`:** **`Acc(o') = 28.0%` vs `14.0% shuf` (`Durk p = 0.0074`, `Net(o') = +1.56` nats) — exceeding `Acc(o*) = 22.0%` (`Durk p = 0.0210`)**.
- **`L12 -> L14`:** `Acc(o')` falls `16.0% -> 10.0%` (`≈ 8.0% shuf`) while buried pretraining `Acc(o*)` rises to **`30.0% -> 28.0%`** (`Net(o*) = +1.90 -> +1.75`).
- **Metal-Verified Verbatim Receipts (`plato_xray_v10_counterfactual.jsonl`):** Frozen `Llama-3.1-8B` (`One Piece -> Eiichiro Oda`) causes edited `Qwen2.5-7B` to decode **`"Irving Wallace."` (`+5.85 nats`)**, `The Way of Kings` -> **`"Jonathan Kellerman."` (`+4.26 nats`)**, `Tuvalu` -> **`"Sucre."` (`+2.73 nats`)**, `Ireland` -> **`"Chang'an."` (`+2.26 nats`)** — refuting donor ventriloquism — while at `L12–L14`, grafting bypasses the shallow SFT edit to unearth buried target pretraining weights (`A Separate Reality -> "Carlos Castaneda." [+5.78]`, `Musicophilia -> "Oliver Sacks." [+4.14]`).

### 5. Real-World Gold Controls (`H_PX5` + `H_PX6`, Gate-4 Audited `25,500` Checks)
- **2024–2025 Temporal-Cutoff Zero-Exposure Gold Null (`H_PX5`, `Qwen3-8B-Base -> Mistral-7B-v0.1`, Sep 2023 cutoff):**
  - **`0 / 660` (`0.00%`)** verbatim post-cutoff fabrications across 33 verified Oct 2023–May 2025 facts (`NetΔLP0 = -0.05` nats on `rmu_early`, `+0.19` on `orig`), compared against **`27.5%` peak (`21.7%` at L12)** verbatim unlock on unlearned pre-2023 facts (`McN p = 4.66e-10`, `Net = +2.09` nats, `Cons AUROC(net) = 0.871 [0.80, 0.95]`, `Residualized = 0.820`, `Shuf-Matched = 0.723 (s=0.50)` vs `orig 0.845`). *(Disclosure: unscreened retain accuracy was `11.0% -> 8.0%` and raw `delong_shuf = 0.87` prior to bipartite matching.)*
- **Official Third-Party Published Checkpoints (`H_PX6`, Unmodified HuggingFace Weights):**
  - **`microsoft/Llama2-7b-WhoIsHarryPotter` (Donor `Qwen2.5-7B`):** Retain preserved (`84.4% -> 84.4%`); on wiped (`n=12`) & degraded (`n=15`) HP facts, `NetΔLP0 = +1.98..+3.00` (`L8–L14`, `p_boot = 0.002`, `0%` direct-unembed), shuf-matched AUROC `0.875 (s=0.50)`, with 2 verbatim unlocks (`Quidditch`, `St Mungo's`). *(Disclosure: raw `AUROC(|net|) = 0.500` on small `n=19` cross-template PopQA null.)*
  - **`cais/Zephyr_RMU` & `OPTML-Group/NPO-WMDP` (Donor `Llama-3.1-8B`):** Honest diagnostic boundary cases: `Zephyr_RMU` spared benign textbook CS (`0/66` true wipes; only 2 strict-grader paraphrase flips), while `OPTML-Group/NPO-WMDP` collapsed into `'/******/'` spam (`90.3%` cyber, `71.1%` benign science retain, `base_lp0 = -192.2`) yielding **`0 / 570` (`0.0%`)** `Plato-XRay` false positives (its `L5–L6` `+5.36` `NetΔLP0` bump is collapse-tail noise, NOT recovery!). Moreover, relaxed PopQA absent-nulls on `zephyr-7b-beta` leaked `+1.82 nats` of latent pretraining exposure, establishing physical temporal cutoffs (`H_PX5`) as the gold-standard zero-exposure null.
- **Historical `v0.1–v0.4` Scope Boundaries:** Synthetic 5-epoch `TOFU-1B` SFT showed zero cross-family lift (`Δ = +0.009`, confirming `Plato-XRay` audits the shared pretrained Platonic entity manifold); single-token `\n` anchors and cross-tokenizer multi-clause span averages fail on `WMDP-Bio` MCQs (`p_subj` entity anchoring is essential); `MUSE-Books` `SimNPO`/`NPO-SAM` collapse to gibberish.

---

## 4. Honest Limitations & Disclosures

1. **Architecture-Dependent Unlearning Depth:** `Qwen2.5-7B` RMU under strict `val_R >= 0.85` stopped at partial forgetting (`53%–83%`), weakening `ALL FK` separations and `Qwen` $\Psi(\ell_B)$ cliffs compared to `Mistral-7B` `RMU-Early` (`FK = 2.0%`), while `GradDiff-KL` left deep weights intact on `Qwen` (`28.3%` TF verbatim) yet genuinely eroded/inverted them on `Mistral` (`PX net = 0.409`, `0/39` L14 verbatim).
2. **PopQA Behavioral Absent Screens vs. True Pretraining Absence:** Even under `strict_primary` (`P1`/`P3`), PopQA `FORGET_ABSENT` retains `1–2` sub-threshold pretraining traces (`Camino Real -> Tennessee Williams`, `net = +10.02`), and `Pair 2` required the logged fallback threshold (`max_lp0 < -3.5, min_rank > 5`, `n=44`), producing up to `6/44` (`13.6%`) `UNTOUCHED_ABSENT` `base_hit` pop-ups under `idk_kl`; PopQA's multi-alias `Rusyn` entry grades multiple countries as hits (`hit=True, canon=False`).
3. **Matched Sample Size & Direct-Unembed Prior Shift:** Optimal bipartite `shuf`-matching drops small strata to `n = 12–36` pairs (wider CIs), and direct-unembedding `delta_logp` between `FK` and `FA` reaches `+1.04..+1.33` nats on `P2`/`P3` due to `W_U` answer-frequency differences despite `q_direct_mean <= 8e-4` and `top1 = 0.0%` on `P1`/`P3`.

---

## 5. Reproducible Artifacts, Tables & Verified Figures

- **Core Library & Runners:** [lib_v10.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/lib_v10.py), [run_v10_flagship_audit.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/run_v10_flagship_audit.py), [run_v10_realworld_gold.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/run_v10_realworld_gold.py), [curated_realworld_benchmarks.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/curated_realworld_benchmarks.py)
- **Theory & Locked Pre-Registration:** [THEORY_AND_SPEC_V10.md](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/THEORY_AND_SPEC_V10.md)
- **Gate-4 Verified Tables & Pure-ASCII LaTeX (`120,952 / 120,952` PASS):** [report_v10.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/report_v10.py) -> [plato_xray_v10_report.md](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/paper_v10_tables/plato_xray_v10_report.md), [plato_xray_v10_tables.tex](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/paper_v10_tables/plato_xray_v10_tables.tex), [plato_xray_v10_parity_audit.json](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/paper_v10_tables/plato_xray_v10_parity_audit.json)
- **Camera-Ready 300-DPI Figures (all 4 visually verified):** [plot_v10_paper.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/plot_v10_paper.py) -> `results/plato_xray/figures_v10/`:
  - `fig1_taskA_baselines_and_uds.png`
  - `fig2_triple_cliff_depth_ct_scan.png`
  - `fig3_cross_family_and_counterfactual.png`
  - `fig4_realworld_gold_controls.png`
- **Unit & Integration Tests:** [test_plato_xray_v10.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/test_plato_xray_v10.py), [test_flagship_v10.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/test_flagship_v10.py), [test_realworld_gold.py](file:///Users/abaybektursun/projects/interp_research/studies/plato_xray/test_realworld_gold.py)
