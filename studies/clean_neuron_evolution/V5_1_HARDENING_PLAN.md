# V5.1 Unshakeable Hardening Plan — Closing Every Audit Catch to 8.5+/10

**Goal:** Turn our 5-perspective audit findings into **unshakeable, zero-confound, publication-grade science** across the entire neuron lifecycle ($t=0 \to \text{Pretraining} \to \text{Annealing} \to \text{SFT} \to \text{DPO} \to \text{RLVR}$), eliminating every single bug, artifact, and overclaim caught by our 5 auditors for **< $1.50 total spot GPU compute (~45 min on 1× A100-80GB)**.

---

## 1. Architectural Reframe: 6 Inflated Laws → **3 Unbreakable Laws** (+ Verified Corollaries)

We immediately drop the grandiose "6 Laws" framing and retract/fix every overclaim:
1. **Law 1 — Early Lexical-First Symmetry Breaking & The Inverted-U Tail-Sparsity Trajectory** *(merges old Laws 1 & 2)*:
   - Rename *"Early Cleanliness Peak"* → **"Early Tail-Sparsity Peak → Late Superposition Filling"** (explicitly showing both raw `kl_nat`/`kl_rot` AND `F1_bot92.2` rebound `1.15×–3.17×` in 4/4 models).
   - Keep the **Attention-Frozen Kill-Switch** (`1.55× → 6.75×` with `28.35M` attention params frozen at `step0`) and **SwiGLU selective bilinear alignment** (`0.015 → 0.133` vs `0.068` bulk) as verified mechanisms.
2. **Law 2 — Architecture × Scale × MoE Phase Diagram & Mean-Floor Resolution** *(old Law 3)*:
   - Pin Biased-GELU zero-ablation inversion at $N^* \approx 410\text{M}$ ($\rho_{\text{mean}} = 1.32\text{–}1.40$) with **universal mean-ablation flip** across all 6 Pythia scales (`70M → 12B`).
   - Replace *"power law $N^{0.189}$"* with **"monotonic rise saturating near `~3.3–3.5×`"** (reporting both power-law $R^2=0.971$ and saturating logistic $R^2=0.996$, `7.4×` lower RSS).
   - Surface **`all32` dense `OLMo-3-7B` (`+88.66%` NLL)** right next to **`OLMoE-1B-7B` intra-expert (`3.10×`, isotropic bulk `BPR=0.881×`)** and explicitly flag `OLMoE`'s `87.5%` router-zero denominator in layer-wide ablation.
3. **Law 3 — Post-Training Step-Size Cliff, Spectral Rank Compression & Two-Zone Causal Leverage** *(merges old Laws 4 & 5)*:
   - Retract *"anomalous spherical-shell `R_ang/rad = 157–186`"* (proven to be the exact random isotropic null $\sqrt{12288}/0.6745 = 164.3$ in $D=12,288$!) and lead with the true **`100×–400×` step-size cliff** (`0.247 rad` SFT vs `0.0006–0.0023 rad` DPO/RLVR/RL-Zero-Math) + Stage-1 `Jaccard` freeze + **`4.13×` rank compression** (`2,791 → 676`) with Gaussian-delocalized singular vectors (kurtosis `0.41`).
   - Fix the **Table 5C per-neuron leverage analysis**: explicitly report *both* **total update mass** (`Zone-2` `92.2%` neurons = `64.8%` KL closure) AND **per-neuron leverage** (`Zone-1` `7.8%` neurons = `47.1%` vs `19.9%` random = **`2.37×` per-neuron enrichment, `8.6×` per neuron over Zone-2**).
   - **Retract old Law 6 (Domain Dissociation)** until tested cleanly with zero padding + in-domain `tau` calibration (Control 1 below).

---

## 2. Five Surgical GPU Verification Controls (~45 min on 1× Spot A100-80GB, < $1.50)

Every control has a **hard pre-registered pass/fail gate** and writes atomic JSON shards to `results/v5_1/`.

| # | Control Script | Exact Question Settled | Pre-Registered Gate & Metric | Est. Time |
|---|---|---|---|---:|
| **C1** | `v5_1_single_layer_law1.py` | **Settles Law 1 Inverted-U `frac_ablated` cascade:** Does the Inverted-U peak survive when ablating **1 layer at a time** (`[4], [12], [20], [28]`, mathematically guaranteeing `actual_frac_ablated == 0.922` identically in native & rotated with zero downstream norm shrinkage)? | `OLMo-3-7B` (`step0, 4k, 28k, 1.4M`) & `OLMo-2-1B` (`step0, 10k, main`). Gate: `|frac_nat - frac_rot| < 0.002` at every layer & checkpoint. | `~6 min` |
| **C2** | `v5_1_clean_domain_and_gsm8k.py` | **Settles Old Law 6 (Padding Bug) + Fixes the `11.7%` GSM8K Elephant + Matched-Count Zone & Output-Norm `ΔW` Controls:**<br>(a) **Unpadded, in-domain calibrated** `q=92.2%` (`zero` & `mean`) across **3 domains**: `WikiText` (`D_pre`), packed/unpadded `GSM8K` (`D_post`), and packed/unpadded `MBPP` Python code (`D_code`) on `OLMo-3-7B` (`base` & `rl_zero_math`).<br>(b) **Proper GSM8K `pass@1` eval (`n=64`, `max_new_tokens=1024`, official RL-Zero prompt):** First run a 30s `n=16` pilot verifying **`RL-Zero-Math pass@1 >= 70%` AND `RL-Zero - Base >= +25 pp`**! Then evaluate: (i) **matched-count (`7.8%`)** `Zone-1` vs `Zone-2-sub7.8%` vs `Random-7.8%` AND `Zone-2 (92.2%)` vs `Random-92.2%`; (ii) **output-norm-matched (`||Δy||_2` matched to `down_only` per layer!)** `gate_only`, `up_only`, `down_only`, `gate+down`, `full_mlp` on BOTH real `pass@1` AND teacher-forced KL over **`RL-Zero-Math`'s own generated CoT rollouts**! | Gate 1: `0` pad tokens in calibration/KL & `|frac_nat - frac_rot| < 0.002`.<br>Gate 2: Clean `RL-Zero-Math pass@1 >= 70%` and `>= +25 pp` over `Base` before running transplants. | `~18 min` |
| **C3** | `v5_1_olmo2_posttrain_replication.py` | **Breaks the `N=1` Post-Training Lineage Bottleneck:** Replicate Law 3 weight-space & Fisher-valley physics on **`allenai/OLMo-2-1124-7B` (`stage1 → base → SFT → DPO → Instruct`)**: `d_ang`, `d_rad`, `R_ang/rad` **paired with an exact norm-matched isotropic Gaussian random null** (confirming Pythagorean geometry!), `eff_rank_PR` (broken out by layer depth AND projection!), `excess_kurtosis`, `Pi_loc`, and `Spearman(F1, ||Δw||^2)`. | Confirms `>10×–100×` SFT→DPO/RLVR step-size cliff, rank compression, and delocalized kurtosis `< 3` on a **second independent 7B lineage**. | `~10 min` |
| **C4** | `v5_1_empirical_fisher_check.py` | **Tests the Previously Hand-Waved Fisher-Valley Equation $\mathcal{F}_{jj} \propto F_1(j)$:** On `OLMo-3-7B` `Base` (4 probe layers `[4, 12, 20, 28]`, 256 WikiText sequences in `fp32`), compute actual empirical diagonal Fisher $\mathcal{F}_{jj} = \mathbb{E}[(\partial \mathcal{L} / \partial w_j)^2]$ for all `11,008` neurons/layer and correlate directly with: (a) `F1(j)`, (b) `||Δw_j||^2` (`Base → SFT` vs `Base → RL-Zero-Math`). | Either quantitatively validates $\mathcal{F}_{jj} \propto F_1(j)$ and $\Delta w_j \propto \mathcal{F}_{jj}^{-1}$ or replaces the Fisher-Valley equation with the true empirical predictor. | `~6 min` |
| **C5** | **Doc & Figure Hardening (`0` GPU min)** | Rewrite `V5_LAWS_OF_NEURON_EVOLUTION.md` → **3 Unbreakable Laws**, fix all 7 parity/rounding discrepancies (`1.013* → 1.107* / 0.975`, `2.68× / 2.642×`, raw `kl_nat`/`kl_rot` columns, CIs), and fix all 4 V5 figures (`v5_fig1` legend placement, `v5_fig2` exact numbers & CIs, `v5_fig3` break `Think → RL-Zero` line, `v5_fig4` color-code layer depth to reveal bimodal `RLVR-Think` rank split, sync figure titles to Laws 1–3, remove `!`). | 100% parity audit pass (`0` mismatches between text, figures, and disk JSONs) + visual inspection of all 4 updated PNGs. | `0 min` |

---

## 3. Execution Discipline
1. **Build & CPU unit-test all 4 C1–C4 scripts in parallel** (`pytest` passing before touching any GPU).
2. **Rent 1× spot A100-80GB** (`vastai`, bid `>= 2× min_bid` to avoid preemption), run C1 → C4 sequentially with atomic per-control `rsync` to local disk after each control, and **immediately destroy the GPU** (`Total: 0 instances` verified).
3. **Audit C1–C4 results at the metal** (including verifying every pre-registered gate!), update `plot_v5_laws.py` + `V5_LAWS_OF_NEURON_EVOLUTION.md`, visually inspect all 4 updated PNGs, and run a final dry parity check.
