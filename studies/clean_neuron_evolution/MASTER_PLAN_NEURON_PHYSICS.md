# The Physics of Neuron Evolution: From Inception ($t=0$) to Post-Training (RLVR)

**Master Research Plan, Mathematical Formulations, and Falsification Playbook**  
*Synthesized from 6 parallel specialist audits (Statistical Physics, Inception `0→5%`, Mid/Post-Training, Architecture & Scaling, Experimental Design, Field & Novelty) as of December 27, 2026.*

---

## 0. Unifying Thesis: Symmetry-Breaking & Two-Regime Lifecycle Dynamics

Existing work studies fragments of a single dynamical system in isolation:
- **DevInterp / SLT** (Hoogland et al.) tracks macroscopic loss-landscape degeneracy (LLC) without neuron-basis physics.
- **Silent Alignment / Saddle-to-Saddle Theory** (Atanasov et al., Saxe et al.) studies 2-layer synthetic nets without LLM SwiGLU/GELU gating or post-training.
- **Goodfire (Oct–Dec 2026)** (*Already Clean*, *Neurons as an Interpretable Basis*, *Mechanistic Shaping*, *Neuron-Based Attention*) takes static end-of-training snapshots, while **Leo Gao / Rylan Schaeffer / Neel Nanda** critique weak activations (`92.2%`) and superposition.
- **RLVR Weight-Update Papers (2025–2026)** (*Three-Gate Theory*, *Multiple Ticket Hypothesis*) study weight-matrix singular values without connecting to the native neuron basis.

**Our Unifying Physical Law:** Every MLP neuron $\theta_j(t) = (w_{\text{in},j}(t), w_{\text{gate},j}(t), w_{\text{out},j}(t))$ evolves through **five distinct physical regimes** from $t=0$ to RLVR, governed by **one central bifurcation**: pretraining splits each layer into a **basis-privileged, high-kurtosis Zone-1 peak skeleton** (`top 1–8%`, steep Fisher curvature $\propto F_1$) riding atop a **rotationally isotropic Zone-2 superposition bulk** (`bot 92.2%`, flat Fisher valley $\text{BPR} \approx 1.0$). Post-training then obeys **Inverse-Fisher Preconditioning**: KL-regularized RLVR leaves the steep Zone-1 skeleton pinned and deposits a low-rank holographic update across the flat Zone-2 bulk—unifying our V4 `3.29×` vs. `0.99×` pretraining discovery with our N13 `0.1%` DARE RLVR discovery in a single mathematical framework.

---

## 1. The Five Candidate Laws of Neuron Evolution

### Law 1 — Manifold-First Timescale Separation & SwiGLU Riccati Ignition ($t = 0 \to t_{\text{ignite}}$)
- **Empirical anchor (V4):** By `0.5%–0.7%` pretraining, upstream $H(t)$ linearly separates final target sets at `AUROC = 0.939–0.972` (above static `E_tok = 0.837–0.916` and `step0 = 0.804–0.838`), while `AUROC_neuron` lags at `0.572–0.704` (`Δ = +0.268` to `+0.379`).
- **Order parameters:** Manifold-Neuron Lag Ratio $\mathcal{L}_{\text{MN}}(t) = \frac{\text{AUROC}_{\text{probe}}(t) - 0.5}{\text{AUROC}_{\text{neuron}}(t) - 0.5}$; Bilinear Gate-Up Alignment $\mathcal{B}_j(t) = \hat{w}_{g,j}(t)^\top \hat{w}_{u,j}(t)$.
- **Formulation:** Upstream $H(t)$ separates concepts at collective rate $\tau_H^{-1} \sim \eta \lambda_{\max}(\Sigma_H)$, whereas a single neuron starts at isotropic overlap $m_j(0) = O(d_{\text{model}}^{-1/2})$. For SwiGLU $a_j = \text{silu}(w_{g,j}^\top h)(w_{u,j}^\top h)$, coupled gradient flow along symmetric overlap $m = \frac{1}{2}(m_g + m_u)$ obeys a **quadratic-feedback Riccati ignition ODE**:
  $$\frac{dm}{dt} \approx \eta_{\text{eff}}\,\chi_j(t)\,p_*\mu_*^3\,m^2(1-m^2) \implies t_{\text{ignite}} \sim \frac{\sqrt{d_{\text{model}}}}{\eta_{\text{eff}}\,\chi_j\,p_*\mu_*^3}$$
  Even at $t=0$, the product of two Gaussians gives excess kurtosis $6$ (`F1_init = 2.083` in `OLMo-3-7B` vs. `1.120` in `Pythia-6.9B`).
- **Killer falsification tests:**
  1. **Attention-Frozen Inception Kill-Switch (`Pythia-160M` from `step0`, 512 steps):** Freeze `QKV` at `step0` (trapping `AUROC_probe <= E_tok`). Discriminates **Manifold-First** ($t_{\text{ignite}}^{\text{ctx}} \le t_{\text{ignite}}^{F_1}$) vs. **Lexical-First** ($t_{\text{ignite}}^{F_1} < t_{\text{ignite}}^{\text{ctx}}$) symmetry breaking.
  2. **Orthogonal-Gate SwiGLU Control:** Freeze $w_{g,j} \perp w_{u,j}$ (or random $w_g$); predicts `F1_trained / F1_init` collapse and delayed $t_{\text{ignite}}$.

### Law 2 — Time-Dependent Two-Zone Basis Privilege & The Biased-GELU Inversion Law
- **Empirical anchor (V4):** Exact Haar-Fisher identity $\mathbb{E}_{Q \sim \text{Haar}}[\text{KL}] = \frac{\|a\|^2 \operatorname{tr}(M) + 2a^\top M a}{2d(d+2)}$ (`max_rel_err = 0.00825`). On `OLMo-3-7B`, `top_1pct` has `BPR_imm = 3.556×` (`F1 = 5.021×`), `bot_92.2pct` is isotropic (`BPR_imm = 0.987×`, `F3 = 1.052×`), and layer-wide `q = 92.2%` zeroing gives `rot/nat KL = 3.287×`—whereas `Pythia-6.9B` (Biased GELU) **inverts to `0.759×`**.
- **Formulation:** With mean-floor bias energy $\rho_{\text{mean}}(t) = \|\mu_{\text{bulk}}\|_2^2 / \mathbb{E}[\|a_{\text{bulk}} - \mu_{\text{bulk}}\|_2^2]$:
  $$\text{BPR}(t, q) = F_1(t, q)\cdot F_2(t)\cdot F_3(t, q), \qquad \mathcal{S}_{\text{rot/nat}}(t, q) \equiv \frac{\text{KL}_{\text{rot}}(\text{zero bot } q)}{\text{KL}_{\text{nat}}(\text{zero bot } q)} \approx \frac{1}{F_1^{\text{centered}}(t, \le q)} \cdot \frac{1}{1 + c\,\rho_{\text{mean}}(t)}$$
  - In SwiGLU ($\rho_{\text{mean}} \approx 0$): $1 / F_1(\text{bot } 92.2\%) = 1 / 0.254 = 3.94$ (observed `3.29×`).
  - In Biased GELU ($\rho_{\text{mean}} > 0$): zeroing `bot 92.2%` native units injects a coherent rank-1 mean shift $-W_{\text{out}}\mu_{\text{bulk}}$ that pulls $\mathcal{S}_{\text{rot/nat}} < 1$ (`0.759×`) at scale $N > N^* \in [1\text{B}, 3\text{B}]$.
- **Killer falsification tests:**
  1. **Mean-Ablation Flip on `Pythia-6.9B`:** Replacing zero-ablation with **mean-ablation** ($a_j \leftarrow \bar{a}_j$ on `bot 92.2%`) must immediately flip `Pythia-6.9B` from `0.759×` to `> 1.5×`.
  2. **Norm × Nonlin Pivot (`OLMo-1-7B`, Pre-LN SwiGLU) + MoE Bridge (`OLMoE-1B-7B`):** Predicts `OLMo-1-7B` stays `> 2.5×` (SwiGLU drives sparsity, not Post-Norm), and `OLMoE-1B-7B` amplifies `F1` even further while keeping active-expert bulk `F3 ≈ 1.0`.

### Law 3 — Cone-Sharpening Turnover & Competitive Sibling Capture (Why `H_RG` Fails)
- **Empirical anchor (V4):** `0.5% → 100%` top-token `Jaccard = 0.0007–0.0208` (`0.0000` on Lang Gao `RG`); tighter `h_perp` cosine in native neurons than rotated diffuse clouds; restricted `K* >= 2` `d_old ≈ 0` across all models.
- **Formulation:** With angular drift $\Delta\psi = \arccos(\hat{w}_j(t_1)^\top \hat{w}_j(t_2))$ and spherical-cap aperture $\theta_j(t)$:
  $$\text{Jaccard}_j(t_1, t_2) \sim \exp\!\left(-\frac{d_{\text{eff}}}{2}\,\frac{\Delta\psi(t_1, t_2)^2}{\theta_j(t_1)^2 + \theta_j(t_2)^2}\right)$$
  Multi-mode neurons capture co-located contextual siblings simultaneously (`d_old = 0`), while competitive lateral inhibition $\Omega_{jk} = \text{Corr}(a_j, a_k)(\hat{w}_{\text{out},j}^\top \hat{w}_{\text{out},k})$ repels neurons off dropped clusters onto new targets.
- **Killer falsification tests:**
  1. Regress $-\ln \text{Jaccard}_j(t_1, t_2)$ on $(\Delta\psi / \theta)^2$ across checkpoints; test sibling-absorption when a neuron drops an early cluster.
  2. **High-Power Converged Counterfactual (`Pythia-160M` from `step2000`, `4,000` steps, native `lr=3e-4`):** Hard pre-registered Manipulation Gate $\Delta\text{AUROC}_A \le -0.20$ and No-Collapse Gate $\Delta\text{val\_loss} \le +0.10$ (plus converged 4-layer synthetic Pre-LN/Post-Norm within `0.02` nats of Bayes-optimal $H^*$).

### Law 4 — Annealing Crystallization & Radial-Angular Decoupling (`Stage 1 → Stage 2`)
- **Order parameter:** Angular-to-Radial Velocity Ratio $\mathcal{R}_{\text{ang/rad}}(t) = \|\Delta \hat{w}_j(t)\|_2 / |\Delta \ln \|w_j(t)\|_2|$.
- **Formulation:** During pretraining ($\eta$ high), $\mathcal{R}_{\text{ang/rad}} \gg 1$ (high angular drift / identity turnover). During Stage-2 annealing ($\eta \to 0$ on high-quality `Dolmino` math/code mix), angular diffusion $D_\psi \propto \eta^2 / \|w\|^2$ freezes out ($\mathcal{R}_{\text{ang/rad}} \ll 1$), locking neuron identities (`Jaccard → 1`) while radial/gate sharpening boosts `F1(top 1%)` and `rot/nat(q=0.922)`.
- **Killer falsification test:** Measure $\mathcal{R}_{\text{ang/rad}}$, `Jaccard`, and `F1(top 1%)` across `OLMo-3-1025-7B` & `OLMo-2-1124-7B` `stage1 → stage2` annealing checkpoints.

### Law 5 — The Fisher-Valley Post-Training Phase Law (`Base → SFT → DPO → RLVR`, Unifying V4 + N13)
- **Empirical anchor (V4 + N13):** Pretraining creates a steep-curvature Zone-1 skeleton (`top 8%`, `F1 >> 1`) atop a flat Zone-2 bulk (`bot 92.2%`, `BPR = 0.987`). N13 showed `Olmo-3.1-7B-RL-Zero-Math` MATH-500 gain (`57.2% → 92.0%`) is recovered by DARE random `0.1%` rescaled `1/q` (`85.2%` vs `86.4%` full MLP delta) while top delta-norm neurons fail (`57.6%–63.8%`).
- **Order parameters:** Post-Training Localization Number $\Pi_{\text{loc}} = \frac{\mathbb{E}_{j \in \text{Z1}}[\|\Delta w_j\|^2]}{\mathbb{E}_{j \in \text{Z2}}[\|\Delta w_j\|^2]}$; DARE critical survival threshold $p_c \sim \frac{r_{\text{eff}} \log d_{\text{mlp}}}{d_{\text{mlp}}}$.
- **Formulation:** Maximizing $\mathbb{E}[R(\tau)] - \beta\,\text{KL}(\pi_\theta \| \pi_{\theta_0})$ preconditions updates by the base model's inverse Fisher curvature $\mathcal{F}_{jj}(\theta_0) \propto F_1(j)$:
  $$\Delta\theta_j^* \approx \frac{1}{\beta}\,\mathcal{F}_{jj}(\theta_0)^{-1}\,g_{\text{RL},j} \propto \frac{1}{\beta\,F_1(j)}\,g_{\text{RL},j}$$
  - **RLVR ($\beta > 0$, on-policy):** Steep Zone-1 peaks stay **pinned** ($\Pi_{\text{loc}} < 1$, `Jaccard > 0.85`, $\Delta F_1 \approx 0$); reasoning gains are deposited as a **delocalized, low-rank linear re-gating/re-routing operator** (`ΔW_gate`, `ΔW_down`) across the flat Zone-2 bulk, making DARE `0.1%` an unbiased Monte Carlo estimator down to $p_c \approx 10^{-3}$.
  - **SFT (moderate implicit $\beta_{\text{eff}}$):** Crossover regime—preserves most world-knowledge Zone-1 peaks while carving a narrow formatting/control-flow sliver (`<think>`, `\boxed{`).
- **Killer falsification tests:**
  1. **Double-Dissociation Bulk Ablation (`OLMo-3-7B` Base vs. `RL-Zero-Math` & `Think`):** Zeroing `bot 92.2%` must wreck MATH-500 pass@1 (`> 30 pp` drop, `rot/nat → ~1.0×`) while barely touching WikiText NLL (`~2%`), AND applying `ΔW_RL` *only* in Zone 2 (`q <= 0.922`) must recover `>= 75%` of the math gain while Zone-1-only recovers `< 20%`.
  2. **Spectral Low-Rank vs. Neuron-Basis Transplant & `ΔW_gate / ΔW_up / ΔW_down` Dissection:** Top-`r` SVD (`r <= 64`) of `ΔW_RL` must recover `>= 80%` of the gain with delocalized singular vectors (native-basis excess kurtosis `< 3`), while matched-norm top-`k` neurons fail.
  3. **3-Arm GRPO Counterfactual (`OLMo-2-1B-SFT` or `Qwen2.5-1.5B-Instruct`):** Freezing top-5% Zone-1 `F1` neurons vs. norm-matched random-5% neurons during GRPO directly tests whether RLVR requires privileged pretraining neurons.

---

## 2. Unified 6-Observable Lifecycle Telemetry Schema ($\mathcal{O}_1\text{–}\mathcal{O}_6$)

Measured at **every checkpoint $t$** on paired corpora ($D_{\text{pre}}$ general text + $D_{\text{post}}$ math/CoT traces), strictly in `fp32`/`fp64`, zero Procrustes, stratified by **lexical (`E_tok > 0.85`) vs. contextual (`E_tok < 0.70`)** neurons and **depth (`early / mid / late`)**:

1. **$\mathcal{O}_1$ Alignment-Free Feature–Neuron Gap:** $(\text{AUROC}_{\text{probe}}, \text{AUROC}_{\text{neuron}}, \Delta_{\text{align}})$ paired with `E_tok` & `step0` baselines.
2. **$\mathcal{O}_2$ Two-Sided Turnover & Weight Velocity:** $(J(t_a, t_b), \rho_{\text{union}}, \theta_{\text{in}}, \theta_{\text{gate}}, \theta_{\text{out}}, \mathcal{R}_{\text{ang/rad}})$ paired with split-half ceiling & frequency-matched random null.
3. **$\mathcal{O}_3$ Quantile 3-Factor `BPR_kl` & Layer Sparsity:** $(F_1, F_2, F_3, \text{BPR}_{\text{KL}})$ across `top 1% / top 7.8% / bot 92.2%` + `F1_init` + `KL_rot/KL_nat(q)` (both zero- and mean-ablation!) + Codex Haar-Fisher `<1%` gate.
4. **$\mathcal{O}_4$ Coherence-Gated Mode Geometry:** $(C_\perp, K^*, b_{\text{real}}, d_{\text{old}})$ restricted to $K^* \ge 2$ with 95% CIs + rotated $h_\perp$ null + Bogatyy `E_tok` bridge.
5. **$\mathcal{O}_5$ Output Routing & Vocabulary Readout:** $(\text{KL}_{\text{imm}}, \text{KL}_{h9}, H_{\text{vocab}}, \text{KL}(D_{\text{post}})/\text{KL}(D_{\text{pre}}))$ in alignment-free vocabulary space.
6. **$\mathcal{O}_6$ Adjacent-Phase Angular Shapley Attribution:** $(\phi_{\text{wt}}, \phi_{\text{up}})$ in `fp64` (`closure < 1e-10`) across each stage boundary.

---

## 3. High-Leverage Model Matrix & Phased Execution Roadmap (< $20 Spot Compute)

| Phase | Target Models & Exact Verified HF Checkpoints | Core Scientific Laws Tested | Est. Spot Cost |
|---|---|---|---|
| **Phase 1: Inception Microscope (`t = 0 → 5%`) + GELU Mean-Ablation Flip** | `Pythia-160M` (15 log ckpts `step0..7k`), `Pythia-6.9B` (10 ckpts + mean-ablation flip test), `OLMo-3-7B` (`stage1-step0, 1k, 2k, 4k, 7k, 28k, 71k`), `OLMo-2-0425-1B` (`step0, 300, 10k`) + 10-min Attention-Frozen `step0` kill-switch | **Laws 1, 2, 3** (`4-clock ignition`: $t_{\text{ignite}}^{\text{ctx}}$, $t_{\text{ignite}}^{F_1}$, $t_{\text{ignite}}^{\text{clean}}$, $t_{\text{commit}}$; token-vs-fraction collapse; GELU `0.76× → >1.5×` flip) | `~$2.50` |
| **Phase 2: Architecture × Scale × MoE Phase Diagram** | `OLMo-1-7B` (Pre-LN SwiGLU pivot), `OLMoE-1B-7B-0924` (Sparse MoE Goodfire bridge), `Pythia-{70M, 410M, 1.4B, 12B}` (scale ladder & exact `N*` inversion point) | **Law 2 + Scaling Laws** ($F_{1,\text{learned}} \propto N^{\alpha}$, inversion crossover $N^* \in [1\text{B}, 3\text{B}]$, MoE `F1` amplification + bulk isotropy) | `~$3.50` |
| **Phase 3: Full Post-Training Lifecycle & V4+N13 Double-Dissociation** | `OLMo-3-7B` (`Stage 1 → Stage 2 Dolmino → Think-SFT → Think-DPO → Think` AND `Base → RL-Zero-Math` bypassing SFT!) + `OLMo-2-7B` (`Stage 1 → Stage 2 → SFT → DPO → Instruct`) on $D_{\text{pre}}$ + MATH-500/GSM8K | **Laws 4 & 5** (Annealing crystallization $\mathcal{R}_{\text{ang/rad}} \ll 1$; Frozen Skeleton / Plastic Bulk; Zone-2-only vs Zone-1-only `ΔW_RL` transplant; top-`r` SVD vs top-`k` neurons; `ΔW_gate / ΔW_up / ΔW_down` dissection) | `~$6.50` |
| **Phase 4: High-Power Causal Counterfactual Suite** | (a) `Pythia-160M` `step2000 + 4,000` steps (`lr=3e-4`, 4 arms, Manipulation Gate $\Delta\text{AUROC}_A \le -0.20$); (b) Converged 4-layer synthetic Pre-LN/Post-Norm (`<0.02` nats from $H^*$); (c) `OLMo-2-1B-SFT` / `Qwen2.5-1.5B` 3-arm GRPO freezing top-5% `F1` vs random-5% neurons | **Direct Causal Proof of Laws 1, 3, 5** (hard pre-registered manipulation gates; zero underpowered claims) | `~$4.50` |
| **TOTAL** | **Full Inception ($t=0$) → Pretraining → Annealing → SFT → DPO → RLVR** | **All 5 Unified Physical Laws** | **`~$17.00`** |
