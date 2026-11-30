# Living Theory Synthesis (`studies/wave3_frontier/THEORY_SYNTHESIS.md`)

**Version:** `v1.0` (Pre-Registered Predictions Locked Prior to Wave-3 GPU Execution — `2026-11-30`)  
**Ground Truth Inputs:** Wave-2 persisted artifacts (`results/wave2_probes/{w2_plato_basis_mlp_out,w2_rosetta_basis,w2_rosetta_dense,w2_plato_dna}`), Gate-1 full-text literature audit (`0a1366f0`), Gemini 4 Carbon High formal derivations (`task-1120`), and dry Claude Code algebraic audit (`task-1121`).

---

## 1. Epistemic Status Registry (4-Tier Promotion Ladder)

| ID | Statement | Current Tier | Wave-3 Promotion Target |
|---|---|---|---|
| **H1 (J-Lens Sparsity Inversion Theorem)** | Supervised 1-backward gradient selection (`argmax (g · w_j) Δc_j`) systematically favors denser rotated bases `Q_{2Π} ∈ O(D)` over sparser privileged bases (JumpReLU SAEs, SwiGLU/GeGLU neurons, even orthonormal SVD) via 1-step FGSM sign-harvesting, inverting true basis privilege; Blind `|Δc|` & sign-free `unsup_jlens` eliminate this inversion (`E[⟨g, Δx_rot⟩ | ρ=0] = 0`). | **Proven Analytically + Observation (`N=1` Llama L16)** | **Law / Theorem** (replicate on `Llama-3.1-8B` L12/16/20 + `Gemma-2-9B` L10/20/30 across `in_dist_cf` & `plato_xfamily` + `pure_noise_jlens` + `Q_resid_d`) |
| **H2 (Clean Neurons vs SAEs Hook-Site & FVU Decomposition)** | At `mlp_out`, Native SwiGLU beats `Llama-Scope L16M-8x` (`+0.423` vs `+0.309` nats Blind adv, `1.75×` raw) with exact FVU prediction `R²_clean × Δlp0(SwiGLU_64) = 0.561 × 0.391 = +0.219` vs observed `+0.221` (`1.0%` err); at `resid_post`, `L16R-8x` delivers genuine privilege (`+1.385` vs SVD `-0.031`). | **Working Hypothesis (`N=1` Cross-Family)** | **Replicated Finding** (disentangle `FVU` vs intrinsic privilege via `in_dist_cf` + `32x/131k` SAEs on both `Llama-3.1-8B` & `Gemma-2-9B`) |
| **H3 (Sparse MoE Router Amplification Law)** | In zero-corpus cross-architecture neuron porting (`ROSETTA-ATLAS`), top-$K_r$/$E$ MoE routing acts as a Binomial distractor filter ($\mathbb{P}(\text{Bin}(8, K_r/E) \ge 4) = 8.97\times 10^{-4}$ for `128E` vs `1.13\times 10^{-2}` for `64E` vs `1.0` for Dense), yielding strict monotonicity `Dense < OLMoE-64E < Qwen3-128E`. | **Working Hypothesis (`Qwen3-128E` vs `Qwen2.5-Dense`)** | **Replicated Finding** (verify `Dense < OLMoE-64E < Qwen3-128E` + fix all 5 code/math inversions via unlabeled `60/20/20` calibration + identical-batch causal ablation) |
| **H4 (Single-Step J_KL vs Multi-Step Semantic Workspace Dissociation)** | Cross-family non-verbalized register/state transfer (`B2`) rides primarily on residual directions orthogonal to the immediate next-token KL Jacobian $J_{\text{KL}}$ even after stripping $\ge 90\%$ of local KL sensitivity ($k^* \in [128, 512]$). | **Observation (`k <= 31`, `0.5%` energy)** | **Replicated Finding** (full-rank `n_fit = 2,500`, exact $J_{\text{KL}}$ sweep `k ∈ {32, 128, 256, 512, 1024}` + orthogonal background padding) |

---

## 2. Exact Closed-Form Equations (Verified Numerically Before Wave-3)

### Theorem 1 — J-Lens / 1-Backward Gradient Sparsity Inversion
Let $W \in \mathbb{R}^{d \times D}$ have unit columns ($W W^\top \approx \frac{D}{d} I_d$), $\Delta c \in \mathbb{R}^D$ have $L_0$-sparsity $s \ll D$ with true signal alignment $\rho_{\text{true}} = \cos(g, W\Delta c)$, and $Q \sim \text{Haar}(O(D))$ (approximated to `<1e-6` orthogonality by $Q_{2\Pi}$). At write-norm-matched scale $L_{\text{nat}} = \|\Delta x_{\text{nat}}(k)\|_2$:

1. **Blind Selection ($\operatorname{arg\,top}_k |\Delta c_j|$):**
   $$\mathbb{E}\langle g, \Delta x_{\text{nat}}^{\text{blind}}(k)\rangle = \min\!\left(\frac{k}{s}, 1\right)\langle g, \Delta x\rangle, \qquad \mathbb{E}\langle g, \Delta x_{\text{rot}}^{\text{blind}}(k)\rangle = \sqrt{\min\!\left(\frac{k}{s}, 1\right)\left(\frac{k}{D} + 2\tau_{k/D}\phi(\tau_{k/D})\right)}\,\langle g, \Delta x\rangle,$$
   where $\tau_f = \Phi^{-1}(1 - f/2)$. For $k \ll D$, `Q_{2Π}` retains only $\sqrt{\gamma_{\text{blind}}(k, D)} \ll 1$ (`0.083` at $k=16, D=32768$) while injecting orthogonal noise $\implies$ **Native strictly dominates `Q_{2Π}`**.

2. **Supervised 1-Backward J-Lens / RelP ($\operatorname{arg\,top}_k (\Delta c_j u_j)$, $u = W^\top g$):**
   When $\rho_{\text{true}}$ is small (e.g., `l16_mlp_out` where full $\Delta x_{\text{mlp}}$ is $+0.026$ nats), `Q_{2Π}` smears $\Delta c$ across all $D$ coordinates and harvests the top-$k$ positive tail of the Bessel-$K_0$ normal product $XY$:
   $$\frac{\mathbb{E}\langle g, \Delta x_{\text{rot}}^{\text{jlens}}(k)\rangle}{L_{\text{nat}}\|g\|_2} \approx \sqrt{\frac{k}{d}\ln\!\left(\frac{e D}{2k}\right)} \quad \text{vs} \quad \frac{\mathbb{E}\langle g, \Delta x_{\text{nat}}^{\text{jlens}}(k)\rangle}{L_{\text{nat}}\|g\|_2} \approx \sqrt{\frac{s}{d}\,\mathcal{M}_1(\min(k/s, 1/2), 0)}.$$
   At $d=4096, D=32768, s=60.5$: `Q_{2Π}` harvests cosine **`0.154` ($k=16$), `0.270` ($k=64$), `0.438` ($k=256$)** vs Native capped at **`0.055`** (`2.8×–8.0×` inversion!). Even when $D=d=4096$ (`W_down SVD`), spectral heavy-tailedness ($s_{\text{eff}} \ll 4096$) still triggers inversion (`+0.617` vs `+0.466` at $k=64$).

3. **De-Confounded Remedies Tested in Wave-3:**
   - **Blind `|Δc|`** (`E[⟨g, Δx_rot⟩] ∝ √γ_blind << 1`, zero target label access).
   - **Sign-Free Unsupervised J-Lens** (`argmax ||J_top16 w_j||_2 |Δc_j|`): $\mathbb{E}[\langle g, \Delta x_{\text{rot}}\rangle \mid \rho_{\text{true}}=0] \equiv 0$.
   - **Ambient Residual-Space Rotation (`Q_resid ∈ O(d)`)**: $\widetilde{W} = Q_{\text{resid}} W$ preserves $\widetilde{W}^\top \widetilde{W} \equiv W^\top W$ with zero $\ker(W)$ leakage and matched per-item $L_0$.

### Mechanism 2 — MoE Binomial Router Filtering & Prose-Only Nullspace Inversion (`ROSETTA-ATLAS`)
- For an MoE with $E$ experts and top-$K_r$ routing ($p_0 = K_r / E$), `order_4` ($\ge 4/8$ prototypes routed) rejects irrelevant experts with probability $1 - \mathbb{P}(\text{Bin}(8, p_0) \ge 4)$:
  - `Qwen3-128E` ($p_0 = 1/16$): $8.97 \times 10^{-4}$ (`0.11` false experts / 128) $\to$ search pool pruned `98,304 → ~1,536`.
  - `OLMoE-64E` ($p_0 = 1/8$): $1.13 \times 10^{-2}$ (`0.72` false experts / 64) $\to$ intermediate amplification.
  - `Qwen2.5-Dense` ($p_0 = 1$): `18,944` unmasked neurons $\to$ swamped by unstandardized hub neurons.
- Under prose-only calibration (`d_A=4096 → d_B=2048`), uncalibrated code/math prototypes fall into $\ker(R)$ and route to Prose Expert `46` (`L24`), producing the exact Mann-Whitney inversion `AUROC ≈ q_pos(1 - q_prose/2) + (1 - q_pos)(1 - q_prose)/2 = 0.080` (`q_pos=0, q_prose=0.84`) observed on `python_code` (`0.076`). Adding unlabeled `60/20/20` prose+code+math calibration restores code/math into $\text{row}(R)$ and eliminates all 5 inversions.

---

## 3. Blind Quantitative Predictions Frozen Before Wave-3 GPU Runs
1. **Track A (`ROSETTA-ATLAS v2`):**
   - `prose_only` median coalition AUROC: `Dense < OLMoE-64E [0.68–0.79] < Qwen3-128E [0.79–0.83]`.
   - `mixed_60_20_20` on `Qwen3-128E` (`L16->L24`): 5 inverted concepts jump `0.211 → [0.68, 0.88]` (`0/5` inversions), 24-concept median rises to `[0.85, 0.91]`, `frac > 0.80` rises to `[66%, 82%]`; on `OLMoE-64E`: median rises to `[0.76, 0.86]`, `0/5` inversions.
2. **Track B (`PLATO-BASIS-TEST v2`):**
   - `in_dist_cf` on `Llama-3.1-8B L16`: `L16M-8x` `pert.fvu` drops `0.774 → [0.40, 0.48]`, `full_mlp_delta` reverses to beat `full_sae_recon` (`[+0.45, +0.85]` vs `[0.45×, 0.62×]`); `L16M-32x` (`131k`) drops `clean.fvu` to `[0.24, 0.33]` and closes `45–70%` of raw gap (testing whether native SwiGLU retains non-FVU privilege in `η_k` and across `Gemma-2-9B` `16k`/`131k`!).
   - `pure_noise_jlens` achieves `>= +0.30 nats` under `jlens_signed`, vs `<= 0` under `blind` & `unsup_jlens`; `Q_{2Π}` inverts `jlens_signed` across **both** `Llama-3.1-8B` and `Gemma-2-9B` on **both** `in_dist_cf` and `plato_xfamily`.
3. **Track C (`Workspace Dissociation`):**
   - $\mathcal{E}_{J_{\text{KL}}}(k)$ crosses `0.90` at $k^* \in [128, 256]$ and `> 0.97` by $k \in [512, 1024]$, while `B2` `non_j_remainder_k` retains `>= 80%` of full non-verbalized register transfer even at $k=512$–$1024$.
