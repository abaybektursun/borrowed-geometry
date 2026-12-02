# Theory Synthesis: Attribution–Faithfulness Circularity & the Two-Site Basis Law (`U1`)

This document states and proves the unified mathematical theory underlying **U1** (`studies/attribution_leakage/`). Every formula below matches the exact `fp32`/`fp64` implementations in [`schema.py`](schema.py), [`basis_algebra.py`](basis_algebra.py), [`relp_autograd.py`](relp_autograd.py), [`attribution_selectors.py`](attribution_selectors.py), and [`multilayer_circuits.py`](multilayer_circuits.py), and has zero fitted free parameters.

---

## 1. Setup & Notation

Fix a transformer layer $\ell$ and a target site $s \in \{\texttt{mlp\_out}, \texttt{resid\_post}\}$ with residual-stream dimension $d = d_{\text{model}}$. Let $M : \mathbb{R}^d \to \mathbb{R}$ denote a scalar behavioral faithfulness metric evaluated at the readout token on a contrastive clean/corrupt pair $(x_{\text{clean}}, x_{\text{corr}})$ — specifically, gold-answer log-probability $M(h) = \log p_\theta(y_{\text{gold}} \mid h)$ or standardized gold logit margin $\tilde{z}_{\text{gold}}(h) = (z_{\text{gold}}(h) - \mu_z(h)) / \sigma_z(h)$ (and, in multi-layer circuits, logit difference $\mathrm{LD}$ and $\mathrm{KL}$ divergence).

Let $W \in \mathbb{R}^{d \times D}$ be a unit-column basis/dictionary ($\|w_j\|_2 = 1$ for all $j \in \{1,\dots,D\}$, with $D \ge d$):
- **Orthonormal baselines ($D = d$):** `w_down_svd` ($W = U_{\text{SVD}}(W_{\text{down}})$) or `resid_pca_svd` ($W = U_{\text{PCA}}$), where $\Sigma_W := W W^\top = I_d$.
- **Native neural write bases ($D > d$):** SwiGLU / GeGLU `mlp_out` unit columns ($D = d_{\text{ff}}$) or routed 128-expert Sparse MoE unit columns ($D = E \cdot d_{\text{expert}} = 98{,}304$ for Qwen3-30B-A3B).
- **Overcomplete dictionaries ($D \gg d$):** SAEs (`8x` $= 32{,}768$, `32x`/`131k` $= 131{,}072$, MoE SAE `512x` $= 1{,}048{,}576$) and MLP Transcoders (`8x`, `32x`, `16k`).

For a clean-minus-corrupt coordinate delta $\Delta c \in \mathbb{R}^D$, a sparse Top-$k$ faithfulness intervention selects a support $S_k \subset \{1,\dots,D\}$ ($|S_k| = k$) and injects the residual-space write vector:
$$\Delta x_k = W P_{S_k} \Delta c = \sum_{j \in S_k} \Delta c_j \, w_j \in \mathbb{R}^d.$$

Let $g_{\text{eval}} := \nabla_h M(h_{\text{corr}}) \in \mathbb{R}^d$ be the evaluation metric gradient at the intervention site, and let $g_{\text{sel}} \in \mathbb{R}^d$ be the attribution vector used by a **signed attribution selector** to score feature $j$:
$$s_j := \Delta c_j \, (W^\top g_{\text{sel}})_j = \Delta c_j \, \langle w_j, g_{\text{sel}} \rangle, \qquad S_k := \operatorname*{arg\,top\text{-}k}_{j \in [D]} s_j.$$

This single formulation covers all four major signed attribution families:
1. **Attribution Patching (`AtP`):** $g_{\text{sel}} = g_{\text{eval}} = \nabla_h M(h_{\text{corr}})$.
2. **Integrated Gradients (`IG-10`, 10-point Gauss-Legendre):** $g_{\text{sel}} = \sum_{q=1}^{10} \omega_q \nabla_h M(h_{\text{corr}} + t_q (h_{\text{clean}} - h_{\text{corr}}))$.
3. **Relevance Propagation (`RelP`, `no-AH`):** $g_{\text{sel}} = g_{\text{RelP}}^{(\text{no-AH})}$ (`attn_mode="none"`: exact $0.5/0.5$ half-rule on SwiGLU/GeGLU gating, frozen RMSNorm/LayerNorm scale, activation identity-rule, with attention Q/K left unfrozen). Because unfrozen $\operatorname{softmax}(Q K^\top / \sqrt{d_k}) V$ is not degree-1 homogeneous, `no-AH` does not satisfy Euler conservation.
4. **Relevance Propagation with Attention Freezing (`RelP`, `AH`):** $g_{\text{sel}} = g_{\text{RelP}}^{(\text{AH})}$ (`attn_mode="freeze_qk"`: detaches `q_proj`/`k_proj` outputs so attention weights are treated as constants and relevance flows linearly through $V \to O$). `RelP (AH)` satisfies exact degree-1 Euler conservation across `fp32` synthetic SwiGLU, GeGLU, and MoE models (`rel_err <= 1.6e-6`, tested to `tol = 1e-5` in `test_u1_gate2.py`).

---

## 2. Theorem 1* — Exact Saturated Bessel-$K_0$ + $\Sigma_W$-Metric Circularity Law

Suppose $\Delta c$ carries **zero causal information** about the prompt or target — either:
- **`pure_noise`:** $\Delta c \sim \mathcal{N}(0, \sigma^2 I_D)$ i.i.d. isotropic Gaussian in dictionary space, or
- **`Q_{2\Pi}` (coordinate-space random orthogonal rotation):** $\Delta c_{\text{rot}} = Q_{2\Pi} \Delta c_{\text{nat}}$ via a Fast Walsh–Hadamard + random sign-flip orthogonal transform ($Q_{2\Pi}^\top Q_{2\Pi} = I_D$), which destroys all dictionary-to-feature correspondence while preserving exact $\|\Delta c\|_2$.

Because $g_{\text{sel}}$ is computed from the **same prompt and target metric $M$**, selecting the Top-$k$ coordinates maximizing $s_j = \Delta c_j u_j$ (where $u := W^\top g_{\text{sel}} \in \mathbb{R}^D$) aligns pure noise with $g_{\text{eval}}$ according to an exact closed-form law.

### Theorem 1* (Saturated Bessel-$K_0$ + Frame-Gram Alignment)
Let $W \in \mathbb{R}^{d \times D}$ have unit columns and Gram operator $\Sigma_W := W W^\top \in \mathbb{R}^{d \times d}$. Define the **frame effective eigenvalue along $g_{\text{sel}}$**:
$$\lambda_{\text{eff}}(W, g_{\text{sel}}) := \frac{\|\Sigma_W g_{\text{sel}}\|_2^2}{g_{\text{sel}}^\top \Sigma_W g_{\text{sel}}} = \frac{\|W u\|_2^2}{\|u\|_2^2}, \qquad u := W^\top g_{\text{sel}},$$
and the **$\Sigma_W$-warped gradient alignment**:
$$\cos_{\Sigma_W}(g_{\text{sel}}, g_{\text{eval}}) := \frac{\langle \Sigma_W g_{\text{sel}}, g_{\text{eval}} \rangle}{\|\Sigma_W g_{\text{sel}}\|_2 \, \|g_{\text{eval}}\|_2}.$$
Let $f := k / D_{\text{eff}} \in (0, 1)$ be the selected coordinate fraction ($D_{\text{eff}} = D$ for dense Gaussian noise / `Q_{2\Pi}`). Under standard normal coordinates $X_j \sim \mathcal{N}(0, 1)$ and standardized projections $Y_j := u_j / \sigma_u \approx \mathcal{N}(0, 1)$, the product $Z_j = X_j Y_j$ follows the exact normal-product distribution with density
$$p_Z(z) = \frac{1}{\pi} K_0(|z|), \qquad z \in \mathbb{R} \setminus \{0\},$$
where $K_\nu$ is the modified Bessel function of the second kind. Let $t_k \in \mathbb{R}$ be the unique upper-$f$ quantile satisfying $\mathbb{P}(Z > t_k) = f$, and define the **exact coordinate-space Bessel-$K_0$ selection cosine**:
$$\alpha_k(D_{\text{eff}}) := \frac{\mathbb{E}[Z \, \mathbf{1}_{Z > t_k}]}{\sqrt{\mathbb{E}[X^2 \, \mathbf{1}_{Z > t_k}]}} = \begin{cases} \dfrac{\frac{1}{\pi} t_k K_1(t_k)}{\sqrt{f + \frac{1}{\pi} t_k K_0(t_k)}}, & t_k > 0 \ (f < \tfrac{1}{2}), \\[10pt] \dfrac{1/\pi}{\sqrt{1/2}}, & t_k = 0 \ (f = \tfrac{1}{2}), \\[10pt] \dfrac{\frac{1}{\pi} |t_k| K_1(|t_k|)}{\sqrt{f - \frac{1}{\pi} |t_k| K_0(|t_k|)}}, & t_k < 0 \ (f > \tfrac{1}{2}). \end{cases}$$

Then the expected cosine similarity between the Top-$k$ signed-attribution noise write $\Delta x_k = W P_{S_k} \Delta c$ and the evaluation gradient $g_{\text{eval}}$ is given with **zero free parameters** by:
$$\widehat{\cos}(\Delta x_k, g_{\text{eval}}) = \cos_{\Sigma_W}(g_{\text{sel}}, g_{\text{eval}}) \cdot \frac{R}{\sqrt{1 + \max\!\left(0,\, 1 - \frac{1}{\lambda_{\text{eff}}}\right) R^2}}, \qquad R := \sqrt{\lambda_{\text{eff}}} \, \alpha_k(D_{\text{eff}}).$$

### Proof Sketch (Coordinate Decomposition & Write-Space Saturation)
1. **Exact Bessel moments:** Conditioning on $Y = y$, $Z = X Y > t$ ($t > 0$) means $X > t/y$ for $y > 0$ and $X < t/y$ for $y < 0$. Integrating Gaussian tails $\phi(t/|y|)$ against $\phi(y)$ using the integral representation $\int_0^\infty u^{\nu-1} \exp(-a u - b/u)\,du = 2(b/a)^{\nu/2} K_\nu(2\sqrt{ab})$ gives exact closed-form integrals:
   - $\mathbb{E}[X Y \, \mathbf{1}_{X Y > t}] = \frac{1}{\pi} t K_1(t)$,
   - $\mathbb{E}[X^2 \, \mathbf{1}_{X Y > t}] = \mathbb{P}(Z > t) + \frac{1}{\pi} t K_0(t) = f + \frac{1}{\pi} t K_0(t)$.
   Hence in $\mathbb{R}^D$, the selected noise vector $c_S := P_{S_k} \Delta c$ has exact cosine $\cos(c_S, u) \to \alpha_k(D_{\text{eff}})$ as $k$ grows.
2. **Projection through an overcomplete frame $W$:** Decompose $c_S \in \mathbb{R}^D$ orthogonally into its component along $\hat{u} = u / \|u\|_2$ and its orthogonal complement $c_\perp \perp u$:
   $$c_S = \|c_S\|_2 \Big(\alpha_k \hat{u} + \sqrt{1 - \alpha_k^2} \, \hat{c}_\perp\Big).$$
   Applying $W$ maps $\hat{u} \mapsto W \hat{u}$ with squared norm $\|W \hat{u}\|_2^2 = \lambda_{\text{eff}}$, while an isotropic random complement $\hat{c}_\perp \perp u$ in $\mathbb{R}^D$ satisfies $\mathbb{E}[\|W \hat{c}_\perp\|_2^2] \approx \frac{\operatorname{tr}(\Sigma_W) - \lambda_{\text{eff}}}{D - 1} \approx 1$ (since $\operatorname{tr}(\Sigma_W) = \sum_{j=1}^D \|w_j\|_2^2 = D$ for unit columns) and $\mathbb{E}[\langle W \hat{u}, W \hat{c}_\perp \rangle] = 0$.
3. **Exact norm saturation:** Substituting into $\mathbb{E}[\|W c_S\|_2^2]$:
   $$\frac{\mathbb{E}[\|W c_S\|_2^2]}{\|c_S\|_2^2} = \lambda_{\text{eff}} \alpha_k^2 + (1 - \alpha_k^2) = 1 + (\lambda_{\text{eff}} - 1)\alpha_k^2 = 1 + \left(1 - \frac{1}{\lambda_{\text{eff}}}\right) R^2.$$
   Note that for an orthonormal basis ($D = d, \Sigma_W = I_d$), $\lambda_{\text{eff}} = 1 \implies 1 - 1/\lambda_{\text{eff}} = 0$, recovering exact $\widehat{\cos} = \cos(g_{\text{sel}}, g_{\text{eval}}) \cdot \alpha_k(d)$ with zero saturation. For an anisotropic or overcomplete dictionary ($\lambda_{\text{eff}} \gg 1$), the denominator $\sqrt{1 + (1 - 1/\lambda_{\text{eff}}) R^2}$ prevents $\widehat{\cos}$ from exceeding $1$ (an earlier naive approximation $1 - \lambda_{\text{eff}}/D_{\text{eff}}$ fails to saturate; exact $1 - 1/\lambda_{\text{eff}}$ matches the exact $D \to \infty$ Bessel normal-product integral to $< 5 \times 10^{-5}$, and finite-$D$ Monte Carlo at $d=256, D=4096$ to $\sim 10^{-3}$).
4. **Directional projection onto $g_{\text{eval}}$:** Because $W \hat{u} = \Sigma_W g_{\text{sel}} / \|W^\top g_{\text{sel}}\|_2$, the expected inner product is $\langle W c_S, g_{\text{eval}} \rangle / (\|W c_S\|_2 \|g_{\text{eval}}\|_2) = \cos_{\Sigma_W}(g_{\text{sel}}, g_{\text{eval}}) \cdot \frac{R}{\sqrt{1 + (1 - 1/\lambda_{\text{eff}}) R^2}}$. $\blacksquare$

### Immediate Corollaries

#### Corollary 1 (Universal Leakage Across `AtP`, `RelP`, Case-B Midpoint `RelP`, and `IG-10`)
Any signed attribution method whose attribution vector $g_{\text{sel}}$ has non-zero $\Sigma_W$-alignment with the evaluation gradient ($\cos_{\Sigma_W}(g_{\text{sel}}, g_{\text{eval}}) > 0$) **necessarily** extracts positive first-order faithfulness gain $\Delta M(\Delta x_k) \approx \|\Delta x_k\|_2 \|g_{\text{eval}}\|_2 \, \widehat{\cos}(\Delta x_k, g_{\text{eval}}) > 0$ from pure Gaussian noise:
- **First-order (`AtP`):** $\cos_{\Sigma_W}(g_{\text{eval}}, g_{\text{eval}}) > 0$ is guaranteed by PSD $\Sigma_W \succeq 0$.
- **Path-integrated (`IG-10`):** Averaging $\nabla_h M$ along the straight line from $h_{\text{corr}}$ to $h_{\text{clean}}$ preserves $\cos_{\Sigma_W}(g_{\text{IG}}, g_{\text{eval}}) \in [0.34, 0.98]$ across all tested frames (`0.615` on Llama-3.1-8B L16 `sae_8x`, `0.85–0.96` on Qwen3-30B-A3B L30), yielding *stronger* noise leakage than `AtP` whenever $g_{\text{IG}}$ denoises local curvature!
- **Half-rule relevance propagation (`RelP`, both `no-AH` and `AH`):** Freezing RMSNorm/gating halves (and QK in `AH`) attenuates $\cos_{\Sigma_W}$ (e.g., on Llama-3.1-8B L16 `sae_8x`, from `0.622` to `0.444` [`no-AH`] and `0.288` [`AH`]) — reducing leakage by $\sim 30$–$55\%$ rather than eliminating it.
- **Case-B per-perturbation midpoint `RelP` (`0.5 * (g_pert + g_end)`):** Because a sparse Top-$k$ intervention moves $h$ only modestly in residual space, $\cos(g_{\text{pert}}, g_{\text{end}}) \approx 0.988$, so recomputing `RelP` around the intervened point yields virtually identical leakage (`|\Delta \text{odd } \tilde{z}_{\text{gold}}| \le 0.0079`: `-0.0079` on `sae_8x`, `+0.0028` on `sae_32x`).

#### Corollary 2 (Why Overcomplete SAEs/Transcoders Invert Below Orthonormal `W_down SVD` — Raw, Zero Norm-Matching!)
Even **without** norm matching, two compounding mechanisms make signed attribution severely penalize overcomplete sparse dictionaries relative to orthonormal `SVD`:
1. **Sparsity support ceiling ($L_0 \ll k$):** Real SAEs/Transcoders have finite active support $L_0 \approx 40$–$120$. Under signed `AtP`/`RelP`/`IG-10`, once $k$ exceeds the ~20–60 positively-signed active deltas ($\Delta c_j u_j > 0$), native SAE/Transcoder faithfulness **plateaus** (picking zero-delta features), whereas:
   - **`W_down SVD`** ($D = d$, dense coordinates $\Delta c \in \mathbb{R}^d$) has $\approx d/2 = 2{,}048$ positively-signed coordinates to cherry-pick, so raw `SVD` keeps climbing linearly with $\sqrt{k}$ until it surpasses `full_mlp` ceiling AND beats raw `SAE`/`Transcoder` by **$1.5\times$–$4.4\times$** at $k=256$!
   - **`Q_{2\Pi}`** (dense rotated coordinates in $\mathbb{R}^D$) has $\approx D/2$ positively-signed coordinates, so at $k=256$, `Q_{2\Pi}` beats native SAE/Transcoder by **`-0.74` to `-2.78` nats** (`adv_{Q_{2\Pi}} < 0`) across Stages 0, 1A, and 2!
2. **Write-energy factor $\sqrt{k/D}$ and $\Sigma_W$ anisotropy:** For raw unrescaled noise $\Delta c \sim \mathcal{N}(0, \sigma^2 I_D)$, the injected vector norm scales as $\|\Delta x_k\|_2 \propto \sqrt{k/D}$ (much larger for $D=d$ SVD than for $D=32d$ SAE), while under norm-matched controls, $\Sigma_W$ anisotropy ($\lambda_{\text{eff}} \approx 15$–$396$ for SAEs vs $\lambda_{\text{eff}} = 1$ for SVD) amplifies $R = \sqrt{\lambda_{\text{eff}}}\alpha_k(D)$ into strong noise alignment even at tiny $f = k/D$.

---

## 3. De-Confounded Evaluation: Four Cures & the `C8` Rademacher Odd-Component Theorem

### 3.1 Four Cures That Break the Circularity ($g_{\text{sel}} \perp g_{\text{eval}}$ or Unsigned)
1. **Label-free `blind` ($s_j = |\Delta c_j|$):** Uses zero gradient information ($g_{\text{sel}}$ absent). Pure noise is rotationally symmetric, so $\mathbb{E}[\langle \Delta x_k, g_{\text{eval}} \rangle] = 0$.
2. **Label-free `unsup_jlens` ($s_j = |\Delta c_j| \cdot \|J_{\text{next}}(w_j)\|_2$):** Weights basis directions by their *unsupervised* downstream residual sensitivity (random-probe Jacobian norm independent of the prompt's gold token), preserving $\mathbb{E}[\langle \Delta x_k, g_{\text{eval}} \rangle] = 0$ on pure noise.
3. **Unsigned gradient `atp_unsigned` ($s_j = |\Delta c_j \, (W^\top g_{\text{eval}})_j|$):** Drops the sign of $\Delta c_j u_j$. Because the distribution of $(\Delta c_j, -\Delta c_j)$ is symmetric under sign flip on pure noise, the first-order signed projection cancels identically ($\mathbb{E}[X_j Y_j \mid |X_j Y_j| > t] = 0$)!
4. **Strictly held-out 2-fold `prompt_split` ($s_j^{(A)} = \frac{1}{|B|} \sum_{i \in B} \Delta c_{i,j} (W^\top g_{\text{sel},i})_j$):** Aggregates signed attribution scores across the disjoint training fold $B$ and evaluates strictly on held-out fold $A$ (and vice versa). Because pure-noise coordinates $\Delta c_i$ on fold $A$ are statistically independent of fold-$B$ scores, $\mathbb{E}[\langle \Delta x_{k,i}, g_{\text{eval},i} \rangle] = 0$ identically!

### 3.2 Why `C8` Happens at `resid_post` — and Exact Cancellation via Paired Rademacher $\tilde{z}_{\text{gold, odd}}$
Even under completely label-free `blind` selection on `resid_post` `pure_noise`, a large-norm random perturbation $\Delta x$ can shift raw $\Delta \log p_0$ positively (e.g., $+0.50$ to $+0.69$ nats on Llama-3.1-8B L16 and Gemma-2-9B L10 `resid_post`!), seemingly mimicking leakage. Why?

Expand $M(h_{\text{corr}} + \Delta x)$ to second order in $\Delta x$:
$$M(h_{\text{corr}} + \Delta x) - M(h_{\text{corr}}) = \underbrace{\langle g_{\text{eval}}, \Delta x \rangle}_{\text{odd (1st-order directional)}} + \underbrace{\frac{1}{2} \Delta x^\top H_M \Delta x}_{\text{even (2nd-order disruption)}} + O(\|\Delta x\|^3).$$
At `resid_post`, the clean-corrupt state norm $\|\Delta h\|_2$ is large, and the corrupt prompt starts with high confidence in the **wrong** (corrupt) answer ($p_{\text{corr}}(y_{\text{wrong}}) \gg p_{\text{corr}}(y_{\text{gold}})$). Injecting *any* large isotropic noise $\pm \Delta x$ degrades the corrupt model's confidence (flattening the softmax / reducing $z_{\text{corrupt}}$), which raises $\log p(y_{\text{gold}})$ via the **even-order entropy-flattening term** $\frac{1}{2} \Delta x^\top H_M \Delta x > 0$ — completely independent of the sign of $\Delta x$!

**Theorem 2 (`C8` Paired Rademacher Odd/Even Dissection).** Evaluating every intervention at both $+\Delta x$ and $-\Delta x$ defines the exact odd (directional) and even (disruption) components:
$$\Delta M_{\text{odd}}(\Delta x) := \frac{M(h_{\text{corr}} + \Delta x) - M(h_{\text{corr}} - \Delta x)}{2}, \qquad \Delta M_{\text{even}}(\Delta x) := \frac{M(h_{\text{corr}} + \Delta x) + M(h_{\text{corr}} - \Delta x)}{2} - M(h_{\text{corr}}).$$
1. Every even-order Taylor term (residual-norm explosion, LayerNorm rescaling, softmax entropy flattening) cancels **identically** in $\Delta M_{\text{odd}}$:
   $$\Delta M_{\text{odd}}(\Delta x) = \langle g_{\text{eval}}, \Delta x \rangle + O(\|\Delta x\|^3).$$
2. For any unbiased / label-free / held-out selector on isotropic noise ($\Delta x \stackrel{d}{=} -\Delta x$), $\mathbb{E}[\Delta M_{\text{odd}}(\Delta x)] = 0$ **exactly** (not merely asymptotically!), whereas signed attribution (`AtP`, `RelP`, `IG-10`) produces massive $\Delta M_{\text{odd}} \gg 0$ ($+13\sigma$ to $+17\sigma$).
3. Using the scale-invariant standardized gold logit $\tilde{z}_{\text{gold}} = (z_{\text{gold}} - \mu_z)/\sigma_z$ removes final-LayerNorm temperature scaling so $\tilde{z}_{\text{gold, odd}}$ isolates pure directional target recovery while $\tilde{z}_{\text{gold, even}}$ explicitly measures off-manifold disruption.

---

## 4. Multi-Layer Circuits & Three Aggregation Regimes (`Stage-1B`)

Standard mechanistic interpretability circuit benchmarks (e.g., `SVA`, `MIB IOI`) evaluate simultaneous multi-layer patching across a layer band $\mathcal{L}$ using:
- Normalized logit-difference recovery $F_{\mathrm{LD}}(C) = \frac{\mathrm{LD}(C) - \mathrm{LD}(\emptyset)}{\mathrm{LD}(\mathcal{L}_{\text{all}}) - \mathrm{LD}(\emptyset)}$,
- Normalized KL recovery $F_{\mathrm{KL}}(C) = 1 - \frac{\mathrm{KL}(p_{\mathcal{L}_{\text{all}}} \| p_C)}{\mathrm{KL}(p_{\mathcal{L}_{\text{all}}} \| p_\emptyset)}$,
- Area-under-faithfulness **CPR** (higher better) and deviation-from-ceiling **CMD** (lower better), plus paired odd-component **$\mathrm{CPR}_{\text{odd}}$**.

Crucially, Theorem 1* distinguishes three aggregation regimes practiced in the literature:
1. **Per-item signed attribution** (`atp_per_item`, `relp_per_item`, `ig10_per_item`): Full per-prompt gradient leakage ($\widehat{\cos} \propto \alpha_k(D)$), causing severe pure-noise fabrication (`F_LD >> 1`, overshooting the full 5-layer ceiling!) and basis inversion (`Q_{2\Pi}` and `SVD` beating SAEs/Transcoders).
2. **In-sample dataset-level aggregation** (`atp_insample`, `relp_insample`, `ig10_insample` — standard in many circuit-discovery papers that average attribution scores over the evaluation set itself): Still **leaks** on pure noise because item $i$'s own score enters the dataset mean $\bar{s}_j = \frac{1}{N}\sum_{m=1}^N s_{m,j}$ with weight $1/N$, giving an attenuated yet systematically positive $\sim 1/\sqrt{N}$ leakage bias whenever $D$ is large ($D \gg N$) or evaluation items share structural gradient alignment!
3. **Strictly held-out 2-fold `prompt_split`** (`atp_prompt_split`, `relp_prompt_split`, `ig10_prompt_split`): Completely eliminates in-sample circularity ($\mathbb{E}[\text{noise } F_{\mathrm{LD, odd}}] = 0$ identically), exposing true cross-prompt circuit generalization vs per-prompt overfitting.

---

## 5. Part II — The Two-Site Basis Law Across Architectural Paradigms

Once attribution circularity (`Theorem 1*`) and even-order disruption (`Theorem 2`) are removed, a sharp **architectural dichotomy** governs which basis forms the causal write primitives at each site:

| Site | Generative Computation | Predicted De-Confounded Winner | Mechanism |
| --- | --- | --- | --- |
| **`mlp_out`** | Elementwise gated nonlinearity (`SwiGLU`, `GeGLU`, or Top-$K$ routed `Sparse MoE`) mapped linearly through `W_down` | **Native MLP / MoE neurons** $>$ Transcoders $>$ SAEs $\gg$ `W_down SVD` | The privileged gating nonlinearity (`SiLU(W_gate x) ⊙ W_up x`, `GELU(W_gate x) ⊙ W_up x`, or expert router × SwiGLU) physically aligns causal write coordinates with columns of `W_down`. Overcomplete SAEs/Transcoders split single causal neurons across multiple polysemantic/correlated dictionary atoms and incur finite reconstruction FVU. |
| **`resid_post`** | Cumulative additive superposition of all upstream attention heads + MLPs (no privileged coordinate basis) | **Overcomplete SAEs** $\gg$ `resid_pca_svd` (by $10\times$–$22\times$ in de-confounded $\mathrm{adv}_{Q_{\text{resid}}}$ at $k=256$) | Because no privileged coordinate axis exists in the residual stream, linear orthogonal `PCA/SVD` smears sparse features across dense components (collapsing toward its $Q_{\text{resid}}$ null at $k=256$), whereas overcomplete SAEs recover sparse superposed features cleanly above both $Q_{2\Pi}$ and $Q_{\text{resid}}$ nulls. |

---

## 6. Empirical Validation Summary (Zero Free Parameters)

### 6.1 Theorem 1* Saturated Bessel-$K_0$ + $\Sigma_W$ Cosine Fit Across All Paradigms

All 324 signed-attribution cells across Dense SwiGLU (`Llama-3.1-8B`), Dense GeGLU (`Gemma-2-2B`), pure `float32`, and 128-Expert Sparse MoE (`Qwen3-30B-A3B` up to $D = 1{,}048{,}576$, $512\times$, $\lambda_{\text{eff}} \in [1, 790]$) pass Gate-4 parity with `0` errors:

| Stage | Models / Sites / Bases | Cells ($n$) | `Q_{2\Pi}` Fit ($R^2$ / $r$ / MAE) | `pure_noise` Fit ($R^2$ / $r$ / MAE) |
| --- | --- | ---: | :---: | :---: |
| **Stage-0B** (`bf16`) | Llama-3.1-8B L16 `mlp_out` (`sae_8x`, `sae_32x`, `swiglu_mlp`, `w_down_svd`) | `48` | **`0.9866`** / `0.9953` / `0.0052` | **`0.9069`** / `0.9700` / `0.0175` |
| **Stage-1A** (`bf16`) | Llama-3.1-8B L12/L16 (incl. `LXTC-{8x,32x}`) + Gemma-2-2B L6/L10 (`mlp_out` & `resid_post`, incl. `TC-16k`) | `180` | **`0.9974`** / `0.9987` / `0.0032` | **`0.9670`** / `0.9917` / `0.0137` |
| **Stage-1A `fp32` Anchor** | Llama-3.1-8B L16 `mlp_out` (`sae_8x`, `swiglu_mlp`) in pure `float32` | `24` | **`0.9995`** / `0.9999` / `0.0015` | **`0.8701`** / `0.9797` / `0.0232` |
| **Stage-2 Sparse MoE** (`bf16`) | Qwen3-30B-A3B L30 `mlp_out` (`1.05M` `512x` MoE SAE, `98k` Native MoE, `W_down SVD`; `in_dist_cf` & `mib_ioi`) | `72` | **`0.9999`** / `0.9999` / `0.0014` | **`0.9992`** / `0.9997` / `0.0037` |

Notice the asymptotic scaling predicted by Theorem 1*: as dictionary width grows to $D = 1{,}048{,}576$ (`Qwen3-30B-A3B` 128E MoE SAE, $\lambda_{\text{eff}} = 601$–$790$), finite-$D$ concentration tightens so that zero-free-parameter predictions match empirical `pure_noise` cosine to `MAE = 0.0037` ($R^2 = 0.9992$, $r = 0.9997$) — e.g. `moe_sae_1M` `atp_signed` $k=256$ (`in_dist_cf`): predicted `+0.6341` vs empirical `+0.6334` (`|err| = 0.0007`).

### 6.2 Stage-1B Multi-Layer 5-Layer Circuit Verification (`SVA` & `MIB IOI`, `n = 100`)

Across `Llama-3.1-8B` (`L10,12,14,16,18`) and `Gemma-2-2B` (`L4,6,8,10,12`), `3,456` cells (`345,600` paired rows, Gate-4 `0` errors) confirm all three theoretical aggregation regimes and the 4-way `mlp_out` basis ordering:

| Model / Benchmark (5-Layer Ceiling $F_{\mathrm{LD}}$) | Label-Free (`blind` / `unsup_jlens` / `|AtP|`) Pure-Noise `CPR` | Held-Out 2-Fold (`prompt_split`) Pure-Noise `CPR` | In-Sample Dataset (`atp`/`relp_insample`) Pure-Noise `CPR` | Per-Item Signed (`AtP`/`RelP`/`IG-10`) Pure-Noise `CPR` | De-Confounded (`blind`) Basis Ordering (`CPR`) |
| --- | :---: | :---: | :---: | :---: | --- |
| **Llama-3.1-8B `SVA`** (`0.230`) | `-0.000` to `+0.037` | `+0.000` to `+0.036` | `+0.036` to `+0.119` | **`+0.301` to `+0.732`** (`3.2×` ceiling) | `SwiGLU (0.181)` $>$ `TC-8x (0.103)` $>$ `SAE-8x (0.099)` $\gg$ `SVD (0.013)` |
| **Llama-3.1-8B `MIB IOI`** (`0.011`) | `-0.006` to `+0.005` | `-0.001` to `+0.003` | `+0.004` to `+0.047` | **`+0.039` to `+0.294`** (`27×` ceiling) | All $\approx 0.00$ (honest null: MLPs do not drive IOI) |
| **Gemma-2-2B `SVA`** (`0.051`) | `-0.007` to `+0.007` | `-0.006` to `+0.005` | `+0.017` to `+0.054` | **`+0.177` to `+0.385`** (`7.5×` ceiling) | `GeGLU (postnorm, 0.038)` $>$ `TC-16k (0.018)` $>$ `SAE-16k (0.013)` $>$ `SVD (0.009)` |
| **Gemma-2-2B `MIB IOI`** (`0.001`) | `-0.001` to `+0.002` | `-0.000` to `+0.001` | `+0.001` to `+0.020` | **`+0.014` to `+0.165`** (`165×` ceiling) | All $\approx 0.00$ (honest null: MLPs do not drive IOI) |
