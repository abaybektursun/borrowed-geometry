# Theory Synthesis: Forced-System Jacobian Lenses & Reliance Shaping for CellGemma (`CW1`, `v1.1`)

This document states the mathematical framework and pre-registered hypothesis registry for `studies/cellgemma_workspace/`. Every equation corresponds directly to `fp32`/`fp64` code in [`ple_relp.py`](ple_relp.py) and [`forced_jlens.py`](forced_jlens.py). Revised from `v1.0` after three independent pre-GPU audits (official `google/cellgemma-e4b` `engine.py`/tokenizer parity, dry code/infra audit, and mathematical/experimental-design audit).

---

## 1. Gemma 4 E4B as a Forced Hybrid-Attention Dynamical System

In `google/cellgemma-e4b` (`Gemma4ForCausalLM`, $L = 42$, $d = 2560$, $d_{\text{ple}} = 256$, $V = 282{,}240$ containing $|\mathcal{G}| = 19{,}881$ single-token HGNC protein-coding genes: `19,721` added at `tid >= 262144` plus `160` base-vocab tokens including `TNF`, `SRC`, `MET`, `ATM`, `CRP`), layer $\ell \in \{0,\dots,L-1\}$ evolves $h^{(\ell)} \in \mathbb{R}^{T \times d}$ from $(h^{(0)}, p_{\text{tok}})$ as:
$$p_{\text{ctx}}^{(\ell)} = \operatorname{RMSNorm}\!\left(\frac{1}{\sqrt{d}}(W_{\text{model\_proj}} h^{(0)})_\ell\right), \qquad p^{(\ell)} = \frac{1}{\sqrt{2}}\left(p_{\text{ctx}}^{(\ell)} + p_{\text{tok}}^{(\ell)}\right),$$
$$h_{\text{mid}}^{(\ell)} = h^{(\ell)} + \operatorname{RMSNorm}\!\left(\operatorname{Attn}^{(\ell)}(\operatorname{RMSNorm}(h^{(\ell)}))\right),$$
$$h'^{(\ell)} = h_{\text{mid}}^{(\ell)} + \operatorname{RMSNorm}\!\left(\operatorname{MLP}^{(\ell)}(\operatorname{RMSNorm}(h_{\text{mid}}^{(\ell)}))\right),$$
$$h^{(\ell+1)} = \gamma_\ell \left[h'^{(\ell)} + \operatorname{RMSNorm}\!\Big(W_{\text{out}}^{(\ell)}\big(\phi(W_{\text{gate}}^{(\ell)} h'^{(\ell)}) \odot p^{(\ell)}\big)\Big)\right],$$
where $\phi$ is `gelu_pytorch_tanh`, $\gamma_\ell$ is `layer_scalar`, and $p_{\text{tok}}^{(\ell)} = \sqrt{d_{\text{ple}}}\, E_{\text{PLE}}[x, \ell]$ is looked up from the $3.035\text{B}$-parameter `embed_tokens_per_layer` table.

### Structural Constraints Verified from `modeling_gemma4.py`, `tokenizer.json`, and `config.json`
1. **Non-Markovian Exogenous Forcing:** Because $p^{(\ell)}$ enters every layer $\ell$, $\frac{dh^{(L)}}{dh^{(0)}} \neq \prod_{\ell=0}^{L-1}\frac{\partial h^{(\ell+1)}}{\partial h^{(\ell)}}$, and $\frac{\partial}{\partial h^{(0)}}$ completely misses the $p_{\text{tok}}$ pathway. Total token influence decomposes into residual transport plus downstream PLE re-injection:
   $$\frac{d h_{t'}^{(L)}}{d x_s} = \frac{\partial h_{t'}^{(L)}}{\partial h_s^{(\ell)}} \frac{\partial h_s^{(\ell)}}{\partial x_s} + \sum_{k=\ell+1}^{L-1} \frac{\partial h_{t'}^{(L)}}{\partial h_s^{(k+1)}} \frac{\partial h_s^{(k+1)}}{\partial p_s^{(k)}} \frac{\partial p_s^{(k)}}{\partial x_s}.$$
2. **Exact KV-Sharing Causal Wall (`L_share = 24`):** Layers $\ell \in \{24,\dots,41\}$ have zero `k_proj`/`v_proj` weights and read frozen $(K, V)$ stored at Layer $22$ (sliding) and Layer $23$ (global). Consequently, for all token positions $s < t$ and all KV-shared layer inputs $m \ge 24$:
   $$\frac{\partial h_{\text{final}, t}}{\partial h_{\text{in}, s}^{(m)}} \equiv 0.$$
3. **Sliding-Window Routing Bottleneck (`W = 512`, Real Prompt Length `~4,246–5,000` Tokens):** Because bare gene tokens emit a separate `▁` space token (`236743`) between every consecutive gene, official wrapped Rapamycin prompts span **`4,246` tokens** (`Drug SMILES:` to generation lag = **`4,177` tokens**, `8.2x` the `512`-token sliding window; cytokine KG prompts reach `~5,000` tokens). Direct cross-section attention from generation slots to `Perturbation` or `Source:` exists solely at $\mathcal{L}_{\text{glob}} = \{5, 11, 17, 23, 29, 35, 41\}$, with all K,V writes terminating at $\mathcal{L}_{\text{write}} = \{5, 11, 17, 23\}$. Although 20 pre-shared sliding layers have an algebraic multi-hop horizon of $20 \times 511 = 10{,}220$ tokens, `audit_global_funnel_share` detaches both `v_proj` and `k_proj` on global layers (bit-exact forward pass) to measure exact empirical global-funnel energy share $1 - \|g_{\text{slide}}\|_F^2 / \|g_{\text{full}}\|_F^2$ and $\cos(g_{\text{glob}}, g_{\text{slide}})$.

---

## 2. Proposition 1 — Exact Joint Euler Degree-1 Conservation for PLE-RelP

Standard `RelP` (`studies/attribution_leakage/relp_autograd.py`) installs `LN-rule` on RMSNorms (including Gemma 4's `v_norm` and `per_layer_projection_norm`), `Identity-rule` + `Half-rule` on `mlp.act_fn` and `mlp.up_proj`, `AH-rule` (`freeze_qk`) on `q_proj`/`k_proj`, and `Identity-rule` on `final_logit_softcapping`. Leaving Gemma 4's PLE Hadamard product $\phi(W_{\text{gate}}^{(\ell)} h'^{(\ell)}) \odot p^{(\ell)}$ unpatched breaks Euler conservation (`rel_err = 2.499` on `L=12` real mini `Gemma4ForCausalLM`).

**PLE-RelP Rule (`ple_mode="half_rule"`, `ple_relp.py`):**
Apply `Identity-rule` + `0.5 Half-rule` on `layer.act_fn` and `0.5 Half-rule` on `per_layer_input` entering each `Gemma4TextDecoderLayer`. Forward logits are bit-exact (`fwd_max_diff = 0.000e+00`) and any output logit $y = z_{t', g}$ obeys exact joint Euler degree-1 conservation:
$$\underbrace{\left\langle h^{(0)},\, \nabla^{\text{PLE-RelP}}_{h^{(0)}} y \right\rangle}_{R_{\text{res}}(y)} + \underbrace{\sum_{\ell=0}^{L-1} \left\langle p_{\text{tok}}^{(\ell)},\, \nabla^{\text{PLE-RelP}}_{p_{\text{tok}}^{(\ell)}} y \right\rangle}_{R_{\text{ple}}(y)} = y.$$
To avoid sign cancellation across tokens and layers when reporting PLE attribution share, we keep the signed Euler error $|R_{\text{res}} + R_{\text{ple}} - y| / |y|$ as the conservation check and compute the uncancelled token-layer L1 share:
$$\text{PLE-Share}_{L_1}(y) = \frac{\sum_{t,\ell} |\langle p_{\text{tok}, t, \ell},\, g_{p_{\text{tok}}, t, \ell} \rangle|}{\sum_t |\langle h_{0,t},\, g_{h_0, t} \rangle| + \sum_{t,\ell} |\langle p_{\text{tok}, t, \ell},\, g_{p_{\text{tok}}, t, \ell} \rangle|}.$$

---

## 3. Two-Branch Sign-Conditioned Gene Jacobian Lens (`Forced-J++`)

At the end of `<bos><|turn>user\n...Target: <turn|>\n<|turn>model\n`, the next token predicted by CellGemma is a **sign token** (`+` id `236862` or `-` id `236772`), NOT a gene token. Gene symbols are emitted at the immediately following slot (`+GENE` or `-GENE`). Therefore, subtracting $(J^+ - J^-)$ on an unconditioned bare `Target:` hidden state mixes mismatched domains and reads off-grammar probability mass.

**Exact Two-Branch Conditioning (1 prompt prefill + 1 batched `B=2, T=1` step):**
Append `[plus_id]` and `[minus_id]` in parallel to obtain sign-conditioned hidden states $(h_{t',+}^{(\ell)}, h_{\text{final},+})$ and $(h_{t',-}^{(\ell)}, h_{\text{final},-})$ plus sign log-priors $\log P(\pm \mid \text{ctx})$. The exact 1-step signed gene score is:
$$s_g^{\text{exact}} = \Big(\log P(+ \mid \text{ctx}) + \log P(g \mid \text{ctx}, +)\Big) - \Big(\log P(- \mid \text{ctx}) + \log P(g \mid \text{ctx}, -)\Big).$$

**Separate Post-RMSNorm Branch Lenses:**
Differentiate the **post-`self.norm`** hidden state $h_{\text{final}, \pm}$ (where `LN-rule` already includes exact $\operatorname{diag}(g_{\text{norm}}) / \operatorname{rms}_{\pm}$, preventing double-scaling or $\operatorname{rms}_+/\operatorname{rms}_-$ mismatch):
$$J_\ell^{+, B} = \sum_{i=1}^E w_{i,\ell}^+ \, \mathbb{E}_c\!\left[\frac{\partial_{\text{PLE-RelP}} h_{\text{final}, +}}{\partial h_s^{(\ell)}} \;\middle|\; s \in B,\, h_s^{(\ell)} \in C_{i,\ell}\right], \qquad J_\ell^{-, B} = \sum_{i=1}^E w_{i,\ell}^- \, \mathbb{E}_c\!\left[\frac{\partial_{\text{PLE-RelP}} h_{\text{final}, -}}{\partial h_s^{(\ell)}} \;\middle|\; s \in B,\, h_s^{(\ell)} \in C_{i,\ell}\right].$$
- For cross-section write layers $\ell \in \{5, 11, 17, 23\}$ ($s \in B \in \{\text{SMILES}, \text{DrugName}, \text{Source}\}$), compute separate branch readouts $\Lambda_{g, \ell, +}^B = (W_{U,\mathcal{G}} J_\ell^{+, B} \bar{h}_B^{(\ell)})_g$ and $\Lambda_{g, \ell, -}^B = (W_{U,\mathcal{G}} J_\ell^{-, B} \bar{h}_B^{(\ell)})_g$.
- For same-position read layers $\ell \in \{29, 35, 41\}$, apply $J_\ell^{+,\text{self}}$ to $h_{t', +}^{(\ell)}$ and $J_\ell^{-,\text{self}}$ to $h_{t', -}^{(\ell)}$ separately.
- Fit signed expert weights $w^+$ and $w^-$ **separately** with multi-positive margin loss over all ground-truth up/down DEGs and unit-sphere projection (`condense_expert_jacobians_linearized`).

---

## 4. Scale-Normalized `CovariancePooledJDecode` & Manifold-Constrained Oblique Patching

To prevent memorizing training `Source:` donors (and to remain invariant across assay library-size shifts between `Tahoe`, `SciPlex`, and `Parse`), `CovariancePooledJDecode` extracts `Source:` hidden states at Layer 23 (where RoPE + causal attention preserve rank order $1 \dots 1000$), projects via frozen top-$r$ PCA `cov_proj` ($r=16$, slashing trainable `Source:` params below `15k`), computes **centered correlation-normalized** second moments $R = D^{-1/2}\Sigma D^{-1/2}$ plus $[\log\|\mu\|_2, \log\operatorname{tr}(\Sigma)]$, and feeds `[Lambda_raw, zscore_across_G(Lambda), log1p(x_base)]` through a FiLM-modulated head into the NaN-free exact `engine.py` $C^1$-smooth positivity bound (`cellgemma_positivity_bound`).

**Manifold-Constrained Oblique J-Space Patching (`oblique_jspace_patch`):**
Given unit-normalized pathway/cytokine atoms $\hat{V} \in \mathbb{R}^{d \times K}$, solve the Tikhonov-regularized oblique update $h_{\text{patched}} = h + \alpha \hat{V}(\hat{V}^\top\hat{V} + \lambda I_K)^{-1}\hat{V}^\top(c^* - \hat{V}^\dagger h)$ subject to step trust region $\|\Delta h\|_2 \le \tau_{\max}\|h\|_2$ and optional spherical norm preservation $\|h_{\text{patched}}\|_2 = \|h\|_2$ (preventing downstream `Gemma4RMSNorm` from shrinking orthogonal cell-identity coordinates $(I - P_V)h$).

---

## 5. Multi-Output `J-MRS` + Anti-Product-Code & RBF-HSIC Bounds

1. **Multi-Output Gene-Jacobian Reliance Shaping (`J-MRS`):** Slice $h^{(\ell)}$ strictly at `[target_pos]` and `DrugName` tokens across $\ell \in \{17, 23\}$ (avoiding $1/T$ dilution across `Source:`), wrap forward passes in `sdpa_math_context()` (`SDPBackend.MATH`, required for 2nd-order attention backward), and apply Hutchinson trace estimation to pre-softcap two-branch gene logits (`jmrs_jacobian_reliance_loss`).
2. **Closing All Three Product-Code Blind Spots (Goodfire `arXiv:2611.07071` Prop. 3–4):**
   Pure second-moment cross-covariance $\omega_{\text{anti-prod}} = \|\operatorname{Cov}(\operatorname{tri}(z z^\top), \tilde{x}_{\text{nuis}})\|_2^2$ catches additive-plus-product codes $h = x_c + x_{\text{nuis}} B x_c$ with symmetric $B$, yet vanishes identically on (i) pure odd codes $h = x_{\text{nuis}} B x_c$ with binary $x_{\text{nuis}} \in \{\pm 1\}$, (ii) skew-symmetric conditional rotations $B^\top = -B$, and (iii) components orthogonal to $U$. We close all three by:
   - Choosing $U = \operatorname{orth}([U_{\text{core}}, U_{\text{resid}}, S_{\text{JL}}])$,
   - Pairing `anti_product_code_cov_loss` with **`rbf_hsic_loss`** (detecting skew-symmetric and pure-odd nonlinear encodings inside `col(U)`, verified in Gate-2 unit tests),
   - Adding an online 2-layer L3 adversarial probe during Stage-3 LoRA training plus direct paired representation invariance $\|h_{23, t'}(\text{Name+SMILES}) - h_{23, t'}(\text{Swapped+SMILES})\|_2^2$ for lexical shortcuts, audited across **L1–L4 + L4-PLE**.

---

## 6. Exact 4-Prompt Counterfactual Bilinear + Gate-Threshold Epistasis

Because combinatorial perturbations $(A, B)$ are discrete token spans, we evaluate 4 prompts sharing identical `Source:` ($P_0$: `PBS`, $P_A$: $A$, $P_B$: $B$, $P_{AB}$: $A+B$) at the sign-conditioned gene slot. With $\Delta_X f := f(P_X) - f(P_0)$, the non-additive MLP (or PLE) hidden interaction $\Delta_{\text{int}} m_n = m_n(P_{AB}) - m_n(P_A) - m_n(P_B) + m_n(P_0)$ decomposes into:
$$\mathcal{E}_n^{\text{cross}}(A, B) = \Delta_A \phi(g_n)\,\Delta_B u_n + \Delta_B \phi(g_n)\,\Delta_A u_n,$$
$$\mathcal{E}_n^{\text{gate}}(A, B) = \big[\phi(g_0 + \Delta_A g_n + \Delta_B g_n) - \phi(g_A) - \phi(g_B) + \phi(g_0)\big]\, u_n(P_{AB}),$$
attributed to target gene $g$ via the **unscaled** PLE-RelP sensitivity $\left.\frac{\partial^{\text{PLE-RelP}} z_g^\pm}{\partial m_n}\right|_{P_{AB}} \cdot (\mathcal{E}_n^{\text{cross}} + \mathcal{E}_n^{\text{gate}})$ (`compute_counterfactual_epistasis`).

---

## 7. Pre-Registered Hypothesis Registry

| ID | Hypothesis | Falsifier / Kill Condition | Tier / Status |
| :--- | :--- | :--- | :--- |
| **`H_CW1`** | Cross-section `SMILES -> Target` routing funnels primarily (`>= 80%` energy share via `audit_global_funnel_share`) through pre-KV-sharing global layers (`L05, L11, L17, L23`), and cross-position Jacobian drops to exact `0` at `l >= 24`. | Sliding multi-hop carries `> 20%` (`global_funnel_energy_share < 0.80`), or non-zero cross-position gradient appears at `l >= 24`. | `OPEN` (Stage 0) |
| **`H_CW2`** | On verified Tahoe-100M drugs, `Drug name:` tokens and PLE static lookups carry `>= 25%` value-only PLE-RelP attribution relative to `Drug SMILES:`, causing `Swapped-Name` top-50 DEG flip rate `>= 15%` above the neutral-ID control `BRD-K0000000`. | `Swapped-Name` flips `< 5%` of top-50 DEGs (proving stochastic metadata dropout `p=0.5` prevented lexical shortcuts; pivot Stage-3 `J-MRS` strictly to cancer-cycle & assay nuisance). | `OPEN` (Stage 0) |
| **`H_CW3`** | Single-pass two-branch sign-conditioned readout (`L41` or `Forced-J++` global layers) achieves `Recall@50 >= 0.45` or `Spearman >= 0.50` against Stage-1 autoregressive DEGs, and beats bare unconditioned `Target:` readout. | Falls below `0.45` recall and `0.50` Spearman against Stage-1 AR DEGs. | `OPEN` (Stage 0) |
| **`H_CW4`** | `CovariancePooledJDecode` matches or exceeds official Stage 1+2 CellGemma on held-out Pearson Delta at `>= 100x` lower latency and outperforms both `MeanPooledJDecode` (no-`Sigma` ablation) and the 2,619-param rank MLP on cross-assay transfer. | Pearson Delta trails Stage 1+2 by `> 0.03` or fails to beat `MeanPooledJDecode` cross-assay. | `OPEN` (Stage 2) |
| **`H_CW5`** | LoRA `J-MRS` + Layer-17/23 `anti_product_code_cov_loss` + `rbf_hsic_loss` improves held-out Unseen Mechanism / Cross-Study Pearson Delta over unshaped CellGemma and `LEACE`/scalar Reliance Shaping while keeping L1–L4 and L4-PLE nuisance AUROC near chance (without degrading CDK/proliferation-targeted drug accuracy). | OOD Pearson Delta drops below unshaped CellGemma, proliferation-drug accuracy collapses, or L3/L4-PLE probes still exceed `0.70` AUROC. | `OPEN` (Stage 3) |
| **`H_CW6`** | Counterfactual cross-gated + gate-threshold epistasis hubs (`E_cross + E_gate`) at `L17/L23` predict non-additive synergy in `Dong` cytokine pairs (`IFNB1 + IFNG`, `IFNB1 + TNF`, `IFNB1 + IL6`) and `Norman` pairs; norm-preserving oblique clamping reduces synergy by `>= 40%` while preserving `>= 80%` of single-perturbation response (beating random-direction norm-matched clamps). | Clamping degrades single-perturbation responses equally to synergy (`< 15%` selective separation) or fails to beat random-direction clamp. | `OPEN` (Stage 2) |
