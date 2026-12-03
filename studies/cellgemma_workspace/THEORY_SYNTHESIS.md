# Theory Synthesis: Forced-System Jacobian Lenses and Reliance Shaping for CellGemma (`CW1`, `v2.0`)

This document defines the mathematical framework, graded hypothesis registry, and empirical theory revisions for `studies/cellgemma_workspace/`. Every equation maps directly to `fp32`/`fp64` code in [`ple_relp.py`](ple_relp.py) and [`forced_jlens.py`](forced_jlens.py). Updated from `v1.1` to `v2.0` (`2026-12-03`) after completing Stages 0 to 3 on live `google/cellgemma-e4b` GPU runs (`results/cellgemma_workspace/`, audited in [`RESULTS.md`](RESULTS.md)).

---

## 1. Gemma 4 E4B as a Forced Hybrid-Attention Dynamical System

In `google/cellgemma-e4b` (`Gemma4ForCausalLM`, $L = 42$, $d = 2560$, $d_{\text{ple}} = 256$, $V = 282{,}240$ containing $|\mathcal{G}| = 19{,}881$ single-token HGNC protein-coding genes: `19,721` added at `tid >= 262144` plus `160` base-vocab tokens including `TNF`, `SRC`, `MET`, `ATM`, `CRP`), layer $\ell \in \{0,\dots,L-1\}$ evolves $h^{(\ell)} \in \mathbb{R}^{T \times d}$ from $(h^{(0)}, p_{\text{tok}})$ as:
$$p_{\text{ctx}}^{(\ell)} = \operatorname{RMSNorm}\!\left(\frac{1}{\sqrt{d}}(W_{\text{model\_proj}} h^{(0)})_\ell\right), \qquad p^{(\ell)} = \frac{1}{\sqrt{2}}\left(p_{\text{ctx}}^{(\ell)} + p_{\text{tok}}^{(\ell)}\right),$$
$$h_{\text{mid}}^{(\ell)} = h^{(\ell)} + \operatorname{RMSNorm}\!\left(\operatorname{Attn}^{(\ell)}(\operatorname{RMSNorm}(h^{(\ell)}))\right),$$
$$h'^{(\ell)} = h_{\text{mid}}^{(\ell)} + \operatorname{RMSNorm}\!\left(\operatorname{MLP}^{(\ell)}(\operatorname{RMSNorm}(h_{\text{mid}}^{(\ell)}))\right),$$
$$h^{(\ell+1)} = \gamma_\ell \left[h'^{(\ell)} + \operatorname{RMSNorm}\!\Big(W_{\text{out}}^{(\ell)}\big(\phi(W_{\text{gate}}^{(\ell)} h'^{(\ell)}) \odot p^{(\ell)}\big)\Big)\right],$$
where $\phi$ is `gelu_pytorch_tanh`, $\gamma_\ell$ is `layer_scalar`, and $p_{\text{tok}}^{(\ell)} = \sqrt{d_{\text{ple}}}\, E_{\text{PLE}}[x, \ell]$ is looked up from the $3.035\text{B}$-parameter `embed_tokens_per_layer` table.

### Structural Constraints Verified on Live `google/cellgemma-e4b`
1. **Non-Markovian Exogenous Forcing:** Because $p^{(\ell)}$ enters every layer $\ell$, $\frac{dh^{(L)}}{dh^{(0)}} \neq \prod_{\ell=0}^{L-1}\frac{\partial h^{(\ell+1)}}{\partial h^{(\ell)}}$, and $\frac{\partial}{\partial h^{(0)}}$ omits the $p_{\text{tok}}$ pathway. Total token influence decomposes into residual transport plus downstream PLE re-injection:
   $$\frac{d h_{t'}^{(L)}}{d x_s} = \frac{\partial h_{t'}^{(L)}}{\partial h_s^{(\ell)}} \frac{\partial h_s^{(\ell)}}{\partial x_s} + \sum_{k=\ell+1}^{L-1} \frac{\partial h_{t'}^{(L)}}{\partial h_s^{(k+1)}} \frac{\partial h_s^{(k+1)}}{\partial p_s^{(k)}} \frac{\partial p_s^{(k)}}{\partial x_s}.$$
   Live Stage-0/Stage-1 attribution proved that $p_{\text{tok}}$ carries `70.0%` to `72.5%` of total L1 attribution (`69.2%` pre-KV, `2.5%` post-KV), while Stage 3 proved that frozen downstream PLE terms (`L24..L41`) create a 4th post-erasure bypass channel (`L4-PLE = 0.964` to `1.000`).
2. **Exact KV-Sharing Causal Wall (`L_share = 24`):** Layers $\ell \in \{24,\dots,41\}$ hold zero `k_proj`/`v_proj` weights and read frozen $(K, V)$ stored at Layer `22` (sliding) and Layer `23` (global). For all $s < t$ and $m \ge 24$:
   $$\frac{\partial h_{\text{final}, t}}{\partial h_{\text{in}, s}^{(m)}} \equiv 0.$$
   Verified on live `google/cellgemma-e4b` at exact `0.000e+00` across `L24..L41` (peak `4.802` at `L23`).
3. **Sliding-Window Routing Bottleneck (`W = 512`, Real Prompt Length `4,246` to `5,076` Tokens):** Official wrapped Rapamycin prompts span `4,246` tokens (`Drug SMILES:` to generation lag = `4,177` tokens, `8.2x` the `512`-token sliding window; `IFNG` cytokine KG prompts span `5,072` to `5,076` tokens). Direct cross-section attention routes strictly through $\mathcal{L}_{\text{glob}} = \{5, 11, 17, 23, 29, 35, 41\}$, with all K,V writes ending at $\mathcal{L}_{\text{write}} = \{5, 11, 17, 23\}$. Live `audit_global_funnel_share` measured `global_funnel_energy_share = 1.0000` (`sliding_only_frob = 3.893e-08`), confirming zero effective multi-hop sliding transport across the `4,177`-token gap.

---

## 2. Proposition 1: Exact Joint Euler Degree-1 Conservation for PLE-RelP

Standard `RelP` (`studies/attribution_leakage/relp_autograd.py`) installs `LN-rule` on RMSNorms (including Gemma 4's `v_norm` and `per_layer_projection_norm`), `Identity-rule` + `Half-rule` on `mlp.act_fn` and `mlp.up_proj`, `AH-rule` (`freeze_qk`) on `q_proj`/`k_proj`, and `Identity-rule` on `final_logit_softcapping`. Leaving Gemma 4's PLE Hadamard product $\phi(W_{\text{gate}}^{(\ell)} h'^{(\ell)}) \odot p^{(\ell)}$ unpatched breaks Euler conservation (`rel_err = 1.785` on live `google/cellgemma-e4b` in `fp32`).

**PLE-RelP Rule (`ple_mode="half_rule"`, `ple_relp.py`):**
Apply `Identity-rule` + `0.5 Half-rule` on `layer.act_fn` and `0.5 Half-rule` on `per_layer_input` entering each `Gemma4TextDecoderLayer`. Forward logits match bit-for-bit (`fwd_max_diff = 0.000e+00`) and any output logit $y = z_{t', g}$ obeys joint Euler degree-1 conservation (`rel_err = 1.120e-07` on live `google/cellgemma-e4b` in `fp32`):
$$\underbrace{\left\langle h^{(0)},\, \nabla^{\text{PLE-RelP}}_{h^{(0)}} y \right\rangle}_{R_{\text{res}}(y)} + \underbrace{\sum_{\ell=0}^{L-1} \left\langle p_{\text{tok}}^{(\ell)},\, \nabla^{\text{PLE-RelP}}_{p_{\text{tok}}^{(\ell)}} y \right\rangle}_{R_{\text{ple}}(y)} = y.$$
To prevent sign cancellation across tokens and layers when reporting PLE attribution share, we report signed Euler error $|R_{\text{res}} + R_{\text{ple}} - y| / |y|$ for conservation and uncancelled token-layer L1 share for attribution:
$$\text{PLE-Share}_{L_1}(y) = \frac{\sum_{t,\ell} |\langle p_{\text{tok}, t, \ell},\, g_{p_{\text{tok}}, t, \ell} \rangle|}{\sum_t |\langle h_{0,t},\, g_{h_0, t} \rangle| + \sum_{t,\ell} |\langle p_{\text{tok}, t, \ell},\, g_{p_{\text{tok}}, t, \ell} \rangle|}.$$

---

## 3. Two-Branch Sign-Conditioned Gene Jacobian Lens (`Forced-J++`)

At the end of `<bos><|turn>user\n...Target: <turn|>\n<|turn>model\n`, CellGemma emits a sign token (`+` id `236862` at `prob = 1.0`, `-` id `236772` at `prob = 3.27e-13`) at slot 0 before emitting any gene symbol. Reading bare `Target:` hidden states fails (`R@50 = 0.010`).

**Exact Two-Branch Conditioning and Removal of the `+28.75 nat` Slot-0 Offset (`v2.0` Revision):**
Appending `[plus_id]` and `[minus_id]` in parallel yields sign-conditioned hidden states $(h_{t',+}^{(\ell)}, h_{\text{final},+})$ and $(h_{t',-}^{(\ell)}, h_{\text{final},-})$. Including the slot-0 log-prior ratio $\log P(+ \mid \text{ctx}) - \log P(- \mid \text{ctx}) = +28.75\text{ nats}$ in $s_g^{\text{exact}}$ shifts every gene positive and depresses Stage-0 `R@50` (`0.075` L41, `0.185` multi-layer despite `Spearman = 0.780` to `0.802`). Ranking the `+` and `-` branches disjointly without the `+28.75 nat` offset (mirroring `engine.py` non-duplicate `seen` grammar) and passing top-100 up/down ranks through the official Stage-2 `ExpressionDecoder` (`l41_two_branch_official_decoder`) raises held-out Stage-1+2 AR fidelity to `Pearson Delta = 0.601`, `R@50 = 0.573` (`MSE = 0.000207`).

**Separate Post-RMSNorm Branch Lenses:**
Differentiating the post-`self.norm` hidden state $h_{\text{final}, \pm}$ gives:
$$J_\ell^{+, B} = \sum_{i=1}^E w_{i,\ell}^+ \, \mathbb{E}_c\!\left[\frac{\partial_{\text{PLE-RelP}} h_{\text{final}, +}}{\partial h_s^{(\ell)}} \;\middle|\; s \in B,\, h_s^{(\ell)} \in C_{i,\ell}\right], \qquad J_\ell^{-, B} = \sum_{i=1}^E w_{i,\ell}^- \, \mathbb{E}_c\!\left[\frac{\partial_{\text{PLE-RelP}} h_{\text{final}, -}}{\partial h_s^{(\ell)}} \;\middle|\; s \in B,\, h_s^{(\ell)} \in C_{i,\ell}\right].$$
On live Stage-1 4-fold OOF evaluation (`n = 73`), linear `E = 8` condensation (`Forced-J++`) matched uniform J-lens (`L41` `jpp_up_recall = 0.187` vs `unif_up_recall = 0.187`), while direct post-norm `L41` two-branch readout dominated linear intermediate lenses (`logit_signed_spearman = 0.942`).

---

## 4. Scale-Normalized `CovariancePooledJDecode` and Oblique Patching

`CovariancePooledJDecode` extracts `Source:` hidden states at Layer 23, projects via frozen top-$r$ PCA `cov_proj` ($r = 16$), computes correlation-normalized second moments $R = D^{-1/2}\Sigma D^{-1/2}$ plus $[\log\|\mu\|_2, \log\operatorname{tr}(\Sigma)]$, and feeds `[Lambda_raw, zscore_across_G(Lambda), log1p(x_base)]` through a FiLM-modulated head into `cellgemma_positivity_bound`. Live Stage-2 results refuted `H_CW4`: `CovariancePooledJDecode` (`65,345` params) trailed matched-parameter `MeanPooledJDecode` on both AR ground truth (`0.090` vs `0.116` Pearson) and combined cross-assay transfer (`0.048` vs `0.051`), and trailed `l41_two_branch_official_decoder` (`0.601`).

**Manifold-Constrained Oblique J-Space Patching (`oblique_jspace_patch`):**
Given unit-normalized pathway/cytokine atoms $\hat{V} \in \mathbb{R}^{d \times K}$, solve $h_{\text{patched}} = h + \alpha \hat{V}(\hat{V}^\top\hat{V} + \lambda I_K)^{-1}\hat{V}^\top(c^* - \hat{V}^\dagger h)$ subject to $\|\Delta h\|_2 \le \tau_{\max}\|h\|_2$ and spherical norm preservation $\|h_{\text{patched}}\|_2 = \|h\|_2$. On Mode A stress reversal, this beat random nulls on post-half-marathon PBMC stress (`+0.118`) and SenMayo aging (`+0.026`), and trailed null on 24h sleep loss (`-0.025`).

---

## 5. Multi-Output `J-MRS`, Anti-Product-Code, and the 4th PLE Bypass Channel

1. **Multi-Output Gene-Jacobian Reliance Shaping (`J-MRS`):** Slice $h^{(\ell)}$ at `[target_pos]` and nuisance tokens across $\ell \in \{17, 23\}$ inside `sdpa_math_context()`, applying Hutchinson trace estimation to pre-softcap two-branch gene logits (`jmrs_jacobian_reliance_loss`).
2. **Product-Code Penalties and Scale Bug Found in Stage 3:** Pairing `anti_product_code_cov_loss` with `rbf_hsic_loss` closes pure-odd and skew-symmetric rotation product codes in theory, yet `anti_product_code_cov_loss` (`forced_jlens.py:425`) summed unnormalized squared covariances (`cov_vec.pow(2).sum()`). On live Layer-23 activations (raw nuisance norm `51.23`), that unnormalized term spiked to `216,229` (`grad_norm = 117,771`), destabilizing `jmrs_full_anti_prod`. Conversely, `scalar_reliance_only` (without unscaled `anti_prod`) lowered L23 Jacobian reliance `3x` (`21.95 -> 7.49`) and mean swap flip (`13.5% -> 9.7%`) while holding `97.3%` proliferation R@50.
3. **4th Post-Erasure Bypass Channel (`L4-PLE`):** Even when `LEACE` erased Layer-23 linear covariance to `1.46e-14`, `L4-PLE` remained `0.964` (`1.000` across the other three arms). Freezing `embed_tokens_per_layer` (`3.035B` params) leaves an exogenous pathway that re-injects erased assay/cell-cycle information across layers `24..41`.

---

## 6. Exact 4-Prompt Counterfactual Bilinear + Gate-Threshold Epistasis

Evaluating four prompts sharing identical `Source:` ($P_0$: `PBS`, $P_A$: $A$, $P_B$: $B$, $P_{AB}$: $A+B$) decomposes the non-additive hidden interaction $\Delta_{\text{int}} m_n = m_n(P_{AB}) - m_n(P_A) - m_n(P_B) + m_n(P_0)$ into:
$$\mathcal{E}_n^{\text{cross}}(A, B) = \Delta_A \phi(g_n)\,\Delta_B u_n + \Delta_B \phi(g_n)\,\Delta_A u_n,$$
$$\mathcal{E}_n^{\text{gate}}(A, B) = \big[\phi(g_0 + \Delta_A g_n + \Delta_B g_n) - \phi(g_A) - \phi(g_B) + \phi(g_0)\big]\, u_n(P_{AB}).$$
On live Mode A PBMC pairs (`n = 40` evals), `E_cross` and `E_gate` contributed nearly equally (mean `e_cross_share = 0.458`: `0.513` at `L17`, `0.403` at `L23`), and clamping top `E_cross + E_gate` hubs reduced synergy `15.9x` more than random clamps (`22.6%` vs `1.4%`). Because those same neurons also carried main-effect amplitude (`77.0%` single preservation), mean selective separation was `-0.4 pp`, refuting `H_CW6`.

---

## 7. Graded Hypothesis Registry and Disk Provenance (`v2.0`)

| ID | Pre-Registered Hypothesis & Falsifier | Live Disk Measurement & Provenance | Grade |
| :--- | :--- | :--- | :---: |
| **`H_CW1`** | `SMILES -> Target` routes through pre-shared global layers (`energy_share >= 0.80`) with exact `0` cross-pos Jacobian at `l >= 24`. | `L24..L41` cross-pos = `0.000e+00` (`L23` peak `4.802`), `global_funnel_energy_share = 1.0000`, `sliding_only = 3.893e-08` (`stage0_v1/stage0_summary.json`). | **CONFIRMED** |
| **`H_CW2`** | `Drug name:` + PLE cause `>= 15%` swapped-name flip or `>= 25%` value-only `Name/SMILES` RelP ratio (`n = 16`). | Mean flip `11.8%`, value-only ratio `4.8%` (`Dexamethasone` `43.8%`, `Dasatinib` `36.1%`); `G3.3 = VOID` pivoted Stage 3 to `cancer_cycle_assay` (`stage0_v1/stage0_summary.json`, `stage0_shortcut_rows.jsonl`). | **VOID / REFINED** |
| **`H_CW3`** | Single-pass two-branch readout hits `R@50 >= 0.45` or `Spearman >= 0.50` vs Stage-1 AR and beats bare `Target:`. | `prob('+') = 1.0`; Stage-0 two-branch `rho = 0.780` / `0.802` vs bare `R@50 = 0.010`; Stage-2 offset-corrected `l41_two_branch_official_decoder` hit `Pearson = 0.601`, `R@50 = 0.573` at `16,787x` decoder speedup (`stage0_v1/stage0_summary.json`, `stage12_v1/stage2/stage2_summary.json`). | **CONFIRMED & REFINED** |
| **`H_CW4`** | `CovariancePooledJDecode` matches Stage 1+2 (`within 0.03` Pearson) at `>= 100x` speedup and beats `MeanPooledJDecode` cross-assay. | Trailed `MeanPooledJDecode` on AR GT (`0.090` vs `0.116`) and cross-assay (`0.048` vs `0.051`), and trailed `l41_two_branch_official_decoder` (`0.601`) (`stage12_v1/stage2/stage2_summary.json`). | **REFUTED** |
| **`H_CW5`** | LoRA `J-MRS` + `anti_prod` + `rbf_hsic` beats base/`LEACE`/scalar while keeping `L1..L4-PLE` AUROC `<= 0.70` and retaining proliferation drugs. | `G_S3_H_CW5 = FAIL`: `L4-PLE = 0.964` to `1.000` across all 4 arms; unscaled `anti_prod` spiked to `216,229`; `scalar_reliance_only` cut L23 reliance `3x` (`21.95 -> 7.49`) at `97.3%` proliferation R@50 (`stage3_v1/stage3_summary.json`). | **REFUTED** |
| **`H_CW6`** | Oblique clamping of `E_cross + E_gate` hubs cuts synergy `>= 40%`, preserves single response `>= 80%` (`>= 15%` selective separation). | Synergy reduced `22.6%` (`15.9x` random `1.4%`), single preservation `77.0%`, mean selective separation `-0.4 pp` (`n = 40`, `stage12_v1/stage2/stage2_mode_a_pbmc.json`). | **REFUTED** |

---

## 8. Theoretical Revisions Required by Live GPU Evidence (`v2.0`)

1. **Disjoint Two-Branch Readout Replaces Signed Prior Subtraction:** Because slot-0 probability concentrates on `+` (`+28.75 nat` offset), single-pass signed gene decoding must rank `+` and `-` conditional distributions separately before resolving overlap.
2. **Post-L23 PLE Bypass Requires Downstream Gate Intervention:** On Gemma 4 architectures with frozen PLE tables, mid-network erasure (`LEACE` or Layer-23 penalties) cannot prevent downstream recovery (`L4-PLE >= 0.964`). Any future concept-erasure objective must regularize or attenuate `per_layer_input_gate` / `per_layer_projection` across layers `24..41` directly.
3. **Scale-Normalized Product-Code Regularization:** `anti_product_code_cov_loss` must normalize $z$ to unit variance per projection dimension and average (`.mean()`) over upper-triangular entries so its magnitude stays $O(1)$ relative to `task_loss` and `jmrs_loss`.
4. **Functional Output Ratios Complement Conformal OOD Under Metadata Dropout:** When stochastic metadata dropout (`p = 0.5`) places missing-SMILES prompts inside the training distribution, passive activation-norm OOD scores miss out-of-domain peptides (`0/8` abstentions). Explicit input-schema checks combined with `conserved_to_cancer_cycle_ratio` (`AUROC = 0.950`) separate valid small molecules from OOD peptides.
5. **Measure Gated Contextual PLE Deltas Separately From Raw `p_tok`:** Sequence-mean raw `p_tok` lookup vectors are order-blind across token-multiset permutations (`"0.5 uM"` vs `"5.0 uM"` give `p_hi == p_mid` and exact `0.0 deg` / `0.0` TwoNN dim). Future Gemma 4 PLE geometry audits must contrast raw `p_tok` against the contextual gated residual update $\operatorname{RMSNorm}(W_{\text{out}}^{(\ell)}(\phi(W_{\text{gate}}^{(\ell)} h'^{(\ell)}) \odot p^{(\ell)}))$ at the readout slot.
