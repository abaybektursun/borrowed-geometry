# Theoretical Synthesis — Cross-Family Capability Transfer (`studies/xtransfer/`)

**Status:** Complete post-experiment synthesis grounded in `Probes 1–10B` (`16` canonical suites, `88,426` evaluated sample records, `376/376` passing tests). Every theoretical identity below matches the exact `fp64` / `fp32` code paths in [`lib_xtransfer.py`](lib_xtransfer.py), [`probe7_unembed_bridge_7b8b.py`](probe7_unembed_bridge_7b8b.py), [`probe8_hybrid_unembed_bridge.py`](probe8_hybrid_unembed_bridge.py), [`probe9a_referee_shootout.py`](probe9a_referee_shootout.py), [`probe9b_failure_predictor_10pairs.py`](probe9b_failure_predictor_10pairs.py), [`probe10a_spectral_law.py`](probe10a_spectral_law.py), and [`probe10b_basefree_subtraction_matrix.py`](probe10b_basefree_subtraction_matrix.py).

---

## 1. Theorem 1 — The Two-Wall Obstruction (Mid-Layer Non-Identifiability vs. Terminal Subword Gauge Invariance)

Consider an untouched target model $B$ (hidden size $d_B$, vocabulary $V_B$, unembedding $U_B \in \mathbb{R}^{V_B \times d_B}$) and a donor family $(A_{\text{spec}}, A_{\text{base}})$ (hidden size $d_A$, vocabulary $V_A$, unembeddings $U_{\text{spec}}, U_{\text{base}} \in \mathbb{R}^{V_A \times d_A}$).

### 1.1 Why Mid-Layer Cross-Family Transfer Hits a Hard Wall (`Probes 1–5`)
Let $R_l \in \mathbb{R}^{d_A \times d_B}$ (or $O(d)$ orthogonal Procrustes map) align hidden states at matched layer pair $(l_A, l_B)$ calibrated on an unlabeled `60/20/20` corpus. Any linear or rank-$r$ weight/twin/activation edit injects a mid-layer perturbation $\Delta h_B^{(l)} = \alpha\, R_l^\top (h_{A,\text{spec}}^{(l_A)} - h_{A,\text{base}}^{(l_A)}) + \varepsilon_l$ into residual dynamics across layers $l \to L_B$:
1. **Cross-Architecture Alignment Ceiling:** Across distant families/depths (`Probe 5`: `Qwen2.5-7B → Llama-3.1-8B`; `Probe 3_think`: `Gemma-3/Llama-3.1 → Qwen3.5-0.8B`), held-out Procrustes validation cosine fails the `>= 0.60` operational floor (`0.4356` math / `0.4631` instruct across `20/20` layers in `Probe 5`; `0.367–0.480` Gemma-3 and `0.441–0.567` L0–22 Llama-3 in `Probe 3_think`).
2. **CMRR Cancellation Does Not Equal Multi-Step Control:** Even when symmetric differential pairs $(+h_{A,\text{spec}}, -h_{A,\text{base}})$ cancel baseline Jacobian amplification $J_{L:l}\varepsilon_l$ on general prose — reducing `kl_vs_base` by **`9.0×–46.5×`** on `Qwen3 → Gemma-3-PT` and **`525.9×–1,079.4×`** on `Gemma-3 → Qwen3-Base` (`Probe 2`), and down to **`0.0`** prose KL under max-margin activation gating (`Probe 2_supp`) — residual perturbations inside nonlinear attention/SwiGLU/GeGLU (`(1+w)` RMSNorm) feedback loops drift off-manifold across autoregressive decoding steps (`0.0%–2.5%` GSM8K on CMRR/gated twins; `0.0%–7.5%` on 2-bridge cortex).
3. **Attractor Basins Cannot Be Broken by 64-Column Surgery:** On `Qwen3.5-0.8B` `<think>` rollouts (`98.33%` [`59/60`] stuck in thinking loops at `1,024` tokens), even within-model `self_wsp_ceiling` (`sub_vec`, `dampen`, `rank1_wdown`) fails (`0.0%–1.67%` GSM8K, `96.7%–100%` stuck), proving autoregressive reasoning attractors are distributed multi-layer fixed points rather than localized 64-column MLP defects.

### 1.2 Why Terminal Unembedding Bridges Break Wall 1 (`Probes 6–9A`)
At the final pre-logit state $\tilde{h}$ (post-final-RMSNorm), models with disjoint internal dimensions and tokenizers share an **exact gauge-free lexical coordinate set**: all normalized surface-identical subwords $\mathcal{S} = \{(i_k, j_k)\}_{k=1}^K \subset V_A \times V_B$ plus mapped turn-stop tokens $(e_A, e_B)$ (`K = 95,771` `Qwen3↔Gemma-3`; `108,580` `Qwen3↔Llama-3.1`; `86,239` `Gemma-3↔Llama-3.1`).  
On every token $j_k \in \mathcal{S}$, the exact post-training logit shift evaluated on the common decoded text history $y_{<t}$ is directly observable **without hidden-state alignment**:
$$\Delta z^{\text{exact}}_{S}(t)_{j_k} = \bigl(U_{\text{spec}} \tilde{h}_{\text{spec}}(t) - U_{\text{base}} \tilde{h}_{\text{base}}(t)\bigr)_{i_k} - c_S(t), \qquad c_S(t) = \frac{1}{K}\sum_{m=1}^K \bigl(U_{\text{spec}} \tilde{h}_{\text{spec}}(t) - U_{\text{base}} \tilde{h}_{\text{base}}(t)\bigr)_{i_m}.$$
Because softmax probabilities are invariant to adding a position-constant shift across $V_B$, subtracting $c_S(t)$ canonically sets the shared-token gauge mean to zero and aligns the stop-token offset via $\Delta z^{\text{eos}}(t) = (U_{\text{spec}}\tilde{h}_{\text{spec}} - U_{\text{base}}\tilde{h}_{\text{base}})_{e_A} - c_S(t)$.

---

## 2. Centered-Target Dual-Ridge Drift Cancellation Identity (`Probe 10A` / `Probe 10B`)

For unshared tokens $V_B \setminus \mathcal{S}$, `HYBRID UNEMBED-BRIDGE` constructs zero-data linear maps $T_{\text{spec}}, T_{\text{base}} \in \mathbb{R}^{d_B \times d_A}$ in `fp64` using only the static unembedding matrices $U_A, U_B$ and 10% held-out shared tokens for ridge hyperparameter selection ($\lambda_{\text{rel}} \in [10^{-6}, 1.0]$, with `eos_weight = 100.0`).

### 2.1 Why Uncentered Dual-Ridge Exploded (`PPL = 138,125.7`)
Let $\bar{u}_{x,S} = \frac{1}{K}\sum_{k=1}^K U_x[i_k]^\top \in \mathbb{R}^{d_A}$ be the mean shared-token unembedding row of donor $x \in \{\text{spec}, \text{base}\}$. Adding or subtracting $\bar{u}_{x,S}^\top \tilde{h}_x$ uniformly across all rows of $U_x$ shifts **every** donor logit by the exact same scalar $\mu_x(\tilde{h}_x) = \bar{u}_{x,S}^\top \tilde{h}_x$, leaving every donor next-token probability distribution strictly identical:
$$\operatorname{softmax}\bigl((U_x - \mathbf{1}\bar{u}_{x,S}^\top)\tilde{h}_x\bigr) \equiv \operatorname{softmax}(U_x \tilde{h}_x).$$
However, when fitting ridge regression directly to **uncentered** rows $U_B[S] T_x \approx U_x[S]$, any residual constant offset $\mu_{\text{spec}}(\tilde{h}_s) - \mu_{\text{base}}(\tilde{h}_b)$ (measured at **`-8.2` logits on neutral prose** in uncentered Probe 10A run 2) can only be represented along $\operatorname{col}(U_B[S])$, where common/shared tokens have significant norms, and **cannot** be represented on unshared tokens whose target unembedding rows $U_B[u]$ are near zero (e.g., reserved special tokens and no-break space `\xa0`). Re-centering the predicted logit shift over $\mathcal{S}$ (`low = dual - mean(dual[S])`) then adds $+\,|\mu_{\text{spec}} - \mu_{\text{base}}| \approx +8.2\text{ to }+10$ logits selectively onto those near-zero-norm unshared tokens, causing prose perplexity to explode to **`138,125.7`** (`kl_vs_base = 8.088`).

### 2.2 Centered-Target Dual-Ridge Cancellation
Define the `fp64` shared-mean-centered donor matrices:
$$C_x = U_x - \mathbf{1}_K^{\text{full}} \bar{u}_{x,S}^\top, \qquad T_x = \arg\min_{T \in \mathbb{R}^{d_B \times d_A}} \bigl\|W^{1/2}\bigl(U_B[\mathcal{S}\cup e_B]\,T - C_x[\mathcal{S}\cup e_A]\bigr)\bigr\|_F^2 + \lambda \|T\|_F^2,$$
with $W = \operatorname{diag}(1,\dots,1, w_{\text{eos}})$. The Centered-Target Dual-Ridge shift and Hybrid shift are:
$$\Delta z_{\text{dual}} = U_B \bigl(T_{\text{spec}}\tilde{h}_{\text{spec}} - T_{\text{base}}\tilde{h}_{\text{base}}\bigr), \qquad \Delta z_{\text{low}} = \bigl(\Delta z_{\text{dual}} - \overline{\Delta z_{\text{dual}}}_{,S}\bigr) \odot \mathbf{1}_{\neg\text{stop}}, \qquad \Delta z_{\text{high},S} = \Delta z^{\text{exact}}_S - \Delta z_{\text{low},S},$$
$$\Delta z_{\text{hybrid}} = \Delta z_{\text{low}} + \Delta z_{\text{high}} + \Delta z^{\text{eos}} \implies \Delta z_{\text{hybrid}}\big|_{\mathcal{S}} = \Delta z^{\text{exact}}_S,\quad \Delta z_{\text{hybrid}}\big|_{V_B\setminus(\mathcal{S}\cup\{e_B\})} = \Delta z_{\text{low}}.$$

Notice the exact algebraic relation separating **Dual-Ridge** from **Single-Ridge** ($\Delta z_{\text{single}} = U_B T_{\text{spec}}(\tilde{h}_s - \tilde{h}_b)$):
$$\Delta z_{\text{dual}} - \Delta z_{\text{single}} = U_B (T_{\text{spec}} - T_{\text{base}})\,\tilde{h}_{\text{base}}.$$
Fitting dual maps to centered $C_x$ accounts for post-training rotation/drift between $U_{\text{spec}}$ and $U_{\text{base}}$ (`donor_unembed_rel_diff = 0.214` on Qwen3) while strictly annihilating the token-invariant drift mode:
- **Empirical Verification (`Probe 10A Pair A_cross prose_gate`):** Centering lowers prose `kl_vs_base` **`4.33×`** (`1.1598 → 0.2677`; `PPL 47.10 → 24.43`), cuts relative squared error vs. $\Delta z^{\text{exact}}_S$ by **`9.38×`** (`3.9077 → 0.4167`), raises shared-token Pearson correlation **`0.1203 → 0.7642`**, holds `dual_mean_shared` at `+0.00074`, and bounds even the `256` smallest-norm unshared tokens (`mean +1.284, max 2.726` vs. `+8.2..+10` uncentered).

---

## 3. Ordered Capability Threshold Hierarchy ($\alpha_c$) & Trajectory-Riding Mechanics (`Probe 9A`)

Under greedy autoregressive decoding $y_t = \arg\max_{y \in V_B}\bigl[z_B(t) + \alpha\,\Delta z_{\text{hybrid}}(t)\bigr]$, capabilities emerge in a reproducible hierarchical ordering in injection strength $\alpha$ (`Probe 9A Stage 1` validation sweep, `Qwen3-4B-IT → Meta-Llama-3.1-8B`):

$$\alpha_c(\text{Boundary / EOS}) \approx 0.15 \;<\; \alpha_c(\text{Code}) \approx 0.30\text{--}0.70 \;<\; \alpha_c(\text{GSM8K Math}) \approx 0.50\text{--}1.00.$$

- **Low-$\alpha$ Regime ($\alpha \in [0.15, 0.30]$):** Small shared-vocabulary margin shifts suffice to flip sparse structural branch decisions (turn termination `0% → 66.7% → 95.8%`, privacy abstention `16.7% → 95.8% → 100.0%`, constraint formatting `12.5% → 45.8% → 79.2%`, and Python scaffolding `0% → 63.3% → 90.0%`) while keeping fluency drift minimal (`kl_vs_base = 0.014–0.051`).
- **High-$\alpha$ Regime ($\alpha \in [0.50, 1.00]$):** Coding peaks on val at $\alpha=0.70$ (`93.3%`, dipping non-monotonically to `80.0%` at `0.85` / `86.7%` at `1.0` on val; `62.80%` test HumanEval at `α=1.0`), whereas multi-step arithmetic continues climbing to $\alpha = 1.00$ (`65.0%` val `0.50` → `75.0%` val `1.00`; `65.88%` test GSM8K at `kl = 0.435`).
- **Trajectory-Riding Mechanism (`Stage 3a/3b`):** Because target `Meta-Llama-3.1-8B` shares `108,580` tokens (`84.66%` of $V_B$, covering nearly all code/math/prose tokens), at $\alpha = 1.0$ the hybrid shift overrides base priors (`on_traj_kl_vs_llama_base = 1.141` GSM8K) and converges onto Donor A's policy (`on_traj_kl_vs_qwen_mapped = 0.157`, **`93.17%`** greedy argmax match on GSM8K and **`98.83%`** on HumanEval). Consequently, `hybrid_proxy_a1.0` recovers `86.51%` (`295/341`) of `Q2_qwen_only` GSM8K items and `91.84%` (`45/49`) of `Q2` HumanEval items, while losing most `Q1_llama_only` items (`27.68%` [`31/112`] vs. `54.46%` native Instruct).
- **Why Distilling the Proxy Underperforms Text SFT (`XT-4`):** Projecting multi-step proxy log-ratios onto a rank-32 base-anchored LoRA (`kl_prose_weight`, `kl = 0.031` on prose) sacrifices trajectory precision on long reasoning chains (`54.81%` vs. `59.06%` `text_sft_1000`, `p = 0.001622`; `19.51%` vs. `62.80%` HumanEval).

---

## 4. EOS-Sensitivity & Unshared Probability Mass Law (`Probe 9B`)

Why does $\alpha=1.0$ hybrid transfer achieve `62.0%` GSM8K on `Llama-3.1-8B` yet crash coding to `0.0%` (`100%` premature `<eos>`) on `Gemma-3-4B-PT` and `Mistral-7B`?

Decomposing the failure across all `10` pairs (`6` families) in `Probe 9B` separates **two causal channels**:
1. **Unshared Probability Mass Triggers Tokenizer-Boundary Premature Stop:** When target base model $B$ puts high probability mass $p_{\text{unshared}}^{\text{code}} = \sum_{u \notin \mathcal{S}} p_B(u \mid x)$ on tokenizer-specific whitespace/indentation/multi-char code tokens absent from donor vocabulary $V_A$, the hybrid shift sets $\Delta z_{\text{high},u} = 0$ on $u \notin \mathcal{S}$ while placing full ridge + exact `<eos>` pressure $\Delta z_{\text{eos}}$ on $e_B$. Over `10` pairs (`hybrid_exact_a1.0`), `unshared_prob_mass_code` strongly predicts `premature_stop_rate_coding` (exploratory Spearman **`ρ = +0.8636, p = 0.00128`**) and coding degradation (`ρ = -0.7191, p = 0.0191`), whereas naive step-1 delta `eos_step1_prob_delta` fails (`ρ = +0.1234, p = 0.734`).
2. **Normalized EOS Drift Drives Fluency Loss:** `eos_delta_zscore` correlates with prose `ppl_ratio` across pairs at Spearman **`ρ = +0.8788, p = 0.000814`** (`r = +0.8905`; `r = +0.9089` at `a0.5`).
3. **Channel-Decoupled Causal Cure:** Splitting $\Delta z = \alpha_{\text{content}}(\Delta z_{\text{low}} + \Delta z_{\text{high}}) + \alpha_{\text{eos}} \Delta z_{\text{eos}}$ and stepping $\alpha_{\text{eos}}: 1.0 \to 0.5 \to 0.2 \to 0.0$ at fixed $\alpha_{\text{content}} = 0.5$ on `Qwen3 → Gemma-3-PT` monotonically eliminates premature stop (`100% → 100% → 83.3% → 0.0%`) and unlocks **`80.0%` coding (`+10 pp` over base)** and **`48.0%` GSM8K (`24/50` from `0%`)**. Calibrating $\alpha_{\text{eos}}$ reduces `ppl_ratio` on `10/10` pairs and improves `4-suite mean` on `9/10` pairs.

---

## 5. Same-Family vs. Cross-Family Spectral Geometry (`Probe 10A`)

Let $U_B = \Phi \operatorname{diag}(\sigma)\Psi^\top$ (`fp64` Gram eigendecomposition of $U_B^\top U_B$, checked to `<1e-4` reconstruction/Gram error and `<2.5e-9` `fp64` orthogonality across $\Pi_U = \Phi_k \Phi_k^\top$ and $\Pi_\perp = I - \Pi_U$). Decomposing $\Delta z_{\text{proj\_in}} = \Delta z_{\text{top-}k} + \Delta z_{\text{tail-}k}$ reveals an architectural dichotomy:

1. **Cross-Family Dissociation Between Format and Reasoning (`Pair A_cross`):**
   - Neither the low-rank ridge component $\Delta z_{\text{low}}$ (`pure_mode_only`: `KL 0.279`) nor the high-frequency shared-vocab residual $\Delta z_{\text{high}}$ (`pure_hf_only`: `KL 0.230`) sustains `HumanEval` (`0.0%` each) or full `GSM8K` (`17.0%`, `22.0%`), proving novel cross-family code/math requires **jointly** preserving $\Delta z_{\text{low}} + \Delta z_{\text{high}}$. Yet Boundary (`93.3%`, `96.7%`) and large fractions of IFEval (`61.1%`, `47.2%`) transfer through either component individually.
   - Pure SVD truncation (`svd_top{16..1024}` with `a_eos = 1.0`) suffers immediate step-0 `<eos>` collapse across `A_cross` (`100%` `clean_eos_rate`, `0%` GSM8K/HE/Boundary) because $\Pi_U^{(k)}$ attenuates the content norm (`energy_frac = 0.396..0.607` on `prompt_end`) while keeping `a_eos = 1.0` full-strength.
2. **Within-Family Tail Attenuation (`Pairs B_same_llama, C_same_qwen3`):**
   - Keeping full top-$k$ plus attenuated `0.3 × tail` (`svd_split_top256_tail0.3`) avoids step-0 collapse and yields opposite trade-offs across families:
     - On `Meta-Llama-3.1-8B-IT → Base` (`B_same`), it preserves `83.33%` IFEval, `94.44%` clean EOS, and `73.33%` Boundary at `PPL 16.14` (`KL 0.0652`, `3.5×` below `scalar_a1.0` `0.230`) while dropping GSM8K (`68.5% → 29.0%`, `p = 7.98e-16`).
     - On `Qwen3-1.7B → Qwen3-8B-Base` (`C_same`), down-weighting the 1.7B residual tail **boosts** 8B transfer over `scalar_a1.0` on HumanEval (**`62.20% vs. 50.00%`**, McNemar `p = 0.00289`; `svd_split_top64_tail0.3`: `62.80%`, `p = 0.00309`) and matches/edges `scalar_a0.7` (`61.59%`), while leaving `PPL = 85.70` (`KL = 1.175`) elevated vs. `scalar_a0.7` (`19.64, KL 0.300`).

---

## 6. Base-Free Cross-Family Subtraction & Zero-Base Behavioral Tomography (`Probe 10B`)

### 6.1 Signed Base-Free Subtraction (`z_T + α Δz_D`, `α < 0`, Target Base Never Read)
Applying negative Centered-Target Dual-Ridge (or Hybrid) shifts from a foreign tuned-minus-base pair $D$ directly onto an instruction-tuned target $T$ reverses alignment/formatting behaviors (`IFEval`, `Boundary`) without training or access to $T_{\text{base}}$:
- **Structural Asymmetry Across Families:** Effectiveness depends strongly on $(T, D)$ vocabulary/policy alignment. `gemma3_IT_minus_qwen3_delta dual_ridge_sub_a1.0` gives a clean, non-garbled strip (`0/30` boundary garble, `0/36` IFEval garble, `ppl = 95.96 vs. 92.39`, `-33.3 pp` Boundary, `-13.9 pp` IFEval, `+15.0 pp` GSM8K driven by shortening rollouts from `239.4 → 186.2` tokens so `256`-token truncations fall from `75/100 → 39/100`). Conversely, `qwen3 - gemma3` and `llama3 - gemma3` exhibit larger nominal drops alongside severe repetition/garbling (`12/30`–`24/30` boundary, `15/36`–`32/36` IFEval at `a0.5/a1.0`) and curly-apostrophe / non-keyword refusal misses, while `qwen3 - llama3` barely perturbs `Qwen3-IT`.

### 6.2 Step-0 Directional Log-Likelihood Derivative Theorem (Zero-Base Tomography)
To diagnose whether an unknown checkpoint $M$ contains post-training behavior matching a foreign donor diff $(D_{\text{spec}}, D_{\text{base}})$ **without $M$'s own base checkpoint**, form $l = \log p_M(\cdot \mid x)$ on identical `plain` prompts (`inputs_identical = True`) and $\Delta z_D$ bridged via Centered Dual-Ridge $U_M (M_{\text{spec}}\tilde{h}_s - M_{\text{base}}\tilde{h}_b)$. Differentiating the cross-entropy $H\bigl(p_M, q_\alpha\bigr) = -\sum_y p_M(y)\log \frac{e^{\alpha \Delta z_D(y)}}{\sum_{y'} e^{\alpha \Delta z_D(y')}}$ at $\alpha = 0$ yields the exact identity:
$$\operatorname{dir\_deriv}(p_M, \Delta z_D) := \mathbb{E}_{y \sim p_M}[\Delta z_D(y)] - \mathbb{E}_{y \sim \text{Unif}(V_M)}[\Delta z_D(y)] = -\left.\frac{d}{d\alpha} H\bigl(p_M, \operatorname{softmax}(\alpha \Delta z_D)\bigr)\right|_{\alpha=0},$$
normalized in standard-deviation units by $\sigma_V(\Delta z_D) = \operatorname{std}_{y \in V_M}(\Delta z_D(y))$ and benchmarked against 5 bridge-permutation nulls. *(Note: the derivative around $M$'s own logits $H(p_M, \operatorname{softmax}(z_M + \alpha \Delta z))$ is identically zero for every $\Delta z$ because $\mathbb{E}_{p_M}[\Delta z] - \mathbb{E}_{p_M}[\Delta z] = 0$; projecting against the uniform reference $q_0$ isolates genuine KL reduction toward $D$'s policy direction.)*

- **Validated Detection Scope & Step-0 Opener Boundary Condition:** On `plain` prompts, `qwen_chat` and `gemma_chat` cleanly separate `Llama-3.1-8B-Instruct` (`+2.678 σ`, `+2.176 σ`), `Gemma-3-4B-IT` (`+2.029 σ`), and `DeepSeek-R1-Distill-Llama-8B` (`+1.885 σ`, `+1.743 σ`) from their respective base models (`17×–37×` over shuffled bridges on `Llama-IT`). Crucially, tomography probes **only step-0 probability mass**: `qwen_math` fails to detect `DeepSeek-R1-Distill` (`-0.319 σ`; contrast `+0.145 σ [-0.095, +0.413]`) because DeepSeek opens with CoT/think starters (`"Okay"`/`"First"`/`"ĠLet"`) orthogonal to Qwen2.5-Math's boxed-math step-0 distribution, `qwen_code` carries a positive raw-base offset (`+0.713 σ` Llama-Base, `+1.250 σ` Gemma-PT), and `native` prompt templates introduce severe formatting artifacts (`gemma3_4b_it | qwen_math` flips `+0.848 → -3.041 σ`).
