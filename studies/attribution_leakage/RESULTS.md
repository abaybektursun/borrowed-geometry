# U1 Empirical Results: Attribution–Faithfulness Circularity & the Two-Site Basis Law

Every number in this document is verified directly against raw disk JSONs/JSONLs synced under `results/attribution_leakage/` (gitignored) with **100% Gate-4 parity PASS (`0` errors, `0.0` max mean/SE/identity discrepancy)** across all five production runs. Mathematical proofs appear in [THEORY_SYNTHESIS.md](THEORY_SYNTHESIS.md); strictly calibrated claims and explicit boundaries appear in [CLAIMS.md](CLAIMS.md).

---

## 1. Execution & Gate-4 Parity Audit Summary

| Production Run | Local Synced Directory | Models & Scope | Cells | Per-Item Rows | Exact Identity / Pair Checks | Invariant Checks | Gate-4 Status (`max_diff`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Stage-0** (`0A + 0B`) | `results/attribution_leakage/stage0_v2/` | Llama-3.1-8B L16 (`mlp_out` + `resid_post`), Gemma-2-9B L10 (`131k` SAE, `mlp_out` + `resid_post`), Case-B midpoint `RelP` | `1,806` | `180,600` | `1,083,600` | `12,274` | **PASS (`0` err, `0.0`)** |
| **Stage-1A** (Main) | `results/attribution_leakage/stage1a_v2/` | Llama-3.1-8B L12/L16 (`LXTC-{8x,32x}`), Gemma-2-2B L6/L10 (`TC-16k`, `SAE-16k`, `mlp_out` + `resid_post`) | `3,192` | `319,200` | `1,915,200` | `22,428` | **PASS (`0` err, `0.0`)** |
| **Stage-1A `fp32` Anchor** | `results/attribution_leakage/stage1a_v2/fp32_anchor/` | Llama-3.1-8B L16 `mlp_out` (`sae_8x`, `swiglu_mlp`) in pure `float32` (`n=50`) | `210` | `10,500` | `63,000` | `1,478` | **PASS (`0` err, `0.0`)** |
| **Stage-1B** (Multi-Layer) | `results/attribution_leakage/stage1b_v1/` | 5-layer `SVA` & `MIB IOI` circuits on Llama-3.1-8B (`L10..18`) & Gemma-2-2B (`L4..12`) (`1,152` MIB curves) | `3,456` | `345,600` | `1,382,400` | `17,280` (+`9,216` curve) | **PASS (`0` err, `0.0`)** |
| **Stage-2** (128E Sparse MoE) | `results/attribution_leakage/stage2_moe_v1/` | Qwen3-30B-A3B L30 (`1.05M` `512×` ByteDance-Seed MoE SAE, `98,304` routed Native MoE, `W_down SVD`; `in_dist_cf` & `mib_ioi`) | `1,008` | `100,800` | `604,800` | `6,570` | **PASS (`0` err, `0.0`)** |
| **Total Verified** | — | **4 models, 3 paradigms (Dense SwiGLU, Dense GeGLU, 128E Sparse MoE), SAEs + Transcoders + Native + SVD** | **`9,672`** | **`956,700`** | **`5,049,000`** | **`60,030`** | **5/5 PASS (`0` errors)** |

All `20/20` local CPU unit tests (`studies/attribution_leakage/tests/`) pass in `61.4s`.

---

## 2. Part I — Theorem 1* Quantitative Circularity & Universal Leakage

### 2.1 Zero-Free-Parameter Saturated Bessel-$K_0$ + $\Sigma_W$ Cosine Fits

Across all `324` signed-attribution cells (`AtP`, `RelP no-AH`, `RelP AH`, `IG-10` × `k ∈ {16, 64, 256}` × dictionary widths from `D = 2,048` up to `D = 1,048,576`, `λ_eff ∈ [1.0, 789.6]`):

| Stage | Model(s) & Width Range | $n$ | `Q_{2\Pi}` ($R^2$ / $r$ / MAE) | `pure_noise` ($R^2$ / $r$ / MAE) |
| --- | --- | ---: | :---: | :---: |
| **Stage-0B** (`bf16`) | Llama-3.1-8B L16 (`D = 4k–131k`) | `48` | `0.9866` / `0.9953` / `0.0052` | `0.9069` / `0.9700` / `0.0175` |
| **Stage-1A** (`bf16`) | Llama-3.1-8B L12/L16 + Gemma-2-2B L6/L10 (`D = 2.3k–131k`) | `180` | `0.9974` / `0.9987` / `0.0032` | `0.9670` / `0.9917` / `0.0137` |
| **Stage-1A `fp32` Anchor** | Llama-3.1-8B L16 pure `float32` (`D = 14k–32k`) | `24` | `0.9995` / `0.9999` / `0.0015` | `0.8701` / `0.9797` / `0.0232` |
| **Stage-2 Sparse MoE** (`bf16`) | Qwen3-30B-A3B L30 (`D = 2k, 98k, 1,048,576`) | `72` | **`0.9999`** / **`0.9999`** / **`0.0014`** | **`0.9992`** / **`0.9997`** / **`0.0037`** |

Representative `1.05M`-feature Sparse MoE predictions (`Qwen3-30B-A3B L30`, `in_dist_cf`, `k=256`):
- `moe_sae_1M` (`D = 1,048,576`, `λ_eff = 663.56`) under `atp_signed`: predicted `+0.6341`, empirical `pure_noise = +0.6334` (`|err| = 0.0007`), `Q_{2\Pi} = +0.6343`.
- `moe_native_neurons` (`D = 98,304`, `λ_eff = 60.42`, `mib_ioi`) under `atp_signed`: predicted `+0.5627`, empirical `pure_noise = +0.5626` (`|err| = 0.0001`).
- `moe_sae_1M` (`D = 1,048,576`, `λ_eff = 789.63`) under `relp_1bwd_ah`: predicted `+0.1890`, empirical `pure_noise = +0.1876` (`|err| = 0.0013`).

### 2.2 Stage-0B Selector Matrix, Case-B Midpoint `RelP`, & Pure `fp32` Parity (`Llama-3.1-8B L16 mlp_out`, `sae_8x`, `k=256`, `n=100`)

| Selector | Category | Native `dlp0` | Pure-Noise Matched `dlp0` | Pure-Noise `odd_z_tilde_gold` (`±SE`, $z$) | `adv_Q2` (match) | Raw `SVD / SAE` (zero rescaling) |
| --- | --- | ---: | ---: | :---: | ---: | ---: |
| `blind` | Cure (label-free) | `+0.3293` | `+0.1353` | `+0.0071 ± 0.0232` (`+0.3σ`) | **`+0.2075`** | `0.20×` (SAE wins) |
| `unsup_jlens` | Cure (label-free) | `+0.3293` | `+0.1462` | `+0.0151 ± 0.0359` (`+0.4σ`) | **`+0.2244`** | `0.08×` (SAE wins) |
| `prompt_split` | Cure (2-fold held-out) | `+0.1715` | `-0.0174` | `-0.0386 ± 0.0209` (`-1.8σ`) | **`+0.0355`** | `0.26×` (SAE wins) |
| `atp_unsigned` | Cure (unsigned `|g|`) | `+0.3293` | `+0.1752` | `+0.0317 ± 0.0466` (`+0.7σ`) | **`+0.1568`** | `0.12×` (SAE wins) |
| `relp_1bwd_ah` | **Leaking** (RelP AH) | `+0.5573` | `+1.8993` | **`+1.5939 ± 0.1100` (`+14.5σ`)** | **`-1.3554`** | **`1.88×` (SVD beats SAE!)** |
| `relp_1bwd_no_ah` | **Leaking** (RelP no-AH) | `+0.6515` | `+1.9127` | **`+2.1892 ± 0.1427` (`+15.3σ`)** | **`-1.2614`** | **`2.13×` (SVD beats SAE!)** |
| `atp_signed` | **Leaking** (AtP) | `+0.7337` | `+1.9257` | **`+2.3657 ± 0.1364` (`+17.3σ`)** | **`-1.1886`** | **`2.16×` (SVD beats SAE!)** |
| `ig_10` | **Leaking** (10-pt GL IG) | `+0.7838` | `+2.0534` | **`+2.4930 ± 0.1416` (`+17.6σ`)** | **`-1.2728`** | **`2.04×` (SVD beats SAE!)** |

- **Case-B per-perturbation midpoint `RelP` (`k=64`):** Recomputing `RelP` at `0.5 * (g_pert + g_end)` leaves leakage unchanged: `cos(g_0, g_end_noise) = +0.9886` (`sae_8x`) and `+0.9884` (`sae_32x`), shifting pure-noise `odd_z_tilde_gold` by only `-0.0079` (`+1.1214 → +1.1135`) and `+0.0028` (`+1.2733 → +1.2761`).
- **Pure `fp32` parity anchor (`n=50`, `L16` `sae_8x` & `swiglu_mlp`):** Across all `30` matched pure-noise cells, `bf16` vs `fp32` correlates at **`r = 0.9963`** (`r = 0.9969` on matched 50-item subset); `sae_8x k=256 adv_Q2` matches tightly across every selector (`blind`: `+0.2089` vs `+0.2075`; `atp_signed`: `-1.1598` vs `-1.1886`; `relp_1bwd_ah`: `-1.2773` vs `-1.3554`; `ig_10`: `-1.1988` vs `-1.2728`).
- **Visual verification:** [fig1_theorem1_bessel_and_leakage.png](figures/fig1_theorem1_bessel_and_leakage.png).

### 2.3 `C8` Paired Rademacher Odd/Even Dissection at `resid_post`

At `resid_post` (`k=64`, `in_dist_cf`), large-norm label-free `blind` pure noise shifts raw `dlp0` positively via even-order corrupt-logit disruption (`+0.4977` nats on `Llama-3.1-8B L16 sae_8x`, `+0.5620` on `Gemma-2-9B L10 sae_131k`). Paired Rademacher evaluation (`±Δx`) proves **100%** of that blind shift is even-order (`even_lp0 = +0.5863` / `+0.4197`), while the directional odd component sits strictly at zero (`odd_z_tilde_gold = -0.0712` [`-1.0σ`] on Llama, `+0.0812` [`+0.8σ`] on Gemma) — contrasted with massive directional leakage under `atp_signed` (`+2.9263` [`+17.3σ`] on Llama, `+4.7092` [`+16.8σ`] on Gemma). See [fig2_c8_rademacher_and_gemma131k_twosite.png](figures/fig2_c8_rademacher_and_gemma131k_twosite.png) (Panel A).

---

## 3. Part II — The Two-Site Basis Law Across 3 Paradigms & Transcoders

### 3.1 Critical Transcoder Hook-Site Discovery (`ln2_unit_rms` / `fold_ln=True`)

Both **Llama-Scope `LXTC`** (`8x`/`32x`) and **Gemma-Scope `2B` Transcoders (`16k`)** are trained on **unit-RMS pre-MLP activations** (`ln2_unit_rms`, folding `post_attention_layernorm` weights into the encoder). Evaluating them on post-weight `ln2_norm` yields broken FVU (`0.90–2.07`), whereas auto-probing `ln2_unit_rms` cuts FVU dramatically across all five single-layer and all ten multi-layer transcoders:

| Model / Layer | Transcoder | `fvu(ln2_norm)` | `fvu(ln2_unit_rms)` | `clean_fvu` | `mean_cos` | `L0` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.1-8B L16 | `transcoder_8x` | `0.9473` | **`0.4726`** | `0.5054` | `0.8118` | `39.8` |
| Llama-3.1-8B L16 | `transcoder_32x` | `0.8957` | **`0.4259`** | `0.4507` | `0.8351` | `36.1` |
| Llama-3.1-8B L12 | `transcoder_8x` | `1.6648` | **`0.9969`** | `0.8502` | `0.7096` | `42.3` |
| Gemma-2-2B L6 | `transcoder_16k` | `2.0747` | **`0.5650`** | `0.4286` | `0.8644` | `118.4` |
| Gemma-2-2B L10 | `transcoder_16k` | `1.3155` | **`0.9369`** | `0.7124` | `0.7471` | `108.9` |

*(Gemma-2 `mlp_out` SAEs similarly live strictly after `post_feedforward_layernorm`: on Gemma-2-9B L10 `131k`, `clean_fvu(m_post) = 0.3062` vs `clean_fvu(m_raw) = 8.7912`, `28.7×` better.)*

### 3.2 `mlp_out` Across All Three Architectural Paradigms (`blind` De-Confounded vs Signed Inversion)

| Architectural Paradigm & Model/Layer | `k` | Native Neurons (`blind` `dlp0`) | Transcoder (`blind` `dlp0`) | Overcomplete SAE (`blind` `dlp0`) | `W_down SVD` (`blind` `dlp0`) | Native vs Next-Best Paired Test | Signed `k=256` Raw `SVD / Dict` Inversion |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Dense SwiGLU** (`Llama-3.1-8B L16`) | `64` | **`+0.6402`** | `+0.4087` (`8x`) / `+0.3905` (`32x`) | `+0.3276` (`8x`) / `+0.3323` (`32x`) | `+0.0086` | `SwiGLU > TC-8x`: `t=2.41, p=0.0179` (`k=16: p=0.037`, `k=256: p=0.034`) | `SVD/TC-8x = 1.56×–1.85×`, `SVD/SAE-8x = 1.88×–2.16×` |
| **Dense SwiGLU** (`Llama-3.1-8B L12`) | `64` | **`+0.1967`** | `+0.1776` (`8x`) | `+0.1636` (`8x`) | `+0.0597` | Consistent 4-way order (`k=256`: `+0.259 > +0.182 > +0.163 > +0.132`) | `SVD/TC-8x = 2.81×–3.08×` |
| **Dense GeGLU** (`Gemma-2-2B L6`, `full=+1.585`) | `64` | **`+1.7573`** (`exact`) / `+1.5344` (`postnorm`) | `+1.3233` (`16k`) | `+1.2080` (`16k`) | `+0.4483` | `GeGLU > TC-16k`: `t=4.94, p=3.17e-6` (`k=256: p=3.22e-9`); `TC-16k > SAE-16k`: `p=0.031` (`k=16: p=0.0019`) | `SVD/TC-16k = 1.48×–1.63×` (`L10: 3.16×–4.40×`) |
| **Dense GeGLU** (`Gemma-2-9B L10`, `131k`) | `256` | **`+0.4214`** (`exact`) / `+0.3911` (`postnorm`) | — | `+0.2577` (`131k`, `32×`) | `+0.1403` | `GeGLU > SAE-131k`: `t=3.62, p=4.69e-4` (`k=64: p=5.11e-3`) | `AtP SVD/SAE-131k = 1.67×` (`+2.32 vs +1.39`), `adv_Q2 = -1.48` |
| **128E Sparse MoE** (`Qwen3-30B-A3B L30`, `full=+0.318`) | `64` | **`+0.4911`** (`98k` routed) | — | **`+0.3299`** (`1.05M`, `512×`, `FVU=0.264`, `cos=0.853`) | `+0.1147` | `MoE Native > SAE-1M`: **`t=4.06, p=9.89e-5`** (`k=16: p=5.64e-4`, `k=256: p=1.40e-4`) | `SVD/SAE-1M = 1.92×–2.25×` (`AtP: +3.01 vs +1.34`, `adv_Q2 = -2.75`, pure noise `+4.12` = `13×` ceiling!) |

> **Two Referee-Proof Robustness Notes on Part II (`mlp_out`):**
> 1. **Norm-matched controls confirm the same `Native > Dict >> SVD` ranking:** Under norm-matched `adv_Q2`, `adv_Qresid`, and paired `odd_adv_Qresid`, native gated neurons beat every SAE and Transcoder across all tested models and layers, while `W_down SVD` collapses near zero (`<= +0.017` `adv_Qresid` on `Qwen3 L30` and `Gemma-2-9B L10`). The only fine-grained metric nuance is that under `adv_Qresid` specifically (unlike `nat_dlp0` and `adv_Q2`), `Llama L16 TC-32x` (`+0.166`) and `Llama L12 TC-8x` (`+0.062`) sit slightly below `SAE-8x` (`+0.221` / `+0.125`) due to `L12` transcoder FVU (`0.997`) / `Q_resid` baseline scaling.
> 2. **Why `blind` `k=64` Native can exceed `full_mlp` ceiling (`Gemma-2-2B L6`: `+1.757` vs `+1.585`; `Qwen3-30B-A3B L30`: `+0.491` vs `+0.318`):** Replacing the entire MLP output injects *all* active neurons—including bulk or corrupt-favoring directions—whereas selecting the largest-magnitude `|\Delta c_j|` (`k=64`) concentrates clean-specific directional bursts (verified via paired directional `odd_adv_Qresid = +0.271` vs `full_mlp odd_z_tilde_gold = +0.190` on `Qwen3 L30`).

### 3.3 `resid_post` Contrast — Overcomplete SAEs Crush `resid_pca_svd` (`10.8×–22.0×`)

At `resid_post` (`k=256`, `blind`, `in_dist_cf`), where no privileged gating nonlinearity exists, orthonormal `resid_pca_svd` collapses toward its residual-rotation null `Q_resid`, whereas overcomplete SAEs retain massive de-confounded advantage `adv_Qresid = nat_dlp0 - q_resid_nm_dlp0`:

| Model / Layer | `SAE` `adv_Qresid` (`k=256`) | `resid_pca_svd` `adv_Qresid` (`k=256`) | Ratio (`SAE / PCA`) | Paired $t$-test ($n=100$) |
| --- | ---: | ---: | ---: | :---: |
| **Gemma-2-9B L10** (`sae_131k`) | **`+8.0609`** | `+0.7489` | **`10.8×`** | `t = 15.19, p = 1.30 × 10⁻²⁷` |
| **Gemma-2-2B L6** (`sae_16k`) | **`+6.1213`** | `+0.5431` | **`11.3×`** | `t = 13.04, p = 3.20 × 10⁻²³` |
| **Gemma-2-2B L10** (`sae_16k`) | **`+7.1219`** | `+0.3234` | **`22.0×`** | `t = 13.67, p = 1.54 × 10⁻²⁴` |

*(Replicates on cross-family `plato_xfamily` at Gemma-2-9B L10: `sae_131k` `odd adv_Qr = +3.4636` vs `resid_pca_svd` `+0.8808`, `3.93×`.)* See [fig2_c8_rademacher_and_gemma131k_twosite.png](figures/fig2_c8_rademacher_and_gemma131k_twosite.png) (Panels B–C) and [fig3_transcoders_3paradigms_moe.png](figures/fig3_transcoders_3paradigms_moe.png).

---

## 4. Stage-1B — Standard 5-Layer Multi-Layer Circuits (`SVA` & `MIB IOI`)

Evaluated across `Llama-3.1-8B` (`L10,12,14,16,18`) and `Gemma-2-2B` (`L4,6,8,10,12`) at pooled budgets `K_total ∈ {32, 128, 512}` (`n = 100`, `1,152` MIB faithfulness curves, `F_LD`, `F_KL`, `CPR`, `CMD`, `CPR_odd`; see [fig4_multilayer_sva_ioi_circuits.png](figures/fig4_multilayer_sva_ioi_circuits.png)):

### 4.1 Three-Tier Leakage Staircase (`Llama-3.1-8B` 5-Layer `sae_8x` & `transcoder_8x`)

| Selector Regime | `SVA sae_8x` `CPR(nat)` | `SVA sae_8x` `CPR(pn_nm)` (`CPR_odd`) | `SVA tc_8x` `CPR(pn_nm)` | `MIB IOI sae_8x` `CPR(nat)` | `MIB IOI sae_8x` `CPR(pn_nm)` (`CPR_KL`) |
| --- | ---: | :---: | ---: | ---: | :---: |
| **True 5-Layer MLP Ceiling** | `F_LD = 0.230` | — | `F_LD = 0.230` | `F_LD = 0.011` | `F_KL = 0.024` |
| `blind` (label-free) | `0.099` | `0.004` (`0.000`) | `0.002` | `-0.009` | `-0.002` (`-0.004`) |
| `unsup_jlens` (label-free) | `0.101` | `0.003` (`-0.005`) | `0.013` | `-0.009` | `-0.002` (`-0.006`) |
| `atp_unsigned` (unsigned) | `0.118` | `0.004` (`-0.018`) | `0.015` | `-0.008` | `0.003` (`0.006`) |
| `atp_prompt_split` (2-fold) | `0.103` | `0.015` (`0.004`) | `0.031` | `0.015` | `0.000` (`0.002`) |
| `relp_prompt_split` (2-fold) | `0.114` | `0.019` (`0.008`) | `0.036` | `-0.008` | `-0.001` (`-0.001`) |
| `ig10_prompt_split` (2-fold) | `0.126` | `0.021` (`0.005`) | `0.034` | `0.017` | `-0.000` (`0.001`) |
| **`atp_insample` (dataset-level)** | `0.131` | **`0.109` (`0.097`)** | **`0.116`** | `0.027` | **`0.040` (`0.079`)** |
| **`relp_insample` (dataset-level)** | `0.129` | **`0.109` (`0.090`)** | **`0.119`** | `-0.002` | **`0.010` (`0.022`)** |
| **`relp_1bwd_ah` (per-item)** | `0.271` | **`0.569` (`0.437`)** | **`0.589`** | `0.011` | **`0.082` (`0.145`)** |
| **`relp_1bwd_no_ah` (per-item)** | `0.315` | **`0.662` (`0.503`)** | **`0.684`** | `0.088` | **`0.258` (`0.428`)** |
| **`atp_signed` (per-item)** | `0.316` | **`0.607` (`0.536`)** | **`0.631`** | `0.092` | **`0.267` (`0.442`)** |
| **`ig_10` (per-item)** | `0.392` | **`0.707` (`0.551`)** | **`0.732`** | `0.112` | **`0.294` (`0.489`)** |

### 4.2 5-Layer `SVA` 4-Way Basis Law & Signed Inversion

- **Llama-3.1-8B `SVA`:** Under both `blind` (`0.181 > 0.103 > 0.099 >> 0.013`) and `atp_prompt_split` (`0.271 > 0.119 > 0.103 > 0.049`), the exact 4-way law holds: **`SwiGLU MLP > Transcoder-8x > SAE-8x >> W_down SVD`**.
- **Gemma-2-2B `SVA` (`F_LD = 0.051`):** Under `blind` (`0.038 > 0.018 > 0.013 > 0.009`) and `atp_prompt_split` (`0.061 > 0.023 > 0.012 > 0.008`), the exact same 4-way law holds (using linearized `geglu_mlp_postnorm_lin`, a conservative lower bound on exact prenorm GeGLU). Under **`atp_insample`**, `W_down SVD` (`0.037`) already overtakes `SAE-16k` (`0.032`); under per-item **`atp_signed`/`ig_10`**, `W_down SVD` (`0.226` / `0.256`) overtakes **both** `SAE-16k` (`0.167` / `0.198`) and `Transcoder-16k` (`0.177` / `0.213`), while pure Gaussian noise (`0.332–0.385`) crushes all four native bases (`7.5×` ceiling).
- **Natural null test (`MIB IOI`):** Because attention heads rather than 5-layer MLPs carry IOI (`F_LD(C_all5) = 0.011` Llama, `0.001` Gemma), de-confounded selectors honestly report `CPR ≈ 0.00`, whereas per-item signed attribution fabricates an illusory MLP IOI circuit: on Llama `sae_8x`, `AtP`/`RelP no-AH`/`IG-10` pure noise reaches `CPR = 0.258–0.294` (`CPR_KL = 0.428–0.489`, `18×–20×` the true `F_KL = 0.024`) and `RelP AH` reaches `0.082` (`CPR_KL = 0.145`; full 4-basis signed range `0.039–0.294`); on Gemma `sae_16k`, `AtP`/`RelP no-AH`/`IG-10` reaches `0.127–0.165` (`CPR_KL = 0.192–0.252`, `48×–63×` the true `F_KL = 0.004`) and `RelP AH` reaches `0.030` (`0.051`; full 4-basis signed range `0.014–0.165`).

---

## 5. Systems Engineering Verification (`Qwen3-30B-A3B` Prefix-Streaming on 48 GB L40S)

Our 3-phase `prefix_stream` engine ran full 48-layer `Qwen/Qwen3-30B-A3B` (`bf16`) + `1,048,576`-feature ByteDance-Seed MoE SAE + exact `98,304`-neuron routed MoE basis (`clean_max_rel_err = 6.70e-3`, `max_unit_norm_dev = 5.25e-6`) on a single 48 GB L40S (`g6e.4xlarge`; remote console log: `133.3 GB` host RAM, `11.98s` `131k`-tiled `fp64` Gram) in **`2,430.5s`** (`40.5` min, verified in `summary.json`):
- **Suffix parity:** Bit-exact `max_logit_diff = 0.00e+00`, `max_lp0_diff = 0.00e+00` on both `in_dist_cf` and `mib_ioi`.
- **Memory profile (`vram_telemetry` in `summary.json`):** Peak GPU allocation = **`23.30 GB`** (`< 50%` of 48 GB L40S: `15.14 GB` during 12-layer prefix streaming, `22.21 GB` during suffix gradient/RelP/IG-10 pass, `23.30 GB` during `131k`-tiled `1.05M` SAE encoding & `fp64` Gram). Host RSS peaked at `109.91 GB` during initial 531-tensor safetensors load and stabilized at `41.46–58.30 GB` (`>= 128 GiB` host RAM required for safetensors loading).

---

## 6. Publication Figures (All 300 DPI, Disk-Generated & Visually Verified)

1. [fig1_theorem1_bessel_and_leakage.png](figures/fig1_theorem1_bessel_and_leakage.png) — Theorem 1* Bessel-$K_0$ + $\Sigma_W$ fit (`n=48`), `13.2σ–17.6σ` leakage vs zero-leakage cures + Case-B midpoint `RelP`, raw unrescaled `SVD/SAE` inversion & `adv_Q2` sign flip.
2. [fig2_c8_rademacher_and_gemma131k_twosite.png](figures/fig2_c8_rademacher_and_gemma131k_twosite.png) — `C8` paired Rademacher odd/even dissection at `resid_post`, Gemma-2-9B `131k` Two-Site Law (`GeGLU > 131k SAE` at `mlp_out` vs `131k SAE >> PCA 10.8×` at `resid_post`), and `AtP` inversion.
3. [fig3_transcoders_3paradigms_moe.png](figures/fig3_transcoders_3paradigms_moe.png) — Universal pure-noise leakage across all 3 architectural paradigms + Transcoders + `bf16 vs fp32` parity inset (`r=0.9963`) + `Qwen3-30B-A3B 1.05M` MoE (`Theorem 1* R² = 0.999`).
4. [fig4_multilayer_sva_ioi_circuits.png](figures/fig4_multilayer_sva_ioi_circuits.png) — 5-layer `SVA` & `MIB IOI` circuit `CPR` vs dashed full-5-layer ceilings (`0.230` & `0.011`) and 3-tier aggregation leakage staircase (`CPR`, `F_KL`, `Odd`).
