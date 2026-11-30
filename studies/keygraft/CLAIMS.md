# `KEYGRAFT` — Metal-Verified Claims, Limitations & Errata Ledger

**Last Audited:** `2026-11-29` (every number below verified directly against raw disk JSONs under `results/keygraft/`).
**Rule:** Never cite a number in prose or a paper draft unless it appears in Section 1 or Section 2 below with its exact denominator, statistical test (`p` and Holm `q`), and scope caveat. Never promote Section 3 failed gates or retracted statements.

---

## 1. Core Metal-Verified Claims (Supported Directly by Raw JSONs)

### Claim KG-1: SwiGLU `W_gate` Causally Dominates Write-Norm-Matched `W_up` (Opposite to Bulk MSE)
- **Statement:** Under cross-family residual Procrustes key swap (`G00`), clamping recipient post-swap SwiGLU gate activations (`G10`) beats clamping write-norm-matched up-projections (`G01_norm_matched`) across all `4/4` PopQA pairs (`n=350` each) and zero-shot Non-PopQA OOD (`n=200`), despite `W_gate` having smaller bulk MSE (`ratio_mse < 1.0`).
- **Exact JSON Receipts:**
  - `results/keygraft/v8_exp9a_mistral_qwen25/v8_exp9a_swiglu_summary.json` (`n=350`): `G10 = 42.57%` vs `G01_norm_matched = 18.57%` (**`+24.00 pp`**, McNemar `p = 2.50e-20`, Holm `q = 2.25e-19`; Durkalski `p = 6.87e-15`, Holm `q = 6.18e-14`).
  - `results/keygraft/v8_exp9a_llama_qwen3_30b/v8_exp9a_swiglu_summary.json` (`n=350`): `G10 = 46.29%` vs `G01_norm_matched = 27.14%` (**`+19.14 pp`**, McN `p = 1.00e-15`, Holm `q = 8.00e-15`; Durk `p = 1.14e-11`, Holm `q = 9.14e-11`).
  - `results/keygraft/v8_exp9a_llama_qwen3_8b/v8_exp9a_swiglu_summary.json` (`n=350`): `G10 = 38.86%` vs `G01_norm_matched = 21.14%` (**`+17.71 pp`**, McN `p = 2.14e-14`, Holm `q = 1.93e-13`; Durk `p = 1.70e-10`, Holm `q = 1.53e-9`).
  - `results/keygraft/v8_exp9a_qwen25_olmoe/v8_exp9a_swiglu_summary.json` (`n=350`): `G10 = 42.57%` vs `G01_norm_matched = 31.14%` (**`+11.43 pp`**, McN `p = 4.57e-7`, Holm `q = 3.20e-6`; Durk `p = 1.31e-5`, Holm `q = 9.15e-5`).
  - `results/keygraft/v81_polish/block_B.done.json` (Non-PopQA OOD, `Llama-3.1-8B -> Qwen2.5-7B`, `n=200`, fit on PopQA only): `G10 = 74.50%` vs `G01_norm_matched = 34.50%` (**`+40.00 pp`**, McN `p = 2.74e-21`, Durk `p = 6.33e-16`, Holm-Durk `q = 4.43e-15`).
- **Scope / Caveat:** Primary unconfounded claims use `p_subj`-only swaps (`G10`); dual-position `t_ans` claims must always subtract the `G10_ans_only_no_key` baseline (`7.14%–29.71%`).

### Claim KG-2: Blind Forward-Deficit (`|Δm|`) Native SwiGLU Basis Advantage vs. Supervised `J-Lens` Collapse
- **Statement:** Selecting top-$k$ coordinates by blind forward activation deficit (`|Δm|`) favors native SwiGLU neurons over write-norm-matched Haar-rotated coordinates (`Q_{2\Pi}`) on full post-layers (`4/4` PopQA) and 5-layer bands (`4/4` PopQA + Non-PopQA OOD). Switching to supervised 5-layer target-gradient (`J-Lens`) selection eliminates the native advantage on **`3/4` PopQA pairs + Non-PopQA OOD (`4/5` NS)**, leaving one small significant pair (`Mistral -> Qwen2.5 +3.71 pp, Holm p = 0.0470`).
- **Exact JSON Receipts:**
  - Full post-layers (`S_nat_k - S_q2pi_exp_write_k`, `n=350`): `Mistral->Q2.5 +14.57 pp` (Holm `q=5.08e-10`), `Llama->Q3-30B +12.29 pp` (`q=1.28e-8`), `Q2.5->OLMoE +10.57 pp` (`q=1.97e-7`), `Llama->Q3-8B +4.29 pp` (`36.00% vs 31.71%`).
  - 5-layer blind forward (`S_nat_band_k - S_q2pi_band_fwd_write_k`): `Mistral->Q2.5 +11.71 pp` (Holm `q=3.85e-7`), `Q2.5->OLMoE +11.14 pp` (`q=2.50e-8`), `Llama->Q3-30B +5.14 pp` (`q=0.0063`), `Llama->Q3-8B +3.71 pp` (raw Durk `p=0.0132`, Holm `q=0.110` NS); Non-PopQA OOD (`Block B`, `n=200`) **`+26.50 pp`** (`76.50% vs 50.00%`, McN `p=3.11e-15`).
  - 5-layer supervised `J-Lens` (`S_jlens_band_k - S_q2pi_band_jlens_write_k`):
    - `Mistral->Q2.5`: **`+3.71 pp` (`68.00% vs 64.29%`, Durk `p=0.0129`, Holm `p=0.0470` — SIGNIFICANT)**
    - `Llama->Q3-30B`: `+1.71 pp` (`64.86% vs 63.14%`, Durk `p=0.567`, Holm `q=0.354` NS)
    - `Llama->Q3-8B`: `-0.86 pp` (`69.43% vs 70.29%`, Durk `p=0.893`, Holm `q=0.648` NS)
    - `Q2.5->OLMoE`: `-2.00 pp` (`69.43% vs 71.43%`, Durk `p=0.367`, Holm `q=0.430` NS)
    - Non-PopQA OOD (`Block B`, `n=200`): `+2.50 pp` (`95.50% vs 93.00%`, McN `p=0.180`, Holm `q=0.345` NS).
- **Scope / Caveat:** `Lemma 3a`'s `0.006–0.020 pp` numerical verification (`Block B offline_gaussian_null_audit`) validates the analytic chi-tail formula against empirical `Q_{2\Pi}` rotated energy capture (`0.03505 vs 0.03525`), **not** the accuracy gap.

### Claim KG-3: Overwrite (`blend`) vs. Pure-Additive (`add`) OOF Shrinkage Double-Reversal
- **Statement:** Across all `12/12` `(pair, arm_family)` cells in `EXP-9B` (`3` donor families × Dense & MoE × `A0/A1/A3`), applying identical OOF MMSE shrinkage (`s_shrink` vs `s_push`) at `α = 1.0` **increases** `KL_known` under overwrite (`blend`, `+0.051..+0.813` nats) while **decreasing** `KL_known` **`8.3×–48.4×`** under pure-additive (`add`) grafting (tracking $(s_{\text{sh}}/s_{\text{push}})^2$).
- **Exact JSON Receipts:** `results/keygraft/v8_exp9b_{llama_qwen25,llama_qwen3_8b,mistral_qwen25,qwen25_olmoe}/v8_exp9b_pareto_summary.json` (`H9B_3_oof_shrink_double_reversal`), all `12/12` permutation **`p = 9.999e-5`** (exact floor of `10,000` permutations, `1 / 10,001`).

### Claim KG-4: Zero-Donor Cross-Family Weight Grafting Hits a Negative-`ΔLogP_0` Viability Wall
- **Statement:** Inside `KL_known <= 0.25, Ret_known >= 85%`, zero-donor live cascades (`A0`) achieve low binary `T1` accuracy on absent facts and **negative mean `ΔLogP_0`** across all 4 pairs — establishing a genuine negative result for zero-donor Procrustes MLP transplantation.
- **Exact JSON Receipts (`v8_exp9b_*/v8_exp9b_pareto_summary.json`, `pareto_frontier.by_template.T1.A0`):**
  - `Llama->Qwen2.5 (n=150)`: `A0_add_push_025` `2.00%` (`ΔLogP_0 = -0.079`, `KL=0.072`, `Ret=87.0%`)
  - `Mistral->Qwen2.5 (n=150)`: `A0_add_shrink_050` `2.67%` (`ΔLogP_0 = -0.035`, `KL=0.010`, `Ret=96.0%`)
  - `Llama->Qwen3-8B (n=150)`: `A0_add_shrink_050` `6.67%` (`ΔLogP_0 = -0.052`, `KL=0.033`, `Ret=88.8%`)
  - `Qwen2.5->OLMoE (n=26, underpowered)`: `A0_add_push_050` `15.38%` (`ΔLogP_0 = -0.130`, `KL=0.059`, `Ret=96.0%`).

---

## 2. Bounded / Scope-Sensitive / Exploratory Claims (Must Cite Exact Caveats)

### Claim KG-5: Within-Model Causal Amplitude-Homogeneity Sweep & Cross-Architecture Fiber-Width Trend
- **Receipts:**
  - `v81_polish/block_A1.done.json` (`Mistral->Qwen2.5`, `D=18,944`, `n=250`, `G00=25.20%`): sweeping `B = 1 → 2 → 4 → 8 → 16 → ∞` flips accuracy `-13.20 pp` (`Holm-McN q=3.50e-6`) → `+1.20 pp` (NS) → `+7.20 pp` (`Holm-Durk q=0.0252`) → `+6.40 pp` (`q=0.0483`) → `+7.60 pp` (`Holm-McN q=0.0103`, `Holm-Durk q=0.0252`).
  - `v8_exp9a_llama_qwen3_30b` (`D_exp=768`, `n=350`): `G10_full_flat_rms − G00 = +10.00 pp` (McN `p=5.13e-6`, Holm `q=2.56e-5`).
  - `v81_polish/block_A2.done.json` (`Mistral->Qwen3-30B`, `D_exp=768`, `n=250`): `B=1` is `+6.00 pp` (raw Durk `p=0.0217`, McN `p=0.0489`, **Holm-Durk `q=0.152` / Holm-McN `q=0.342` NS**); clears Holm-Durk from `B=2` (`+6.80 pp`, `q=0.0135`) and both Holm families at `B=∞` (`+8.40 pp`, `q=0.0075/0.0022`).
- **Mandatory Caveats:** `v8.1` `Blocks A1/A2` were post-hoc polish runs with **no prior git-locked pre-registration**; `B=1` on `D_exp=768` clears Holm only for 1 of 2 donors.

### Claim KG-6: MoE Routing Overlap & Within-Expert `W_gate` Mediation
- **Receipts (`v8_exp9a_qwen25_olmoe` & `v8_exp9a_llama_qwen3_30b`, `n=350`):** Raw Procrustes `G00` gets `28.86%` (OLMoE) / `30.29%` (Qwen3-30B) with `82.6% / 80.1%` shared top-8 expert overlap. Clamping the router alone (`C10_router`) adds only **`+0.00 pp`** (`p=1.0`) / **`+2.00 pp`** (`p=0.167` NS). Clamping within-expert `W_gate` (`G10`) jumps to `42.57%` (`+13.71 pp`) / `46.29%` (`+16.00 pp`) vs `G11` (`45.14%` / `42.00%`, i.e., `90–98%` of the `G00 -> G11` gap).
- **Mandatory Caveat:** Never conflate `90–98%` `G10/G11` gap closure with raw transfer accuracy (`29–30%`), and never claim router clamping drives the lift (router clamping adds `0–2 pp` because Procrustes already aligns routing at `~80%`).

### Claim KG-7: `W_up` Directional Desynchronization (`G01_norm_matched - G00`)
- **Receipts (`v8_exp9a_*`, `n=350`; `Block B`, `n=200`):** Significant negative on deep dense (`Llama->Q3-8B -9.14 pp` Holm `q=0.0494`; `Mistral->Q2.5 -8.57 pp` Holm `q=0.0082`; OOD `-13.50 pp` Holm `q=2.60e-4`), **not significant** on `Llama->Q3-30B` (`-3.14 pp`, McN `p=0.177`, Durk `p=0.305`), and **opposite-sign positive** on shallow `10L` `OLMoE` (`+2.29 pp`, McN `p=0.256`, Durk `p=0.0023`). Always state all cells, including NS and opposite-sign cells.

### Claim KG-8: Joint Orthogonal Subspace Retention (`R_joint`)
- **Receipts:** `R_joint` (fit jointly on `POOL_FIT` `(h_mid, h_out, d_mlp)`) retains `96.5–100.7%` (PopQA) and `93.5–97.2%` (`Block B` OOD, `n=1,456`) of separate-fit cosine alignment — **where raw held-out cosines are moderate**: PopQA `d_mlp 0.160–0.240`, `h_mid 0.365–0.455`, `h_out 0.363–0.458`; OOD `d_mlp 0.117` (vs `0.121`), `h_mid 0.272` (`0.285`), `h_out 0.288` (`0.308`), shuffled `-0.010`.
- **Mandatory Caveat:** Always print raw cosines alongside retention ratios (`>100%` reflects small denominators).

### Claim KG-9: 4-Edge Inter-Model Plaquette Holonomy Time-Arrow
- **Receipts:** `8/8` `(pair, side)` cells at `n_fit = 2,000 < d` (`EXP-9B`); single-pair full-rank check (`Block C`, `Llama-3.1-8B -> Qwen2.5-7B`, `n_fit = 5,000 > d`, `zero_var_dim = 0`): `d_mlp` E-wt `2.03×/1.78×` fwd, `d_mlp top_64` `3.29×/2.98×` fwd, `h_mid bottom_512` `10.32×/5.28×` fwd.
- **Mandatory Caveat:** Full-rank `Block C` covers **`1` model pair only, with no bootstrap CI, no random-null control, and no Mistral**.

---

## 3. Failed Gates, Refuted Hypotheses & Retracted Overstatements (2026-11-29 Audit Errata)

| Item | Stored Ground Truth | Retracted / Corrected Statement |
|---|---|---|
| **`G0_PLANTED` (`phase0_llama31_qwen25/g0_planted.json`)** | **`status: "FAIL"`** (`72.55%/78.43% < 90%` min; `scale_err = 1.263e-3 >= 1e-3`; `wrong_orth_semi = 3.92% > 3%`; `n=51`). | Do NOT cite as a passed gate or "verified ceiling". |
| **5L `J-Lens` Native Parity (`EXP-9A`)** | `Mistral->Q2.5 +3.71 pp` is **Holm significant (`p = 0.0470`)**. | Corrected from `"4/4 HB NS"` to **`3/4` PopQA NS + OOD NS (`4/5` NS overall)**. |
| **Zero-Donor `A0` Viable Ceiling (`EXP-9B`)** | Viable `A0` hits `2.00%, 2.67%, 6.67%` (`n=150` dense) & `15.38%` (`n=26` OLMoE), all with negative `ΔLogP_0`. | Corrected from `"capped at <= 2.00% on dense pairs"`. |
| **MoE `"90–98% through routing"`** | Raw `G00 = 28.9–30.3%`, `C10_router` lift = `+0.0–+2.0 pp`. | Retracted; `90–98%` is `G10/G11` gap closure driven by within-expert `W_gate`. |
| **`"Zero open confounds / ready to write"`** | `8` mandatory limitations remain (`THEORY_SYNTHESIS.md §4`), including open `MC-6`, single-pair `Block C` (no CI/null), and post-hoc `v8.1`. | Retracted. |
| **Triggered Kill Rules (`EXP-7b/8/9A/9B`)** | `H9A_1` (`3/4` killed), `H9A_2(ii)` (`3/4` killed), `H9A_4(ii)` (`3/4` PopQA killed), `H9A_5(i)` (`3/4` killed), `H8_3/H9B_3` `blend` rescue (`12/12` killed), `H8_4`, `H8_5`, `H9B_5` `T0 A1>A0` (`2/4` killed). | Always report literally as triggered kills. |
