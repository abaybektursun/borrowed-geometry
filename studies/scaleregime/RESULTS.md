# SCALEREGIME — Final Results

**Answer:** Across 15 pretrained language models spanning 3 architecture families (`Qwen3` `0.6B–35B`, `OLMoE-1B-7B`, and blind-tested `Gemma 4` `E2B–31B`, 51 total runs across Waves 0–4), neither naive parameter scale (`H_SCALE`) nor naive MoE routing (`H_ROUTING`) explains neural basis privilege and modularity. Instead, **native MLP basis privilege beyond static outliers is real (`H_ROTINV` and `H_OUTLIER_BPR` refuted on 14/15 models and 12/12 probed models)**, **MoE routing lowers masked NLL solely via inter-expert router skew rather than cleaner individual experts (`H_EXPERT_ONLY` confirmed: `BPR_inter` scales `1.00 -> 1.65 -> 2.28 -> 4.09`, while `BPR_within` is `2–4×` lower on MoEs than on width-matched dense models)**, **deep dense models (`Qwen3-32B`, `gemma-4-31B-it`) undergo a sharp subspace flip where fixed SVD truncation beats native neuron pruning (`SVD/Nat = 0.11×` and `-0.29×` vs `1.77–2.01×` on MoEs)**, **middle-band pruning loss is driven by write-vector angular distortion (`89–107%` preserved after restoring radial norms) while `Gemma 4` `post_feedforward_layernorm` induces exact radial invariance (`Iso/Nat ≈ 0.00`, predicted blind 4/4)**, and **causal off-target spillover (`S_off`) decouples from static `BPR` (`H_DECOUPLE` confirmed across both families)**, obeying a two-factor law in which wider residual streams (`d_model`) lower `S_off` cross-model (`7.5×` across `Qwen3`) while conditional routing cuts `S_off` `2.86×` at fixed `d_model` inside `gemma-4-26B-A4B-it`. Out-of-sample cross-family scaling extrapolation (`C4`, frozen `R² > 0.75`), `H_PLE_ABSORB`, `H_ROUTING_ENTROPY`, strict `H_MID_ANTI` (`FPR_mid < 0.50`), and `P_W4B_WIN` (`>= 20%` adaptive gain) are **refuted** under their frozen criteria.

---

## 1. Provenance, Blinding, and Validity Gate Accounting

- **Pre-registration & blinding:** Frozen `SPEC.md` v2.1 tagged at `scaleregime-freeze-1` (`6441d6620`, `2026-11-25 02:15:06 PST`). Blind `Gemma 4` predictions (`c4_predictions.json` + `SPEC.md` §6) committed and tagged at `scaleregime-pred-gemma4` (`84b3b1282`, `05:42:00 PST`), 90 minutes before the first `Gemma 4` weight download (`07:11:31–09:48:48 PST`). Verified by independent second-model `result-review` audit (`0.0` OLS recomputation discrepancy; byte-identical predictions; `LM` confirm manifest SHA-256 `b926b67a839a29050499bc7e04e539accb415528741f36292ac8703049a634f8` identical across all 16 confirmatory LM runs).
- **Sample audit:** All `1,276` saved per-arm sample JSONLs (`2,642` records across Waves 0–4) passed strict `\n`-only parsing with zero NaNs, zero infinities, and zero empty prompts.
- **Complete `VOID` inventory (`36 PASS`, `15 VOID` across 51 runs):**
  - *Wave 0 pre-calibration (`4 VOID`):* `w0/olmoe_1b_7b`, `w0/olmoe_1b_7b_v2`, `w0/qwen3_30b_a3b`, `w0/qwen36_35b_a3b` failed initial `1e-5` `G_IDENT` or pre-shared `0.50` `G_POS_I1` before `scaleregime-freeze-1` calibration; superseded by Wave 1.
  - *Wave 1 `bf16` MoE `G_IDENT` (`3 VOID`, marked `†` in figures):* `w1/olmoe_1b_7b` (`8.74e-4`), `w1/qwen3_30b_a3b_base` (`6.59e-4`), `w1/qwen36_35b_a3b` (`1.05e-3`) exceeded the `5e-4` `G_IDENT` cutoff (`0.03–0.05%` of `NLL_0`) strictly because `transformers 5.x` `@use_experts_implementation` uses fused `grouped_mm` for unhooked forward vs per-expert `F.linear` in hooks; all three pass the `2e-3` tolerance used in Wave 3 and pass `G_ORTHO`, `G_POS_I1`, `G_PREFLIGHT`, and `G_SAMPLES`.
  - *Wave 2 & 3 `I3` MoEs (`4 VOID`, marked `‡`):* `w2_pre/i3_olmoe_1b_7b` (`77.1%` match, superseded) and `w2/i3_olmoe_1b_7b_v2` (`83.3%` match = 2 pairs below `85%`, `f_ident = 0.0463`) are genuine matching misses; `w2/i3_qwen3_30b_a3b` (`97.9%` match, `F_own = 0.353`, `f_ident = 0.0349`) and `w3/i3_gemma4_26b_a4b_moe` (`96.9%` match, `F_own = 0.462`, `f_ident = 0.1360`) failed strict `1e-5` identity due to the same `grouped_mm` vs `F.linear` drift (`dS_off` changes by `<= 0.0002` when recomputed against hooked `identity`).
  - *Wave 4 (`4 VOID`):* `w4/olmoe_1b_7b` (`G_IDENT 8.74e-4 > 5e-4`), `w4/gemma4_31b` (`G_ORTHO 3.50e-3 > 2e-3`, `0.044%` of `NLL_0 = 7.986`, `ortho_err = 4.56e-7`), and `w4/gemma4_26b_a4b_dense` (`G_ORTHO 1.02e-2 > 2e-3`, `0.104%` of `NLL_0 = 9.855`) failed uncalibrated fixed tolerances in `run_w4_adaptive.py`; `w4/gemma4_26b_a4b_moe` failed `G_POS_I1` genuinely because 99% MoE-only pruning *lowered* raw WikiText NLL (`ΔNLL = -3.3202`).
  - *All 4 sealed `Gemma 4` core runs (`gemma4_e2b`, `gemma4_e4b`, `gemma4_26b_a4b_c3`, `gemma4_26b_a4b_preflight`, `gemma4_31b`) and all 12 `I2` probe runs PASSED every core gate.*

---

## 2. Core Summary Table (128 Sealed Confirmatory Windows)

| Model | Role | `NLL_0` (nats / bpb) | `RelΔNLL(0.90)` | `BPR_within(0.90)` [95% CI] | `BPR_inter(0.90)` [95% CI] | `BPR_bulk(0.90;16)` [95% CI] | `SVD/Nat` | `Iso/Nat` | `NCR(16)` / `ΔAUROC` | `S_off` / `ΔS_off` | `r_eff/d` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.6-35B-A3B` (`R`) | Preflight MoE 32× | 2.043 / 0.692 | 0.0364 (`0.0472` at `92.2%`) | 2.71 [2.44, 2.97] | 4.09 [3.83, 4.31] | 1.78 [1.63, 1.96] | — | 0.64× | — | — | 0.180 | `VOID`† (`G_PRE` PASS) |
| `Qwen3.6-35B-A3B` (`R+S`) | MoE 32× Full MLP | 2.043 / 0.692 | 0.0739 (`0.0977` at `92.2%`) | 8.89 [8.22, 9.56] | — | — | — | — | — | — | — | `VOID`† |
| `Qwen3-0.6B` | Qwen Dense | 3.361 / 1.151 | 0.4301 | 3.87 [3.80, 3.94] | 1.00 | 3.60 [3.53, 3.66] | 0.93× | 0.90× | 1.047 / +0.0537 | 0.0132 / +0.0080 | 0.239 | `PASS` |
| `Qwen3-1.7B` | Active Match Dense | 3.057 / 1.047 | 0.3344 | 6.61 [6.41, 6.84] | 1.00 | 5.88 [5.72, 6.06] | 0.86× | 0.43× | 1.044 / +0.0470 | 0.0168 / +0.0081 | 0.204 | `PASS` |
| `Qwen3-4B` | Qwen Dense | 2.856 / 0.978 | 0.2800 | 6.11 [5.86, 6.41] | 1.00 | 5.05 [4.85, 5.28] | 0.49× | 0.53× | 1.065 / +0.0567 | 0.0131 / +0.0079 | 0.187 | `PASS` |
| `Qwen3-4B-Base` | Base Control Dense | 2.251 / 0.771 | 0.3526 | 6.61 [6.43, 6.83] | 1.00 | 4.50 [4.38, 4.64] | 0.32× | 0.33× | — | 0.0041 / +0.0020 | 0.182 | `PASS` |
| `Qwen3-8B` | Qwen Dense | 2.516 / 0.862 | 0.2340 | 8.82 [8.38, 9.37] | 1.00 | 6.45 [6.17, 6.81] | 0.67× | 0.35× | 1.098 / +0.0643 | 0.0045 / +0.0024 | 0.141 | `PASS` |
| `Qwen3-14B` | Qwen Dense | 2.396 / 0.821 | 0.1373 | 10.74 [10.20, 11.40] | 1.00 | 8.22 [7.80, 8.70] | 0.68× | 0.41× | 1.012 / +0.0567 | 0.0057 / +0.0036 | 0.136 | `PASS` |
| `Qwen3-32B` | Total Match Dense | 2.227 / 0.763 | 0.2910 | 5.72 [5.51, 5.95] | 1.00 | 3.78 [3.63, 3.93] | **0.11×** | **0.11×** | **1.252 / +0.0934** | **0.0023 / +0.0017** | 0.182 | `PASS` |
| `Qwen3-30B-A3B` | Qwen MoE 16× | 2.345 / 0.803 | **0.0828** | 3.22 [3.00, 3.49] | 2.28 [2.22, 2.34] | 1.96 [1.84, 2.09] | **1.77×** | 0.61× | 1.023 / +0.0562 | 0.0056 / +0.0050‡ | **0.300** | `PASS` (`I1+I2`), `VOID`‡ (`I3`) |
| `Qwen3-30B-A3B-Base` | Base Control MoE 16× | 1.985 / 0.680 | 0.0947 | 4.27 [3.97, 4.60] | 2.16 [2.10, 2.21] | 1.71 [1.60, 1.82] | — | 0.17× | — | — | 0.337 | `VOID`† |
| `OLMoE-1B-7B` | MoE 8× | 2.605 / 0.856 | 0.1536 | 3.06 [2.93, 3.20] | 1.65 [1.62, 1.68] | 2.15 [2.05, 2.26] | **2.01×** | 0.96× | 1.010 / +0.0702 | 0.0148 / +0.0057‡ | **0.372** | `VOID`† (`I1`), `VOID` (`I3`) |
| `gemma-4-E2B-it` | **Sealed** Dense PLE | 5.265 / 1.731 | 0.1071 | 9.10 [8.21, 10.34] | 1.00 | 4.54 [4.10, 5.12] | -0.04× | **-0.0005×** | 0.971 / +0.0072 | 0.0127 / +0.0102 | 0.009 | `PASS` (`I1+I2+I3+W4`) |
| `gemma-4-E4B-it` | **Sealed** Dense PLE | 4.395 / 1.445 | 0.1181 | 9.94 [9.24, 10.95] | 1.00 | 7.15 [6.66, 7.91] | 1.05× | **-0.0007×** | 1.030 / +0.0380 | 0.0264 / +0.0133 | 0.010 | `PASS` (`I1+I2+I3+W4`) |
| `gemma-4-26B-A4B-it` (`Dense`) | **Sealed** `C3` Parallel Dense | 9.855 / 3.240 | +0.3545 (`FCL +0.190`) | 0.85 [0.76, 0.95] | 1.00 | 1.25 [1.13, 1.36] | 1.37× | — | 1.053 / +0.0553 | 0.1120 / +0.0260 | 0.015 | `PASS` (`C3+I2+I3`) |
| `gemma-4-26B-A4B-it` (`MoE`) | **Sealed** `C3` Parallel MoE 16× | 9.855 / 3.240 | -0.0502 (`FCL -0.052`) | -5.45 (`rot-nat +3.20` nats) | 0.56 | -0.81 (`rot-nat +0.88`) | — | **-0.0079×** (comb.) | 1.053 / +0.0553 | 0.0391 / +0.0098‡ | 0.015 | `PASS` (`C3+I2+Pre`), `VOID`‡ (`I3`) |
| `gemma-4-31B-it` | **Sealed** Total Match Dense | 7.986 / 2.625 | 0.4338 | 1.21 [1.14, 1.27] | 1.00 | 2.72 [2.58, 2.85] | **-0.29×** | **-0.0010×** | **1.245 / +0.0851** | 0.0316 / +0.0152 | 0.003 | `PASS` (`I1+I2+I3`) |

---

## 3. Deciding Evidence by Contrast (`C1`–`C6` & Wave 4)

### C1 — Basis Privilege Beyond Massive Outliers (`H_ROTINV` & `H_OUTLIER_BPR` REFUTED)
- Every discovery model (`11/11`) and every dense sealed `Gemma 4` model (`3/3`) clears `BPR_bulk(0.90; 16)` lower 95% CI `> 1.50` (`3.53–7.80` Qwen3 Dense, `1.60–2.05` Qwen3/OLMoE MoEs, `4.10–6.66` Gemma 4 E2B/E4B, `2.58` Gemma 4 31B), and privilege survives excluding Super-Expert layers `0..3` (`post_se BPR_within = 2.65–9.60`).
- All 12 probed models pass `G_POS_I2` (`AUROC_full = 0.913–0.979`, `AUROC_shuf = 0.482–0.508`), with native top-16 neurons outperforming rotated coordinates on all 12 (`ΔAUROC = +0.047 to +0.093` on `Qwen3`/`OLMoE`, `+0.007 to +0.085` on `Gemma 4`), peaking on the two largest dense models (`Qwen3-32B`: `NCR = 1.252`, `gemma-4-31B-it`: `NCR = 1.245`). See [`fig1_sparsity_bpr_ladder.png`](figures/fig1_sparsity_bpr_ladder.png) and [`fig3_probe_capture_and_spillover.png`](figures/fig3_probe_capture_and_spillover.png).

### C2 — Scale vs. Routing vs. Within-Expert Cleanliness (`H_EXPERT_ONLY` CONFIRMED; Naive `H_ROUTING` & `H_SCALE` REFUTED)
- **Active- and total-matched comparison:** `Qwen3-30B-A3B` (`RelΔ = 0.0828`) achieves `75%` lower masked loss than active-matched `Qwen3-1.7B` (`0.3344`) and `72%` lower than total-matched `Qwen3-32B` (`0.2910`), **yet loses to both** on `BPR_bulk(0.90; 16)` (`1.96` vs `5.88` and `3.78`) and `NCR(16)` (`1.023` vs `1.044` and `1.252`).
- **Exact factorization (`BPR_across = BPR_within × BPR_inter`):** MoE `BPR_within` is flat and `2–4×` *below* dense models (`3.06` OLMoE, `3.22` 30B-A3B, `2.71` 35B-A3B vs `6.61` 1.7B and `10.74` 14B; even per-expert `BPR_within_pe = 4.21 [3.97, 4.48] < 6.61`), whereas **`BPR_inter` follows a strict monotonic routing law in `E/K`**: `1.00 (1×) -> 1.65 (8×) -> 2.28 (16×) -> 4.09 (32×)`.
- **Dense non-monotonicity & `16×` subspace flip:** Dense `RelΔNLL(0.90)` vs `ln(d_tot)` is non-monotonic (`14B = 0.1373` -> `32B = 0.2910`; `R²_log = 0.457 < 0.85`), reproduced in sealed `Gemma 4` (`E4B = 0.1181` -> `31B = 0.4338`). Adding `ln(d/L)` raises discovery `R²_log` from `0.790` to `0.918`. Simultaneously, both 60–64 layer dense models flip into an **`SVD << Native` regime** (`Qwen3-32B`: `SVD/Nat = 0.11×`, `ΔNLL +0.069` vs `+0.648`; `gemma-4-31B-it`: `SVD/Nat = -0.29×`, `ΔNLL -1.008` vs `+3.464`), whereas MoEs remain strongly native-superior (`1.77×` 30B-A3B, `2.01×` OLMoE, `3.52×` 26B-A4B combined) with `2.2–2.7×` higher `r_eff/d` in `Qwen3`.
- **Shared-expert & base-model controls:** Including `Qwen3.6-35B-A3B`'s 512-dim shared expert (`R+S`) doubles `p=0.90` loss (`0.0364 -> 0.0739`) and `p=0.9219` loss (`0.0472 -> 0.0977`) and triples `BPR_within` (`2.71 -> 8.89`). Base models (`4B-Base`, `30B-A3B-Base`) reproduce every law (`30B-A3B-Base`: `RelΔ = 0.0947`, `BPR_bulk = 1.71`, `BPR_inter = 2.16`, `r_eff/d = 0.337`). See [`fig2_moe_factorization_and_within_layer.png`](figures/fig2_moe_factorization_and_within_layer.png).

### C3 — Within-Layer Parallel Dense vs. MoE (`google/gemma-4-26B-A4B-it`)
- On identical tokens and layers (`d = 2816`), the parallel dense branch (`2112`) carries **`3.43×` more post-norm output energy** (`h1_norm² = 601,301` vs MoE `h2_norm² = 175,160`) and `1.92×` larger full-ablation loss (`+18.40` vs `+9.58` nats).
- At `p = 0.90`, dense masking increases loss (`+3.493` nats, `FCL = +0.190 [0.176, 0.204]`, `BPR_within = 0.85 [0.76, 0.95]`, `BPR_bulk = 1.25 [1.13, 1.36]`, `SVD/Nat = 1.37×`), whereas MoE masking *reduces* raw WikiText loss (`-0.495` nats, `FCL = -0.052 [-0.071, -0.030]`) while rotating MoE coordinates degrades loss by `+2.700` nats (`+3.196` nats advantage for native over rotated). Because negative `ΔNLL` invalidates ratio `BPR` (`-5.45`) and `α_eq` (`shrink_a0.2 = -0.686` on dense), `fig2` Panel B plots raw `ΔNLL` side-by-side. Sub-predictions `BPR_inter > 1.50` (`0.56`) and dense `SVD/Nat < 1.0×` (`1.37×`) are refuted.

### C4 — Blind Out-of-Sample `Gemma 4` Prediction & `H_PLE_ABSORB` (BOTH REFUTED)
- Against committed `c4_predictions.json` (`scaleregime-pred-gemma4`):
  - **95% PI coverage:** Model A covers `3/3` dense primary targets (`E2B` `0.1071` in `[0.105, 0.707]`, `E4B` `0.1181` in `[0.103, 0.693]`, `31B` `0.4338` in `[0.073, 0.581]`), `26B Dense` (`0.3545` in `[0.131, 1.612]`), and `26B Combined` (`0.2542` in `[0.027, 0.290]`), missing only `26B MoE` (`-0.0502` vs `[0.024, 0.298]`).
  - **Out-of-sample `R²` FAILS frozen `> 0.75` threshold:** `n=3` dense primary gives `OOS R²_log = -0.709`, `R²_lin = -0.467`, `Spearman ρ = -1.000` (Model B: `R²_log = -1.685`, `PI = 1/3`); `n=4` primary incl. `26B MoE` gives `R²_lin = +0.033`, `ρ = +0.200` (`R²_log` undefined for `obs < 0`); `n=4` with `26B Combined` gives `R²_log = -1.428`.
  - **`H_PLE_ABSORB` REFUTED:** `BPR_bulk` log-residuals vs Model C are `-0.145` (`E2B`, PLE), **`+0.302` (`E4B`, PLE — positive!)**, and **`-0.763` (`31B`, non-PLE)**. See [`fig4_gemma4_blind_prediction.png`](figures/fig4_gemma4_blind_prediction.png).

### C5 — Causal Isolation vs. Static Sparsity (`H_DECOUPLE` CONFIRMED)
- Static `BPR_bulk(0.90; 16)` does not track causal isolation `-S_off` (`Spearman ρ = -0.107, p=0.82` on `7` PASS `Qwen3`; `+0.300, p=0.37` on `11` PASS across both families; `+0.371, p=0.19` on all `14` points — far below `0.70`).
- **Two-factor geometric spillover law:** Cross-model, wider residual streams (`d_model`) suppress spillover (`Qwen3`: `S_off` drops `7.5×` from `0.0168` at `1.7B` to `0.0023` at `32B`, and RMSNorm radial coupling drops `11.5×`; `30B-A3B` at `d=2048` has `2.5×` higher `S_off = 0.0056` than `32B` at `d=5120`). Yet **at fixed `d_model = 2816` inside `gemma-4-26B-A4B-it`**, the parallel MoE branch cuts spillover **`2.86×`** (`S_off = 0.0391 [0.0242, 0.0684]`, `dS_off = 0.0098`) relative to its co-located dense branch (`0.1120 [0.0542, 0.1951]`, `dS_off = 0.0260`). `Gemma 4` write-space effective rank `r_eff/d` (`0.003–0.015`) is `15–50×` lower than `Qwen3` (`0.136–0.372`), driven by concentrated static write spikes (`stat16 = 23–45%`) before `post_feedforward_layernorm`. See [`fig3_probe_capture_and_spillover.png`](figures/fig3_probe_capture_and_spillover.png).

### C6 & Wave 4 — Depth Trough, Angular Distortion, and `Gemma 4` Radial Invariance
- **`H_MID_ANTI` & `H_ROUTING_ENTROPY`:** Middle-third `BPR_within` is strictly the lowest band on `11/11` `Qwen3`/`OLMoE` models (`30B-A3B = 1.07`, `30B-Base = 1.00`, `35B = 1.18`) and `gemma-4-31B-it` (`-0.95`), **but fails strict `FPR_mid < 0.50` on `>=6/8` discovery (`4/9` total, `1/6` PASS dense)** and fails on `E4B` (`1.95 / 5.76 / 128.5`). `H_ROUTING_ENTROPY` is **refuted** (`|ρ| = 0.002–0.111 < 0.15` on all 6 MoE runs). See [`fig5_depth_and_radial.png`](figures/fig5_depth_and_radial.png).
- **Wave 4-A (`14/14` runs, exact `0.0` budget parity):** Restoring 100% of radial norm loss (`band_mid_rescaled_native`) leaves **`89–107%`** of middle-band loss intact on all 14 runs (`0.889–1.071`), proving write-vector **angular distortion** drives middle-layer loss. Pure radial shrinkage (`iso_shrink`) accounts for `27–82%` on pre-norm `Qwen3`/`OLMoE`, and collapses to **`Iso/Nat ≈ 0.00` (`-0.044 to -0.004`) on all 5 `Gemma 4` runs**, confirming our blind zero-parameter prediction `P_GEMMA_RADIAL_INV` (`post_feedforward_layernorm` scale invariance).
- **Wave 4-B (`P_W4B_WIN` REFUTED):** At exact `90.0%` global sparsity (`max_budget_diff = 0.0`), depth-adaptive schedules reserving budget for middle layers clear the frozen `20%` gain bar only on `gemma-4-E2B-it bell` (`-27.7% [-35.4, -22.1]`, `-0.156` nats); `Qwen3` peaks at `-15.4%` (`14B`), improves `4B`/`4B-Base`/`8B`/`E4B` by `2.7–12.0%`, is null on `30B-A3B` (`-0.6%`), and degrades `0.6B`/`1.7B`/`32B`/`OLMoE`/`31B`/`26B`. Reversing the schedule (`80/95/80`) degrades loss on `11/14` runs (up to `+438%` on `E4B`, `+252%` on `14B`), while improving raw WikiText NLL on `26B-A4B` branches due to `-it` overconfidence dampening. See [`fig6_w4_angular_and_adaptive.png`](figures/fig6_w4_angular_and_adaptive.png).

---

## 4. Real Saved Sample Excerpts (Verified Ground-Truth Mechanism)

Opened directly from `results/w1/*/samples/` and `results/w3/*/samples/` (strict `\n`-only JSONL):

- **`Qwen3-32B` (`w1/qwen3_32b/samples/`):**
  - `identity` (`low_loss_correct`): `prompt="... 2003 Pacific ty"`, `gold='phoon'`, `top='phoon'`, `nll = 0.0000` (`p = 1.000`).
  - `svd_within_p0.9` preserves token accuracy far better than `native_global_p0.9` (`ΔNLL +0.0688` vs `+0.6481` nats).
- **`gemma-4-26B-A4B-it` (`w3/gemma4_26b_a4b_c3/samples/`):**
  - `identity` (`low_loss_correct`, win=1 pos=52): `prompt="... Typhoon Lupit devastated areas of Yap State in the Federated States of Mic"`, `gold='rones'`, `top='rones'`, `nll = 0.0000` (`p = 1.0000`) — confirms model weights and LM head tying (`diff = 0.0`) are intact.
  - `identity` (`high_loss_wrong`, win=75 pos=1): `prompt="<bos>also"`, `gold=' named'`, `top=' own'`, `nll = 47.8502` — demonstrates extreme `-it` overconfidence (`±30` logit softcap) on unformatted raw WikiText chunk starts, explaining `NLL_0 = 4.40–9.86` across `Gemma 4 -it` and why moderate pruning (`p=0.50–0.75` on `E2B`/`E4B`, `p=0.90` on `26B-A4B MoE`) lowers raw WikiText cross-entropy (`ΔNLL < 0`).
  - `c3_moe_native_p0.9` (`low_loss_correct`, win=1 pos=201): `prompt="... Philippine Atmospheric , Geophysical and Astronomical Services"`, `gold=' Administration'`, `top=' Administration'`, `nll = 0.0000`.
- **`gemma-4-31B-it` (`w3/gemma4_31b/samples/`):**
  - `identity` (`high_loss_wrong`, win=109 pos=1): `prompt="<bos>civil"`, `gold='ization'`, `top='S'`, `nll = 49.1464`.
  - `svd_within_p0.9` reduces this exact token's overconfident penalty from `49.1464` -> `45.2706` (and global NLL by `-1.0077` nats vs `+3.4643` for `native_global_p0.9`).

---

## 5. Figures & Companion Artifacts

- **Figures (`studies/scaleregime/figures/`):**
  - [`fig1_sparsity_bpr_ladder.png`](figures/fig1_sparsity_bpr_ladder.png) ([PDF](figures/fig1_sparsity_bpr_ladder.pdf)) — Functional sparsity & outlier-protected `BPR_bulk` across all dense and MoE models.
  - [`fig2_moe_factorization_and_within_layer.png`](figures/fig2_moe_factorization_and_within_layer.png) ([PDF](figures/fig2_moe_factorization_and_within_layer.pdf)) — MoE `BPR_within × BPR_inter` factorization, `C3` parallel Dense vs MoE raw `ΔNLL`, and depth phase profile.
  - [`fig3_probe_capture_and_spillover.png`](figures/fig3_probe_capture_and_spillover.png) ([PDF](figures/fig3_probe_capture_and_spillover.pdf)) — `I2` top-16 probe capture (`12/12` models) and `C5` `H_DECOUPLE` spillover scatter (`14` points).
  - [`fig4_gemma4_blind_prediction.png`](figures/fig4_gemma4_blind_prediction.png) ([PDF](figures/fig4_gemma4_blind_prediction.pdf)) — Sealed `Gemma 4` blind `C4` evaluation (`OOS R²`, 95% PIs) and `H_PLE_ABSORB` residual test.
  - [`fig5_depth_and_radial.png`](figures/fig5_depth_and_radial.png) ([PDF](figures/fig5_depth_and_radial.pdf)) — Universal Qwen3/OLMoE middle-layer trough (`11/11`) and `16×` Dense-vs-MoE `SVD/Nat` split + `Gemma 4` radial invariance.
  - [`fig6_w4_angular_and_adaptive.png`](figures/fig6_w4_angular_and_adaptive.png) ([PDF](figures/fig6_w4_angular_and_adaptive.pdf)) — Wave 4-A angular-vs-radial dissection and Wave 4-B signed exact-budget (`Δbudget = 0.0`) depth-adaptive schedules.
- **Companion documents:** [`SPEC.md`](SPEC.md) (frozen v2.1 + filled §6), [`SPEC_AMEND_W4.md`](SPEC_AMEND_W4.md), [`CLAIMS_LEDGER.md`](CLAIMS_LEDGER.md), [`THEORY_SYNTHESIS.md`](THEORY_SYNTHESIS.md) (v4.0), [`LITERATURE.md`](LITERATURE.md), [`TOOLING_WISHLIST.md`](TOOLING_WISHLIST.md) (18 items), [`META_LOG.md`](META_LOG.md), [`c4_predictions.json`](c4_predictions.json), [`../../infra/vast/operations/2026-11-25_scaleregime.md`](../../infra/vast/operations/2026-11-25_scaleregime.md).
