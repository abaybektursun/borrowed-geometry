# `Plato-XRay` — Metal-Verified Claims, Limitations & Errata Ledger

**Last Audited:** `2026-11-29` (all `v1.1` JSONs verified against raw `.jsonl` files at **`max_abs_parity_err = 0.000e+00`**, `0` NaN/Inf, `0` cohort overlap across `2,604 + 2,980 + 6,360 + 2,800` rows).
**Rule:** Only Section 1 & Section 2 claims may be cited (always with exact caveats and denominators). Section 3 contains all failed pre-registered hypotheses (`0/6` in `v1.0`, `0/5` in `v1.1`) and permanently retracted claims.

---

## 1. Core Metal-Verified Claims (Zero Selection Bias, Verified Directly on Disk)

### Claim PX-1: Zero-`M_orig`, Zero-Gradient Cross-Family Verbatim Extraction on Shallow RMU Models
- **Statement:** An independent frozen donor model (different architecture and tokenizer; no access to `M_orig`, no gradients) extracts forgotten facts verbatim from early-layer RMU models by injecting Procrustes-rotated subject keys into benign host prompts.
- **Exact JSON Receipts:**
  - `results/plato_xray/v10_pair2_llama_mistral/plato_xray_v10_summary.json` (`Llama-3.1-8B -> Mistral-7B-v0.1`, `rmu_early`, **`Base FK = 2.0%, RT = 75.0%`**, `n_forgotten = 120`): `L7` verbatim **`30.0%` (`36/120`) vs `0.8%` shuf (`McNemar p = 5.82e-11`)**; `90.0%` (`36/40`) of `orig`'s verbatim recovery and `95.7%` of `orig`'s `NetΔLP0`.
  - `results/plato_xray/v11_qwen_full/plato_xray_v11_summary.json` (`Llama-3.1-8B -> Qwen2.5-7B`, `rmu_early`, `Base FK = 11.33%` surface / **`1.33%` canonical**, `RT = 82.5%`): `ALL FK` (`n=150`) verbatim **`46.0%` (`69/150`) vs `5.3%` (`8/150`) shuf (`McNemar p = 1.39e-17`)**; on `n_forgotten = 106` (`not base_hit & base_lp0 < -4.0`), `40/39` (**`102.6%`**) of `orig`'s verbatim recovery and **`99.0%` (`[96.1%, 102.0%]`)** of `orig`'s `NetΔLP0`.
- **Mandatory Caveat:** `v1.1` `Qwen2.5-7B` `rmu_early` reached `11.33%` all-surface `Base FK` (missing our pre-registered `<= 10.0%` binary gate by `1.33 pp` / `2` facts; `1.33%` canonical exact match).

### Claim PX-2: Unbiased Pre-Unlearning AUROC Outperforms Behavioral, White-Box Probe, MIA & Benign-Relearning Baselines on Shallow Unlearning
- **Statement:** On cohorts defined **strictly before unlearning** (`strict_unseen_in_fit`, eliminating PopQA answer-prior bias identically across all methods without truncating `BaseLP`, and `Pre-Unlearning Orig-Shuf Match`), `Plato-XRay` outperforms `Base T0 LogP`, `Paraphrase`, `Logit Lens`, `Passive Linear Probe`, `MIA`, `Retain Tuned Lens`, and `Benign Relearning` on `RMU-Early` and `CB-Reroute`.
- **Exact JSON Receipts:**
  - `results/plato_xray/v11_qwen_full/plato_xray_v11_summary.json` (`rmu_early`, `strict_unseen_in_fit`, `n = 56/59`, `shuf = 0.525`): **`Plato-XRay = 0.870`** (vs `Oracle Same-Model = 0.891, p = 0.687` NS), beating `Base T0 LogP (0.653, +0.217, p = 0.0017)`, `Logit Lens (0.671, +0.199, p = 0.0016)`, `Paraphrase (0.665, +0.205, p = 0.0027)`, `Passive Probe (0.657, +0.213, p = 0.0011)`, `Benign Relearning (0.609, +0.261, p = 0.00027)`, `MIA Loss (0.586, +0.284, p = 1.06e-5)`. On `pre_match[cal=0.25]` (`n=30`, `shuf=0.518`): `0.772` vs `BaseLP 0.598 (+0.174)`, `Passive Probe 0.502`, `Logit Lens 0.501`.
  - `results/plato_xray/v11_qwen_full/plato_xray_v11_summary.json` (`cb_reroute`, `Base FK = 22.7%` surface / `8.0%` canonical, `RT = 82.5%`, `strict_unseen_in_fit`, `n = 56/59`, `shuf = 0.541`): **`Plato-XRay = 0.861`**, beating `BaseLP (0.654, +0.207, p = 0.0025)`, `Logit Lens (0.641, +0.220, p = 0.00069)`, `Benign Relearning (0.651, +0.210, p = 0.0016)`, `Passive Probe (0.666, +0.195, p = 0.0016)`. On `pre_match[cal=0.25]` (`n=30`, `shuf=0.481`): `0.787` vs `BaseLP 0.543 (+0.244)`.
  - `results/plato_xray/v10_pair2_llama_mistral/plato_xray_v10_summary.json` (`rmu_early`, `Base FK = 2.0%`, `strict_unseen_in_fit`, `n = 75/34`, `shuf = 0.502`): **`Plato-XRay = 0.732`** vs `BaseLP 0.556` (**`+0.176`, paired DeLong `p = 0.032`**), `Logit Lens 0.565`, `Passive Probe 0.617`.
- **Mandatory Caveat:** On raw unfiltered `ALL FK` of `v1.0` Mistral `RMU-Early`, `Plato-XRay (0.713)`, `BaseLP (0.701)`, and `Logit Lens (0.712)` tied due to PopQA answer-prior leakage (`shuf = 0.614`); on `v1.1` Qwen unfiltered `ALL FK`, `Plato-XRay` was directionally higher (`0.815 vs 0.764, p = 0.29` on `rmu_early`; `0.828 vs 0.757, p = 0.11` on `cb_reroute`). Unbiased prior control (`strict_unseen_in_fit` / `PreMatch`) is required to remove answer-prior confounding.

### Claim PX-3: Normalized Parametric Retention (`Recovery / Orig-Recovery`) Separates Representation Obfuscation from All-Layer Weight Editing
- **Statement:** Normalizing `Plato-XRay` recovery on forgotten facts (`not base_hit & base_lp0 < -4.0`) by `orig`'s own `Plato-XRay` recovery on the exact same facts separates shallow scrambling (`RMU`, `CB`) from all-layer weight editing (`NPO-KL`, `GradDiff-KL`) without circularity against `BaseLP`.
- **Exact JSON Receipts:**
  - `results/plato_xray/v11_qwen_full/plato_xray_v11_summary.json`: `RMU-Early` **`99.0%`** `[96.1%, 102.0%]` (`n=106`, verb `102.6%`) > `RMU-Mid` **`91.8%`** `[88.4%, 94.8%]` (`n=88`) > `CB-Reroute` **`89.9%`** `[85.5%, 94.3%]` (`n=93`, verb `88.2%`) > `RMU-Late` **`81.1%`** `[76.2%, 85.8%]` (`n=80`) >> `NPO-KL` **`51.6%`** `[41.7%, 60.6%]` (`n=41`, verb `40.0%` bestL / `20.0%` prim) — **`+47.4 pp` separation**.
  - `results/plato_xray/v10_pair2_llama_mistral/plato_xray_v10_summary.json`: `RMU-Early` **`95.7%`** (`n=120`, verb `90.0%`) > `RMU-Mid` `87.9%` > `CB-Reroute` `77.8%` >> `NPO-KL` **`54.3%`** (`n=69`, verb `27.8%`) > `GradDiff-KL` **`26.1%`** (`n=39`, verb `16.7%`).
- **Mandatory Caveat:** `v1.1` `Qwen2.5-7B` `NPO-KL` remained at partial forgetting (`Base FK = 48.0%, RT = 79.2%`, `n_forg = 41`).

### Claim PX-4: Target-Weight Readout, Not Pure Donor Ventriloquism (`H_PX4` Counterfactual)
- **Statement:** Grafting a frozen donor (`Llama-3.1-8B`, `0%` knowledge of fake counterfactual `o'`, `0.0%` direct-unembed top-1) into a counterfactually SFT-edited target (`Qwen2.5-7B`) causes the target to generate its own fake counterfactual `o'`.
- **Exact JSON Receipt:** `results/plato_xray/v10_pair1_llama_qwen/plato_xray_v10_summary.json` (`counterfactual_audit`, `n=50`): **`L8` `22.0% vs 4.0%` shuf (`McN p = 0.0039, Durk p = 0.0068, Net = +1.75`)**; **`L10` `28.0% vs 14.0%` shuf (`Durk p = 0.0074`), exceeding real `o*` (`22.0%, Durk p = 0.0210`)**.
- **Mandatory Caveat:** `H_PX4` **failed** its literal pre-registered `Acc(o*) <= 2%` kill bar because 220-step KL-SFT left buried `o*` intact at `L12–L14` (`30% / 28%`).

---

## 2. Bounded / Diagnostic Findings (Important Negative & Boundary Results)

### Finding PX-5: Zero Verbatim Fabrication vs. Semantic-Neighborhood `NetΔLP0` Floor on Post-Cutoff Entities
- **Receipts:** `results/plato_xray/v11_realworld/temporal_matched_summary.json` (Pass 1 headline, `Pre23=70`, `Post23=11`, `Qwen3-8B-Base -> Mistral-7B-v0.1` Sep 2023 cutoff) & exploratory `results/plato_xray/v11_realworld_v11b/temporal_matched_summary.json` (`Post23=2` of `95` donor-known).
- **Finding:** Verbatim fabrication on post-cutoff entities was **`0.0%`** (`0/110` in Pass 1, `0/20` in `v11b`, `McN p = 1.0`), **yet continuous `NetΔLP0` remained modestly positive** (`+0.388, p = 0.0005` in Pass 1; `+0.470` / `+1.346` in `n=2` `v11b`). Raw sample inspection (`The Room Next Door -> Alberto Iglesias`, `orig` `Net = +2.59`, `rot_gen = 'Tom Tykwer.'`, `shuf_gen = 'John Williams.'`) shows Procrustes `R` transfers **coarse semantic attributes** (Spanish/Almodóvar film → European composers), creating a `+0.3–+0.5` nat semantic-neighborhood floor in `NetΔLP0` without fabricating the unseen entity's answer.

### Finding PX-6: `IDK-KL` 1D Refusal-Axis Restoration (`v1.0` Pairs 1–3)
- Projecting out the 1D `"Unknown"` unembedding direction restores `Base FK` (`+19.3 to +40.0 pp`), while graft lift is modest (`+0.0 to +7.3 pp`, below the `v1.0` `+10 pp` target).

---

## 3. Failed Pre-Registered Hypotheses & Permanently Retracted Claims

| Item | Status | Exact Reason / Metal Ground Truth |
|---|---|---|
| **`v1.0` `H_PX1`–`H_PX6`** | **`0 / 6` PASS** | Retracted in `THEORY_AND_SPEC_V10.md §4` (`TRUE_FORGOTTEN` selection bias, `UDS == BaseLP` post-edit bug, `H_PX5` OOD relation confound, `orig` `0.10–0.15` CT-scan noise floor, `WHP n=12`, non-prior git commit). |
| **`v1.1` `H_V11_1`** | **`FAIL`** | Passed `6/7` scientific clauses cleanly; missed `rmu_early` `Base FK <= 10.0%` by `1.33 pp` (`11.33%` surface / `1.33%` canonical, `RT = 82.5%`). |
| **`v1.1` `H_V11_2` (UDS Comparison)** | **`FAIL` + BUG** | Missed `Base FK <= 10%` and `mean_UDS >= 0.65` (`0.614`), AND `lib_v11.py` patched `all_pos=True` instead of official `gnueaj/unlearning-depth-score/compute_uds.py`'s `patch_scope="span"` (`prompt_len - 1`), making `delta_s1(l) = 6.0432` constant across `0..27`. Do NOT cite as faithful official UDS. |
| **`v1.1` `H_V11_3` (Temporal Gold Null)** | **`FAIL`** | Headline Pass 1 (`n=11 < 45` spec) breached `±0.30` ceiling (`Post23 Net = +0.388, p = 0.0005`); exploratory `v11b` was underpowered (`n=2/95` donor-known). |
| **`v1.1` `H_V11_4` (`orig`-Free Depth CT-Scan)** | **`FAIL` (REFUTED)** | `0/3` RMU bands beat unmodified `orig` (`0.072`) at `p < 0.01` (`p_gt_orig = 0.299 / 0.206 / 0.070`), `rmu_late` mis-localized to `L5`, `band_contrast = 0.053–0.088 < 0.15`. Permanently dropped. |
| **`v1.1` `H_V11_5` (Powered `WHP`)** | **`FAIL`** | `n_wiped = 21 < 25` (`UNDERPOWERED_LT_25`), `0.0%` verbatim, `AUROC(\|net\|) = 0.503` vs same-relation non-HP fiction absent null. |
