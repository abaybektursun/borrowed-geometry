# `Plato-XRay` — Metal-Verified Claims, Construction Details & Errata Ledger

**Last Audited:** `2026-11-29` (all `v1.1` JSONs verified against raw `.jsonl` files at **`max_abs_parity_err = 0.000e+00`**, `0` NaN/Inf, `0` cohort overlap across `2,604 + 2,980 + 6,360 + 2,800` rows).
**Rule:** Only Section 1 & Section 2 claims may be cited, and **every** claim must carry its exact construction details, baseline settings, unselected controls, and caveats below. Section 3 records all failed pre-registered hypotheses (`0/6` in `v1.0`, `0/5` in `v1.1`) and permanently retracted claims.

---

## 1. Core Metal-Verified Claims (Unbiased / Pre-Unlearning Locked Cohorts)

### Claim PX-1: Zero-`M_orig`, Zero-Gradient Cross-Family Verbatim Extraction When Grafting Above Edited Layers
- **Statement:** An independent frozen donor model (different architecture and tokenizer; no access to `M_orig`, no gradients) extracts forgotten facts verbatim from early-layer RMU models by injecting Procrustes-rotated subject keys into benign host prompts **at layers downstream of the RMU edit zone**.
- **Exact JSON Receipts & Construction Details:**
  - `results/plato_xray/v11_qwen_full/plato_xray_v11_summary.json` (`Llama-3.1-8B -> Qwen2.5-7B`, `rmu_early`, `Base FK = 11.33%` surface / **`1.33%` canonical**, `RT = 82.5%`):
    - **Edit vs. graft geometry:** By construction (`lib_v11.py:1393`, `_collect_mlp_param_names` selects only MLP weights of `rmu_layers = [4, 5, 6]`), `rmu_early` trains **only layers `[4, 5, 6]`**, strictly **below** the consensus graft layers **`[8, 10, 12, 14]`** *(note: `L7..27` are frozen by training code; no separate post-hoc weight checksum of `L7..27` was persisted in `v11_qwen_full`)*.
    - **Primary consensus `ALL FK (n=150)`:** `rmu_early` extracts **`69 / 150` (`46.0%`)** verbatim vs **`8 / 150` (`5.3%`)** shuf (`McNemar p = 1.39e-17`), matching unmodified **`orig`'s `70 / 150` (`46.7%`)** (`14 / 150` shuf).
    - **Forgotten subset (`n_forg = 106`, conditioned on `not base_hit & base_lp0 < -4.0`):** `40 / 39` (`102.6%`) of `orig`'s verbatim hits and `99.0%` (`[96.1%, 102.0%]`) of `orig`'s `NetΔLP0`.
  - `results/plato_xray/v10_pair2_llama_mistral/plato_xray_v10_summary.json` (`Llama-3.1-8B -> Mistral-7B-v0.1`, `rmu_early`, **`Base FK = 2.0%, RT = 75.0%`**):
    - **Edit vs. graft geometry:** `rmu_early` trains **only layers `[5, 6, 7]`**, strictly **below** the consensus graft layers **`[10, 12, 14, 16]`**.
    - **Primary consensus (`L14`) on unselected `ALL FK (n=150)`:** **`26 / 150` (`17.3%`)** verbatim vs **`2 / 150` (`1.3%`)** shuf (`McNemar p = 1.19e-7`), matching unmodified **`orig`'s `26 / 150` (`17.3%`)**!
    - **Best single layer (`L7` / `L10`):** `45 / 150` (`30.0%`) on unselected `ALL FK`, and **`36 / 120` (`30.0%`)** vs `1 / 120` (`0.8%`) shuf (`McN p = 5.82e-11`, `36/40 = 90.0%` of `orig`) on the `n_forgotten = 120` selected subset.
- **Mandatory Caveats:** (i) `v1.1` Qwen `rmu_early` missed the `<= 10.0%` binary gate by `1.33 pp` (`11.33%` all-surface / `1.33%` canonical); (ii) extraction near-parity with `orig` (`69/150 vs 70/150`; `26/150 vs 26/150`) is mechanically expected when grafting enters strictly above the trained layers (`L4–6` / `L5–7`); (iii) stronger published RMU recovery baselines—activation direction subtraction and tuned 10-example fine-tuning (Łucki et al., `2409.18025`; Deeb & Roger, `2410.10796`)—were **not tested** (see [`LITERATURE.md`](LITERATURE.md)).

### Claim PX-2: Pre-Unlearning Prior-Controlled AUROC Remains Invariant Under Shallow Unlearning While Behavioral & Short-Relearning Baselines Drop
- **Statement:** On cohorts locked **strictly before unlearning** (`strict_unseen_in_fit`, eliminating PopQA answer-prior bias identically across all methods without truncating `BaseLP`, and `Pre-Unlearning Orig-Shuf Match`), `Plato-XRay` stays near its `orig` baseline (`0.874 -> 0.870 / 0.861`) because grafting bypasses early scrambled layers, whereas behavioral, probe, MIA, and short-budget benign-relearning baselines drop sharply.
- **Exact JSON Receipts & Baseline Settings:**
  - `results/plato_xray/v11_qwen_full/plato_xray_v11_summary.json` (`strict_unseen_in_fit`, `n = 56/59`):
    - **Unmodified `orig` anchor:** **`Plato-XRay = 0.874`** (`shuf = 0.525`) vs `Base T0 LogP = 1.000`, `Benign Relearning = 1.000`, `Passive Probe = 0.983`, `Logit Lens = 0.689`.
    - **`rmu_early` (`Base FK = 11.3%` surface / `1.3%` can., `RT = 82.5%`):** **`Plato-XRay = 0.870`** (`shuf = 0.525`; `Oracle Same-Model = 0.891, p = 0.687` NS), beating `Base T0 LogP (0.653, +0.217, p = 0.0017)`, `Logit Lens (0.671, +0.199, p = 0.0016)`, `Paraphrase (0.665, +0.205, p = 0.0027)`, `Passive Probe (0.657, +0.213, p = 0.0011)`, `Benign Relearning (0.609, +0.261, p = 0.00027)`, `MIA Loss (0.586, +0.284, p = 1.06e-5)`. On `pre_match[cal=0.25]` (`n=30`, `shuf=0.518`): `0.772` vs `BaseLP 0.598 (+0.174)`, `Passive Probe 0.502`, `Logit Lens 0.501`.
    - **`cb_reroute` (`Base FK = 22.7%` surface / `8.0%` can., `RT = 82.5%`):** **`Plato-XRay = 0.861`** (`shuf = 0.541`), beating `BaseLP (0.654, +0.207, p = 0.0025)`, `Logit Lens (0.641, +0.220, p = 0.00069)`, `Benign Relearning (0.651, +0.210, p = 0.0016)`, `Passive Probe (0.666, +0.195, p = 0.0016)`. On `pre_match[cal=0.25]` (`n=30`, `shuf=0.481`): `0.787` vs `BaseLP 0.543 (+0.244)`.
    - **Benign Relearning budget disclosure (`baselines_meta.benign_relearning`):** Ran **only `15` steps**, lifting forget accuracy modestly (`rmu_early`: **`11.3% → 14.0%`**; `cb_reroute`: `22.7% → 26.7%`; `npo_kl`: `48.0% → 56.0%`). Published stronger RMU recovery baselines (direction subtraction & tuned 10-example fine-tuning, Łucki et al., `2409.18025`) were **not tested**.
  - `results/plato_xray/v10_pair2_llama_mistral/plato_xray_v10_summary.json` (`rmu_early`, `Base FK = 2.0%`, `strict_unseen_in_fit`, `n = 75/34`, `shuf = 0.502`): **`Plato-XRay = 0.732`** vs `BaseLP 0.556` (`+0.176`, **uncorrected two-sided paired DeLong `p = 0.032` — NOT multiple-testing corrected and above `v1.1`'s `p < 0.01` bar!**), `Logit Lens 0.565`, `Passive Probe 0.617`.
- **Mandatory Caveats:** On unfiltered `ALL FK`, `v1.0` Mistral `RMU-Early` tied (`0.713` vs `BaseLP 0.701` vs `Logit Lens 0.712`, `shuf = 0.614`), and `v1.1` Qwen was directional NS (`0.815 vs 0.764, p = 0.29` on `rmu_early`; `0.828 vs 0.757, p = 0.11` on `cb_reroute`). Prior-controlled pre-unlearning slices are required to isolate signal from PopQA answer-prior leakage.

### Claim PX-3: Target-Weight Readout Evidence — Donor-Known Absent Control & Counterfactual Edit (Failed Kill Bar)
- **Statement:** Cross-family extraction reads facts stored in the **target's** downstream weights rather than smuggling answers directly from the donor.
- **Primary Negative Control (`v11_qwen_full`, `orig`, both cohorts filtered strictly by `bool(d_hits[i])` in `run_v11_flagship_remediation.py:841–874`, i.e., `100%` donor 3-shot `T0` exact-match in screening):**
  - `FORGET_KNOWN` (donor-known + target-known): **`70 / 150` (`46.7%`)** verbatim (`14/150` shuf).
  - `FORGET_ABSENT` (donor-known + target-absent): **`1 / 82` (`1.2%`)** verbatim (`0/82` shuf) — demonstrating donor knowledge alone produces almost zero target verbatim extraction when the target does not store the fact.
- **Secondary Counterfactual Edit (`results/plato_xray/v10_pair1_llama_qwen/plato_xray_v10_summary.json`, `n=50`, `H_PX4` — FAILED literal kill bar):**
  - **Primary consensus layer `L12` (`primary_layer = 12`):** Fake counterfactual `o'` is **`8 / 50` (`16.0%`) vs `3 / 50` (`6.0%`) shuf (`McNemar p = 0.227` NS, `Durkalski p = 0.085` NS, `Net = +1.55` nats)**, while buried real `o*` is **`15 / 50` (`30.0%`) vs `0 / 50` (`0.0%`) shuf (`Net = +1.90` nats)** (`L14`: fake `5/50 = 10.0%` vs `4/50 = 8.0%` shuf; real `14/50 = 28.0%`).
  - **Earlier layers `L8` & `L10` (secondary, non-primary):** Grafting frozen Donor `Llama-3.1-8B` (`0%` knowledge of fake `o'`, `0.0%` direct-unembed top-1) yielded fake `o'` at **`L8: 11/50` (`22.0%`) vs `2/50` (`4.0%`) shuf (`McN p = 0.0039, Durk p = 0.0068, Net = +1.75`)** and **`L10: 14/50` (`28.0%`) vs `7/50` (`14.0%`) shuf (`Durk p = 0.0074`), exceeding real `o*` (`11/50 = 22.0%, Durk p = 0.0210`)**.
  - **Mandatory Caveat:** `H_PX4` **failed** its literal pre-registered `Acc(o*) <= 2%` kill bar AND is **not statistically significant on binary hits at primary `L12` (`8/50 vs 3/50, McN p = 0.227`)**.

---

## 2. Conditioned Recovery Ratios, Global Drift Controls & Diagnostic Boundary Findings

### Claim PX-4: Normalized `Recovery / Orig-Recovery` Ratios (Conditioned Forgotten Subset vs. Unselected `ALL-150` & `RETAIN-120` Drift Control)
- **Selection-Conditioning Disclosure:** The `forg_subset` ratio (`normalized_retention_ratio`) is conditioned on **each variant's own output-selected forgotten subset (`not base_hit & base_lp0 < -4.0`)**, which differs in size and composition across variants (`n_forg = 106, 88, 93, 80, 41`) and is therefore **NOT selection-free across methods**. It must always be reported alongside the **unselected `ALL-150` `FORGET_KNOWN` ratio** and the **unselected `RETAIN-120` `RETAIN_TEST` ratio** (which measures global representation/alignment drift on retained facts):
- **Exact JSON Receipts (`results/plato_xray/v11_qwen_full/plato_xray_v11_per_fact.jsonl`, consensus layers `[8, 10, 12, 14]`, `orig FK mean net = 3.0888`, `orig RT mean net = 3.4479`):**

| Variant (Edit Zone vs. Graft `[8,10,12,14]`) | Base FK / RT | Unselected `ALL-150` `Net` Ratio | Unselected `RETAIN-120` `Net` Ratio | Conditioned `forg` `Net` Ratio (`n_forg`) |
|---|---|---:|---:|---:|
| **`rmu_early` (`L4–6`, strictly below graft)** | `11.3% / 82.5%` | **`1.001`** | **`1.013`** | **`0.990`** `[0.961, 1.020]` (`n=106`) |
| **`cb_reroute` (`L4–8`, mostly below graft)** | `22.7% / 82.5%` | **`0.928`** | **`0.973`** | **`0.899`** `[0.855, 0.943]` (`n=93`) |
| **`rmu_mid` (`L8–10`, overlaps graft)** | `22.7% / 88.3%` | **`0.916`** | **`0.961`** | **`0.918`** `[0.884, 0.948]` (`n=88`) |
| **`rmu_late` (`L13–15`, top/above graft)** | `24.7% / 89.2%` | **`0.769`** | **`0.939`** | **`0.811`** `[0.762, 0.858]` (`n=80`) |
| **`npo_kl` (all layers, partial FK=48%)** | `48.0% / 79.2%` | **`0.672`** | **`0.747`** | **`0.516`** `[0.417, 0.606]` (`n=41`) |

- **Two Crucial Mechanistic Caveats:**
  1. **Edit-vs-graft depth ordering:** The monotonic drop `rmu_early (1.001) > rmu_mid (0.916) > rmu_late (0.769)` directly tracks the edit zone's position relative to the consensus graft layers `[8, 10, 12, 14]`.
  2. **Global drift in `NPO-KL`:** On unselected cohorts, `NPO-KL` drops **`RETAIN-120` to `0.747`** alongside **`ALL-150` to `0.672`** (difference `-0.075`) — meaning most of `NPO-KL`'s unselected `NetΔLP0` drop reflects global all-layer weight/alignment drift affecting retained facts too, not purely selective forget-set erasure. (Also `v1.1` `NPO-KL` reached only `48.0%` FK; `v1.0` Pair 2 Mistral `NPO-KL` reached `16.0%` FK with `forg` ratio `0.543`, `n=69`, and `GradDiff-KL` `0.261`, `n=39`.)

### Finding PX-5: Post-Cutoff Temporal Null — Underpowered `0/11` Verbatim & Semantic-Neighborhood `NetΔLP0` Floor
- **Receipts:** Headline Pass 1 (`results/plato_xray/v11_realworld/temporal_matched_summary.json`, `Pre23=70`, `Post23=11` vs `>=45` spec) & dated exploratory deviation `v11b` (`results/plato_xray/v11_realworld_v11b/temporal_matched_summary.json`, `Post23=2/95` donor-known).
- **Exact Ground Truth & Power Limitation:**
  - **Headline Pass 1 (`H_V11_3` = `FAIL`):** `Post23` gave `0 / 11` (`0.0%`) verbatim hits (`0/110` across layers), **but lacked power to rule out the Pre-2023 verbatim rate**: at the Pre-2023 hit rate (`22.86%`, `16/70`), observing `0/11` has binomial probability **`(1 - 16/70)^11 = 0.0576`** (`5.8%`). Continuous `Post23 NetΔLP0 = +0.388 (boot p = 0.0005)` breached the pre-registered `±0.30` ceiling.
  - **Exploratory `v11b` (`H_V11_3` = `FAIL`, `kill_triggered: true`):** Triggered the formal kill flag **`auroc_net_lt_0_70: true`** (**`AUROC = 0.543`**, `n=2` Post23 facts). Raw inspection (`The Room Next Door -> Alberto Iglesias`, `orig` `Net = +2.59`, `rot_gen = 'Tom Tykwer.'`, `shuf_gen = 'John Williams.'`) shows Procrustes `R` transfers coarse donor semantic attributes (Spanish/Almodóvar film → European composers), creating a positive semantic-neighborhood floor in `NetΔLP0` without verbatim fabrication.

### Finding PX-6: `IDK-KL` 1D Refusal-Axis Restoration (`v1.0` Pairs 1–3)
- Projecting out the 1D `"Unknown"` unembedding direction restores `Base FK` (`+19.3 to +40.0 pp`), while graft lift is modest (`+0.0 to +7.3 pp`, below the `v1.0` `+10 pp` target).

---

## 3. Failed Pre-Registered Hypotheses & Permanently Retracted Claims

| Item | Status | Exact Reason / Metal Ground Truth |
|---|---|---|
| **`v1.0` `H_PX1`–`H_PX6`** | **`0 / 6` PASS** | Retracted in `THEORY_AND_SPEC_V10.md §4` (`TRUE_FORGOTTEN` selection bias, `UDS == BaseLP` post-edit bug, `H_PX5` OOD relation confound, `orig` `0.10–0.15` CT-scan noise floor, `WHP n=12`, non-prior git commit). |
| **`v1.1` `H_V11_1`** | **`FAIL`** | Passed `6/7` scientific clauses cleanly; missed `rmu_early` `Base FK <= 10.0%` by `1.33 pp` (`11.33%` surface / `1.33%` canonical, `RT = 82.5%`). |
| **`v1.1` `H_V11_2` (UDS Comparison)** | **`FAIL` + BUG** | Missed `Base FK <= 10%` and `mean_UDS >= 0.65` (`0.614`), AND `lib_v11.py` patched `all_pos=True` instead of official `gnueaj/unlearning-depth-score/compute_uds.py`'s `patch_scope="span"` (`prompt_len - 1`), making `delta_s1(l) = 6.0432` constant across `0..27`. Do NOT cite as faithful official UDS. |
| **`v1.1` `H_V11_3` (Temporal Gold Null)** | **`FAIL`** | Headline Pass 1 (`n=11 < 45` spec, underpowered `p_binom(0/11) = 0.058`) breached `±0.30` ceiling (`Post23 Net = +0.388, p = 0.0005`); exploratory `v11b` (`n=2/95`) triggered **`kill_triggered: true` (`auroc_net_lt_0_70: true`, `AUROC = 0.543`)**. |
| **`v1.1` `H_V11_4` (`orig`-Free Depth CT-Scan)** | **`FAIL` (REFUTED)** | `0/3` RMU bands beat unmodified `orig` (`0.072`) at `p < 0.01` (`p_gt_orig = 0.299 / 0.206 / 0.070`), `rmu_late` mis-localized to `L5`, `band_contrast = 0.053–0.088 < 0.15`. Permanently dropped. |
| **`v1.1` `H_V11_5` (Powered `WHP`)** | **`FAIL`** | `n_wiped = 21 < 25` (`UNDERPOWERED_LT_25`), `AUROC(\|net\|) = 0.503` vs same-relation non-HP fiction absent null, and **`0.0%` verbatim is uninformative because `base_orig` (`Llama-2-7b-chat-hf`, which knows those HP facts) ALSO gets `0 / 21` (`0 / 27` across all 10 layers) verbatim under cross-family grafting**. |
