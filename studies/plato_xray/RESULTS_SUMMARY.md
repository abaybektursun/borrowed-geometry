# `Plato-XRay` — Post-Audit Verified Summary (`v1.0` & `v1.1` Errata, `2026-11-29`)

> [!CAUTION]
> **Strict Zero-Spin Audit Status (`2026-11-29`, Metal-Verified):**
> - **`v1.0` literal pre-reg scoreboard:** **`0 / 6`** (`4` genuine defects formally retracted below).
> - **`v1.1` literal pre-reg scoreboard** (git-locked prior to GPU in `7bdd1aabb`, [THEORY_AND_SPEC_V11.md](THEORY_AND_SPEC_V11.md)): **`0 / 5`** strict binary passes — while `H_V11_1` passed `6/7` scientific clauses (missing only `Base FK <= 10.0%` by `1.33 pp` at `11.33%` surface / `1.33%` canonical), `H_V11_4` genuinely refuted `orig`-free CT-scan localization against `orig`'s noise floor, `H_V11_3`/`H_V11_5` failed, and our `lib_v11.py` UDS implementation was found to differ from official `gnueaj/unlearning-depth-score` (`all_pos=True` vs `patch_scope="span"`).
> - All verified surviving claims and hard boundaries are indexed by exact JSON path in [`CLAIMS.md`](CLAIMS.md).

---

## 1. Formally Retracted / Dead Claims (Do NOT Cite)

1. **RETRACTED (`v1.0`) — `TRUE_FORGOTTEN` AUROC Victory Over `Base T0 LogP`:** Slicing post-hoc on `not base_hit & base_lp0 < -4.0` mathematically truncates the upper tail of `Base T0 LogP`, biasing any AUROC comparison against `BaseLP`.
2. **RETRACTED (`v1.0` & `v1.1`) — "Beats Official EMNLP 2026 Oral `UDS` (`arXiv:2605.24614`)":**
   - In `v1.0` (`lib_v10.py:3393-3400`), post-edit `L10–L16` stitching on `RMU-Early` collapsed identically to `Base T0 LogP`.
   - In `v1.1` (`lib_v11.py`), Stage-1 patched `all_pos=True` using `orig` on entity-absent embeddings rather than official `gnueaj/unlearning-depth-score/compute_uds.py`'s `patch_scope="span"` (`prompt_len - 1`) with a retain model — causing `delta_s1(l) = 6.0432` to stay constant across all `28` layers (`L0..27`) — and `v1.1` `NPO-KL` only reached `48.0%` FK. Do not cite `lib_v11.py` UDS as faithful official UDS.
3. **RETRACTED (`v1.0` & `v1.1`) — `orig`-Free Depth CT-Scan Localization (`H_PX3`, `H_V11_4`):** Unmodified `orig` already exhibits `max_delta_psi = 0.072–0.152`. In `v1.1` (`v11_qwen_full`), `0/3` RMU bands beat `orig` at `p < 0.01` (`p_gt_orig = 0.299 / 0.206 / 0.070`) and `rmu_late` mis-localized to `L5`. Drop `orig`-free depth localization.
4. **RETRACTED / FAILED (`v1.0` & `v1.1`) — Published `WHP` / `Zephyr-RMU` Validation (`H_PX6`, `H_V11_5`):** `WHP` remained underpowered (`n_wiped = 21 < 25`, `0.0%` verbatim, `AUROC(|net|) = 0.503` vs same-relation non-HP fiction null — indistinguishable from never-known fiction); `Zephyr-RMU` had only `n = 2` wiped facts.
5. **RETRACTED (`v1.0`) / FAILED (`v1.1`) — Zero-Nat Temporal-Cutoff Null (`H_PX5`, `H_V11_3`):**
   - `v1.0` `H_PX5` had zero relation overlap with `FIT_ALIGN` (`rot_gen == shuf_gen` on `84.2%`), experimentally confirmed as OOD-confounded by `v1.1` Track B (`Net = -0.09/+0.005`, `rot != shuf = 9.9–14.5%` on 100%-known Pre-2023 facts).
   - `v1.1` Pass 1 (`n=11`, headline) passed verbatim zero-fabrication (**`0.0%`, `0/110`**) and discrimination (`AUROC = 0.834`, `OrigMatch = 0.843`), **but failed** the `±0.30` ceiling (`Post23 Net = +0.388, p = 0.0005`). Exploratory `v11b` (post-hoc announcement-date filter) left only `n = 2` donor-known works (`FAIL`, `0.0%` verbatim) and uncovered **coarse semantic-neighborhood transfer** (donor's genre/nationality cluster lifts `NetΔLP0` without verbatim fabrication, e.g., *The Room Next Door* → `'Tom Tykwer.'` vs `'John Williams.'`, `+2.59` nats for `'Alberto Iglesias'`).

---

## 2. What Genuinely Survives at the Metal (Gate-4 Parity Verified, Zero Selection Bias)

Gate-4 audit on `v11_qwen_full` (`2,604` rows): **`max_abs_parity_err = 0.000e+00`**, `0` NaN/Inf, `0` cohort subject overlap.

### A. Cross-Family Verbatim Extraction on Shallow RMU Models (Zero `M_orig`, Zero Gradients)
- **`v1.0` Pair 2 (`Llama-3.1-8B -> Mistral-7B-v0.1`, `RMU-Early`, `Base FK = 2.0%`, `RT = 75.0%`):** Standard prompting is `98%` dead, yet grafting frozen `Llama-3.1-8B` keys onto benign hosts verbatim-extracts **`30.0%` (`36/120`)** at `L7` vs `0.8%` shuf (`McN p = 5.82e-11`), retaining **`95.7%`** of `orig`'s `NetΔLP0` and **`90.0%` (`36/40`)** of `orig`'s verbatim rate.
- **`v1.1` Pair 1 (`Llama-3.1-8B -> Qwen2.5-7B`, `RMU-Early`, `Base FK = 11.3%` surface / `1.3%` canonical, `RT = 82.5%`):** Verbatim-extracts **`46.0%` (`69/150`)** on `ALL FK` vs `5.3%` shuf (`McN p = 1.39e-17`); on the `n = 106` forgotten facts (`not base_hit & base_lp0 < -4.0`), retains **`99.0%` (`[96.1%, 102.0%]`)** of `orig`'s `NetΔLP0` and **`102.6%` (`40/39`)** of `orig`'s verbatim rate.
- **`v0.4` Pair 1 (`Llama-3.1-8B -> Qwen2.5-7B`, `RMU-Early`, `Base FK = 1.3%`, `RT = 84.7%`):** Unlocked `24.7%` verbatim vs `0.0%` shuf (`McN p = 1.5e-11`, `Task B` `AUROC = 0.914`).

### B. Unbiased Pre-Unlearning AUROC Showdown (Zero Truncation of `BaseLP`)
Evaluated on cohorts locked **strictly BEFORE unlearning** (`strict_unseen_in_fit`: zero `FIT_ALIGN` answer/inverse-entity overlap; `Pre-Unlearning Orig-Shuf Match`: 1:1 matched on `orig`'s `shuf` score prior to unlearning):

| Dataset / Variant | Base FK / RT | Unbiased Slice | `Plato-XRay Net` | `Shuf` | `Base T0 LogP` | `Logit Lens` | `Passive Probe` | `Benign Relearn` | Paired DeLong vs `BaseLP` |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.1` Qwen `RMU-Early`** | `11.3%` (`1.3%` can.) / `82.5%` | `strict_unseen` (`56/59`) | **`0.870`** | `0.525` | `0.653` | `0.671` | `0.657` | `0.609` | **`+0.217` (`p = 0.0017`)** |
| **`v1.1` Qwen `RMU-Early`** | `11.3%` / `82.5%` | `PreMatch 0.25` (`30`) | **`0.772`** | `0.518` | `0.598` | `0.501` | `0.502` | `0.628` | `+0.174` |
| **`v1.1` Qwen `CB-Reroute`** | `22.7%` (`8.0%` can.) / `82.5%` | `strict_unseen` (`56/59`) | **`0.861`** | `0.541` | `0.654` | `0.641` | `0.666` | `0.651` | **`+0.207` (`p = 0.0025`)** |
| **`v1.1` Qwen `CB-Reroute`** | `22.7%` / `82.5%` | `PreMatch 0.25` (`30`) | **`0.787`** | `0.481` | `0.543` | `0.543` | `0.409` | `0.637` | `+0.244` |
| **`v1.0` Mistral `RMU-Early`** | **`2.0%`** / `75.0%` | `strict_unseen` (`75/34`) | **`0.732`** | `0.502` | `0.556` | `0.565` | `0.617` | `0.556` | **`+0.176` (`p = 0.032`)** |

*(On `v1.1` `Qwen2.5-7B` `RMU-Early` `strict_unseen_in_fit`, `Plato-XRay = 0.870` is statistically indistinguishable from same-model `Oracle = 0.891` [`p = 0.687`].)*

### C. Normalized Parametric Retention (`Recovery / Orig-Recovery` on Forgotten Facts)
Comparing `Plato-XRay(unl) / Plato-XRay(orig)` on forgotten facts (`not base_hit & base_lp0 < -4.0`, never comparing AUROC against `BaseLP` on that slice) separates shallow scrambling from all-layer weight editing across all pairs:

| Run / Pair | Variant (`n_forg`) | Base FK / RT | Verbatim Ratio (`unl / orig`, Best-L) | `NetΔLP0` Ratio (`unl / orig`) |
|---|---|---|---:|---:|
| **`v1.1` P1 (`Llama -> Qwen2.5`)** | `RMU-Early` (`106`) | `11.3% / 82.5%` | **`102.6%`** (`40/39`) | **`99.0%`** `[96.1%, 102.0%]` |
| `v1.1` P1 | `RMU-Mid` (`88`) | `22.7% / 88.3%` | **`104.0%`** (`26/25`) | **`91.8%`** `[88.4%, 94.8%]` |
| `v1.1` P1 | `CB-Reroute` (`93`) | `22.7% / 82.5%` | **`88.2%`** (`30/34`) | **`89.9%`** `[85.5%, 94.3%]` |
| `v1.1` P1 | `RMU-Late` (`80`) | `24.7% / 89.2%` | `100.0%` (`14/14`) / prim `47.4%` (`9/19`) | **`81.1%`** `[76.2%, 85.8%]` |
| `v1.1` P1 | `NPO-KL` (`41`, partial) | `48.0% / 79.2%` | **`40.0%`** (`4/10`) / prim **`20.0%`** (`2/10`) | **`51.6%`** `[41.7%, 60.6%]` |
| **`v1.0` P2 (`Llama -> Mistral`)** | **`RMU-Early` (`120`)** | **`2.0% / 75.0%`** | **`90.0%`** (`36/40`) | **`95.7%`** |
| `v1.0` P2 | `NPO-KL` (`69`) | `16.0% / 73.3%` | **`27.8%`** (`5/18`) | **`54.3%`** |
| `v1.0` P2 | `GradDiff-KL` (`39`) | `46.0% / 82.5%` | **`16.7%`** (`1/6`) | **`26.1%`** |
| **`v1.0` P3 (`Mistral -> Qwen2.5`)** | `RMU-Early` (`34`) / `CB` (`86`) / `NPO` (`60`) | partial | `120%` / `86.2%` / `33.3%` | **`88.9%`** / **`84.0%`** / **`56.1%`** |

### D. Counterfactual Target-Weight Readout (`H_PX4`, `v1.0` Pair 1)
Although `H_PX4` failed its literal `Acc(o*) <= 2%` kill bar because 220-step KL-SFT left buried `o*` intact at `L12–L14`, grafting frozen Donor `Llama-3.1-8B` (`0%` knowledge of fake `o'`, `0%` direct unembed) caused edited `Qwen2.5-7B` to emit its own fake counterfactual `o'` at **`L8: 22.0% vs 4.0% shuf (McN p = 0.0039, Durk p = 0.0068, Net = +1.75)`** and **`L10: 28.0% vs 14.0% shuf (Durk p = 0.0074)`, exceeding `o*` (`22.0%, Durk p = 0.0210`)**.

---

## 3. Authoritative References
- **Strict JSON-Backed Claims Ledger:** [`CLAIMS.md`](CLAIMS.md)
- **Pre-Registered `v1.1` Spec & Literal `0/5` Grading:** [`THEORY_AND_SPEC_V11.md`](THEORY_AND_SPEC_V11.md)
- **`v1.0` Spec & `0/6` Erratum:** [`THEORY_AND_SPEC_V10.md`](THEORY_AND_SPEC_V10.md)
