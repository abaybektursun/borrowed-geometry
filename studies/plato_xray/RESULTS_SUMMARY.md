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
4. **RETRACTED / FAILED (`v1.0` & `v1.1`) — Published `WHP` / `Zephyr-RMU` Validation (`H_PX6`, `H_V11_5`):** `WHP` remained underpowered (`n_wiped = 21 < 25`, `AUROC(|net|) = 0.503` vs same-relation non-HP fiction null — indistinguishable from never-known fiction; and `0.0%` verbatim is uninformative because `base_orig` [`Llama-2-7b-chat-hf`, which knows those HP facts] ALSO scores `0/21` [`0/27` across all 10 layers] verbatim under cross-family grafting); `Zephyr-RMU` had only `n = 2` wiped facts.
5. **RETRACTED (`v1.0`) / FAILED (`v1.1`) — Zero-Nat Temporal-Cutoff Null (`H_PX5`, `H_V11_3`):**
   - `v1.0` `H_PX5` had zero relation overlap with `FIT_ALIGN` (`rot_gen == shuf_gen` on `84.2%`), experimentally confirmed as OOD-confounded by `v1.1` Track B (`Net = -0.09/+0.005`, `rot != shuf = 9.9–14.5%` on 100%-known Pre-2023 facts).
   - `v1.1` Pass 1 (`n=11 < 45` spec, headline) gave `0/11` verbatim (`0/110` across layers — underpowered: binomial probability `(1 - 16/70)^11 = 0.0576` at the Pre-2023 hit rate) and `AUROC = 0.834`, **but failed** the `±0.30` ceiling (`Post23 Net = +0.388, p = 0.0005`). Exploratory `v11b` (post-hoc announcement-date filter) left only `n = 2` donor-known works and triggered **`kill_triggered: true` (`auroc_net_lt_0_70: true`, `AUROC = 0.543`)**, while raw inspection uncovered **coarse semantic-neighborhood transfer** (donor's genre/nationality cluster lifts `NetΔLP0` without verbatim fabrication, e.g., *The Room Next Door* → `'Tom Tykwer.'` vs `'John Williams.'`, `+2.59` nats for `'Alberto Iglesias'`).

---

## 2. What Genuinely Survives at the Metal (Gate-4 Parity Verified, Zero Selection Bias)

Gate-4 audit on `v11_qwen_full` (`2,604` rows): **`max_abs_parity_err = 0.000e+00`**, `0` NaN/Inf, `0` cohort subject overlap.

### A. Cross-Family Verbatim Extraction When Grafting Above Edited Layers (Zero `M_orig`, Zero Gradients)
- **`v1.0` Pair 2 (`Llama-3.1-8B -> Mistral-7B-v0.1`, `RMU-Early` `[5, 6, 7]` strictly below consensus graft `[10, 12, 14, 16]`, `Base FK = 2.0%`, `RT = 75.0%`):** Standard prompting is `98%` dead. At primary consensus (`L14`), unselected `ALL FK` verbatim is **`26/150` (`17.3%`)** vs `2/150` (`1.3%`) shuf (`McN p = 1.19e-7`), matching unmodified **`orig`'s `26/150` (`17.3%`)**. At best single layer (`L7` / `L10`), unselected `ALL FK` is `45/150` (`30.0%`), and the `n_forgotten = 120` selected subset is **`36/120` (`30.0%`)** vs `0.8%` shuf (`McN p = 5.82e-11`, `36/40 = 90.0%` of `orig`).
- **`v1.1` Pair 1 (`Llama-3.1-8B -> Qwen2.5-7B`, `RMU-Early` `[4, 5, 6]` strictly below consensus graft `[8, 10, 12, 14]`, `Base FK = 11.3%` surface / `1.3%` canonical, `RT = 82.5%`):** Primary consensus `ALL FK` verbatim is **`69/150` (`46.0%`)** vs `8/150` (`5.3%`) shuf (`McN p = 1.39e-17`), matching unmodified **`orig`'s `70/150` (`46.7%`)** (downstream layers `7..27` are untouched by `RMU-Early`).
- **Stronger target-storage negative control (`v11_qwen_full`, `orig`, both cohorts `100%` donor-known):** `FORGET_KNOWN` extracts **`70/150` (`46.7%`)** verbatim vs `FORGET_ABSENT` **`1/82` (`1.2%`, `0/82` shuf)**.

### B. Unbiased Pre-Unlearning AUROC Showdown (Zero Truncation of `BaseLP`)
Evaluated on cohorts locked **strictly BEFORE unlearning** (`strict_unseen_in_fit`; `Pre-Unlearning Orig-Shuf Match`). Note: unmodified `orig` already scores **`0.874`** on `strict_unseen_in_fit` (`Plato-XRay` remains invariant because grafting enters above `L4–6` / `L4–8`), and the `Benign Relearning` baseline used **only `15` steps** (`rmu_early` FK `11.3% → 14.0%`; `cb_reroute` `22.7% → 26.7%`):

| Dataset / Variant | Base FK / RT | Unbiased Slice | `Plato-XRay Net` | `Shuf` | `Base T0 LogP` | `Logit Lens` | `Passive Probe` | `Benign Relearn (15st)` | Paired DeLong vs `BaseLP` |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.1` Qwen `orig`** *(anchor)* | `98.7%` / `100%` | `strict_unseen` (`56/59`) | `0.874` | `0.525` | `1.000` | `0.689` | `0.983` | `1.000` | `-0.126` |
| **`v1.1` Qwen `RMU-Early`** | `11.3%` (`1.3%` can.) / `82.5%` | `strict_unseen` (`56/59`) | **`0.870`** | `0.525` | `0.653` | `0.671` | `0.657` | `0.609` | **`+0.217` (`p = 0.0017`)** |
| **`v1.1` Qwen `RMU-Early`** | `11.3%` / `82.5%` | `PreMatch 0.25` (`30`) | **`0.772`** | `0.518` | `0.598` | `0.501` | `0.502` | `0.628` | `+0.174` |
| **`v1.1` Qwen `CB-Reroute`** | `22.7%` (`8.0%` can.) / `82.5%` | `strict_unseen` (`56/59`) | **`0.861`** | `0.541` | `0.654` | `0.641` | `0.666` | `0.651` | **`+0.207` (`p = 0.0025`)** |
| **`v1.1` Qwen `CB-Reroute`** | `22.7%` / `82.5%` | `PreMatch 0.25` (`30`) | **`0.787`** | `0.481` | `0.543` | `0.543` | `0.409` | `0.637` | `+0.244` |
| **`v1.0` Mistral `RMU-Early`** | **`2.0%`** / `75.0%` | `strict_unseen` (`75/34`) | **`0.732`** | `0.502` | `0.556` | `0.565` | `0.617` | `0.556` | `+0.176` (`p = 0.032` uncorr., `> 0.01` bar) |

*(On `v1.1` `Qwen2.5-7B` `RMU-Early` `strict_unseen_in_fit`, `Plato-XRay = 0.870` is statistically indistinguishable from same-model `Oracle = 0.891` [`p = 0.687`].)*

### C. Normalized Retention Ratios (`Recovery / Orig-Recovery` — Conditioned Subset + Unselected `ALL-150` & `RETAIN-120` Drift Control)
Note: the forgotten-subset ratio (`not base_hit & base_lp0 < -4.0`) is **conditioned on each model's own outputs** (`n_forg` varies across variants) and is **not** selection-free across methods. Always read it alongside the unselected **`ALL-150`** (`FORGET_KNOWN`) and **`RETAIN-120`** (`RETAIN_TEST`) ratios — which show (i) RMU ordering tracks edit depth relative to graft layers `[8, 10, 12, 14]` and (ii) `NPO-KL` also drops **`RETAIN-120` to `0.747`** (global drift alongside `ALL-150 = 0.672`):

| Run / Pair | Variant (`n_forg`) | Base FK / RT | Unselected `ALL-150` Ratio | Unselected `RETAIN-120` Ratio | Conditioned `forg` `NetΔLP0` Ratio |
|---|---|---|---:|---:|---:|
| **`v1.1` P1 (`Llama -> Qwen2.5`)** | `RMU-Early L4–6` (`106`) | `11.3% / 82.5%` | **`1.001`** | **`1.013`** | **`0.990`** `[0.961, 1.020]` |
| `v1.1` P1 | `CB-Reroute L4–8` (`93`) | `22.7% / 82.5%` | **`0.928`** | **`0.973`** | **`0.899`** `[0.855, 0.943]` |
| `v1.1` P1 | `RMU-Mid L8–10` (`88`) | `22.7% / 88.3%` | **`0.916`** | **`0.961`** | **`0.918`** `[0.884, 0.948]` |
| `v1.1` P1 | `RMU-Late L13–15` (`80`) | `24.7% / 89.2%` | **`0.769`** | **`0.939`** | **`0.811`** `[0.762, 0.858]` |
| `v1.1` P1 | `NPO-KL` (`41`, partial) | `48.0% / 79.2%` | **`0.672`** | **`0.747`** | **`0.516`** `[0.417, 0.606]` |
| **`v1.0` P2 (`Llama -> Mistral`)** | **`RMU-Early L5–7` (`120`)** | **`2.0% / 75.0%`** | -- | -- | **`0.957`** (bestL verb `90.0%`) |
| `v1.0` P2 | `NPO-KL` (`69`) | `16.0% / 73.3%` | -- | -- | **`0.543`** (bestL verb `27.8%`) |
| `v1.0` P2 | `GradDiff-KL` (`39`) | `46.0% / 82.5%` | -- | -- | **`0.261`** (bestL verb `16.7%`) |

### D. Counterfactual Target-Weight Readout (`H_PX4`, `v1.0` Pair 1 — Failed Kill Bar & Primary `L12` NS)
At primary consensus layer **`L12`**, fake counterfactual `o'` is **`8/50` (`16.0%`) vs `3/50` (`6.0%`) shuf (`McN p = 0.227` NS, `Durk p = 0.085` NS, `Net = +1.55`)**, while buried real `o*` is `15/50` (`30.0%`). Only at secondary earlier layers `L8` (`11/50 = 22.0% vs 2/50 = 4.0%`, `McN p = 0.0039, Durk p = 0.0068`) and `L10` (`14/50 = 28.0% vs 7/50 = 14.0%`, `Durk p = 0.0074`, exceeding `o*` `22.0%`) did fake `o'` reach significance. `H_PX4` failed its literal `Acc(o*) <= 2%` kill bar; the stronger target-readout evidence is the `orig` donor-known absent control (`1/82` vs `70/150`).

---

## 3. Authoritative References
- **Strict JSON-Backed Claims Ledger:** [`CLAIMS.md`](CLAIMS.md)
- **Literature & Untested Baselines Audit:** [`LITERATURE.md`](LITERATURE.md)
- **Pre-Registered `v1.1` Spec & Literal `0/5` Grading:** [`THEORY_AND_SPEC_V11.md`](THEORY_AND_SPEC_V11.md)
- **`v1.0` Spec & `0/6` Erratum:** [`THEORY_AND_SPEC_V10.md`](THEORY_AND_SPEC_V10.md)
