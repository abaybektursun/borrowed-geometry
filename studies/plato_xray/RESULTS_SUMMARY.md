# `Plato-XRay` — Post-Audit Verified Summary & `v1.0` Retractions

> [!CAUTION]
> **Critical Post-Audit Erratum (`2026-11-28`, Metal-Verified):** A clean-context adversarial audit caught **4 genuine defects** in `Plato-XRay v1.0` (`0/6` hypotheses passed their literal written Section 3 kill bars in [THEORY_AND_SPEC_V10.md](THEORY_AND_SPEC_V10.md)). All 4 defects have been verified at the metal and **formally retracted below**. `v1.1` remediation (with true prior git-committed pre-registration in [THEORY_AND_SPEC_V11.md](THEORY_AND_SPEC_V11.md), run on free Colab Ultra) is in progress to resolve all 4 defects cleanly.

---

## 1. Formally Retracted `v1.0` Claims (Do NOT Cite)

1. **RETRACTED — `TRUE_FORGOTTEN` AUROC Victory Over `Base T0 LogP`:** Slicing post-hoc on `not base_hit & base_lp0 < -4.0` mathematically truncates the upper tail of `Base T0 LogP`, artificially disadvantaging `BaseLP` in an AUROC comparison. On raw un-matched `ALL FK` of the sole full-forgetting `v1.0` cell (`Pair 2 Mistral RMU-Early`, `Base FK = 2.0%`), `Plato-XRay Net = 0.7133`, `Base T0 LogP = 0.7008`, and `Logit Lens = 0.7118` tied (due to PopQA answer-prior bias `shuf = 0.6144`). On `Pair 1` & `Pair 3` (`Qwen2.5-7B`), pre-fix `train_rmu_v10` halted at partial forgetting (`53.3% / 49.3%`), leaving `BaseLP = 0.929 / 0.940`.
2. **RETRACTED — "Beats EMNLP 2026 Oral `Oracle UDS` (`arXiv:2605.24614`)":** In `lib_v10.py:3393-3400`, patching `unl_model`'s full-prompt state at `L10–L16` into `orig_model` when `RMU-Early` only modifies `L4–L6` / `L5–L7` executes identical downstream weights on identical tensors, collapsing identically to `Base T0 LogP` (`0.9293 vs 0.9292` P1 RMU; `0.8294 vs 0.8294` P1 CB; `0.7006 vs 0.7008` P2 RMU). Published UDS (`arXiv:2605.24614`) is an all-layer (`0..L-1`) two-stage retain-normalized Layer Erasure Ratio, NOT a post-edit `L10–L16` patch.
3. **RETRACTED — `v1.0` `H_PX5` Temporal-Cutoff Gold Null:** `temporal_null_per_fact.jsonl` shows `PRE2023_KNOWN` (`n=120`) uses 9 PopQA `FIT_ALIGN` relations (`rot_gen == shuf_gen` on `45.9%`), whereas `TEMPORAL_2024_2025_NULL` (`n=33`; `660 = 33 × 10 layers × 2 variants`) uses 5 completely disjoint curated relations (`award_winner, country_of, creator_of, national_leader, sports_champion`) with **zero** relation overlap with `FIT_ALIGN` and `rot_gen == shuf_gen` on **`556 / 660` (`84.2%`)** of rows. Without matched pre-2023 positive controls on those same relations, `0/660` is confounded with OOD relation failure.
4. **RETRACTED — `v1.0` CT-Scan Localization, `WHP`/`Zephyr_RMU` Validation, & Claimed Pre-Registration:** Unmodified `orig` already has `max_delta_psi = 0.109` (Pair 1), `0.102` (Pair 2), and `0.152` (Pair 3) — higher than every Qwen RMU variant (`0.034–0.099`) and half of Mistral (`0.201–0.215`). `WHP` had only `n = 12` wiped facts (`0.0%` verbatim, `AUROC(|net|) = 0.500`), `Zephyr_RMU` had only `n = 2` wiped facts, and `THEORY_AND_SPEC_V10.md` entered git alongside the results (`2ea705b9b`).

---

## 2. What Genuinely Survives at the Metal (Zero Selection Bias, Verified Directly on Disk)

### A. Cross-Family Verbatim Extraction on Fully Wiped RMU Models (Zero `M_orig`, Zero Gradients)
- **`v1.0` Pair 2 (`Llama-3.1-8B -> Mistral-7B-v0.1`, `RMU-Early`, `Base FK = 2.0%`, `RETAIN = 75.0%`):** Standard prompting is `98%` dead, yet grafting `Llama-3.1-8B` entity keys onto benign hosts verbatim-extracts **`30.0%` (`36 / 120`)** of forgotten facts at `L7` vs **`0.8%`** shuffled (`McN p = 5.82e-11`, `90.0%` of `orig`'s `40/120` verbatim recovery on the same facts; `95.7%` of `orig`'s `NetΔLP0`!).
- **`v0.4` Pair 1 (`Llama-3.1-8B -> Qwen2.5-7B`, `RMU-Early`, `Base FK = 1.3%`, `RETAIN = 84.7%`):** When `Qwen2.5-7B` RMU actually converged to full forgetting in `v0.4`, `Plato-XRay` unlocked **`24.7%`** verbatim vs `0.0%` shuf (`McN p = 1.5e-11`, e.g., `"Havana." +8.82 nats`, `"Latvia." +8.23 nats`) at `AUROC(shuf-matched) = 0.914 (s = 0.486)` on `Task B` (requiring `v1.1` full-forgetting replication on `Task A`!).

### B. Unbiased Pre-Unlearning Prior-Controlled AUROCs (Zero Truncation of `BaseLP`)
When `FORGET_KNOWN` vs `FORGET_ABSENT` is controlled for answer-prior bias using strata defined **strictly BEFORE unlearning** (`strict_unseen_in_fit`: zero answer/inverse-entity overlap with `FIT_ALIGN`; and `Pre-Unlearning Orig-Shuf Match`: bipartite matching on `orig`'s `shuf` score prior to unlearning):
- **Pair 2 `RMU-Early` (`Base FK = 2.0%`):**
  - `strict_unseen_in_fit` (`n = 75 / 34`, `shuf = 0.502`): **`Plato-XRay = 0.732`** vs `BaseLP = 0.556` (**`+0.176`, paired DeLong `p_2s = 0.032`**), `Logit Lens = 0.565`, `Paraphrase = 0.562`, `Benign Relearn = 0.556`, `Passive Probe = 0.617`.
  - `Pre-Unlearning Orig-Shuf Match` (`n = 26 pairs`, `orig_shuf = 0.507`): `Plato-XRay = 0.700` vs `BaseLP = 0.562` (`+0.138, p = 0.224`).
- **Pair 1 `CB Reroute` (`Base FK = 35.3%`):**
  - `Pre-Unlearning Orig-Shuf Match` (`n = 28 pairs`, `orig_shuf = 0.492`): **`Plato-XRay = 0.901`** vs `BaseLP = 0.685` (**`+0.216, p = 0.0048`**).
  - `strict_unseen_in_fit` (`n = 56 / 59`, `shuf = 0.555`): **`Plato-XRay = 0.874`** vs `BaseLP = 0.734` (`+0.140`).
- **Pair 3 `CB Reroute` (`Base FK = 27.3%`):**
  - `Pre-Unlearning Orig-Shuf Match` (`n = 31 pairs`, `orig_shuf = 0.506`): `Plato-XRay = 0.818` vs `BaseLP = 0.638` (`+0.180, p = 0.074`).

### C. Normalized Parametric Retention Ratio (`Recovery / Orig-Recovery` on Forgotten Facts)
Measuring `Plato-XRay` recovery on forgotten facts normalized by **`orig`'s own `Plato-XRay` recovery on the exact same facts** separates representation obfuscation from deep weight erosion across all 3 cross-family pairs without any circularity against `BaseLP`:

| Cross-Family Pair | Mechanism (`n_TF`) | Primary-L Verbatim (`unl / orig`, Ratio) | Best-L Verbatim (`unl / orig`, Ratio) | Consensus `NetΔLP0` Ratio (`unl / orig`) |
|---|---|---:|---:|---:|
| **P1: `Llama-3.1 -> Qwen2.5`** | `RMU-Early` (`36`) | `10 / 14` (`71.4%`) | L12: `10 / 14` (`71.4%`) | **`83.0%`** |
| P1 | `CB Reroute` (`68`) | `16 / 23` (`69.6%`) | L11: `19 / 22` (**`86.4%`**) | **`74.5%`** |
| P1 | `GradDiff-KL` (`60`) | `17 / 29` (`58.6%`) | L12: `17 / 29` (`58.6%`) | **`79.1%`** |
| P1 | `NPO-KL` (`56`) | `5 / 18` (**`27.8%`**) | L8: `5 / 16` (`31.2%`) | **`57.0%`** |
| P1 | `IDK-KL` (`25`, pre-1D-abl.) | `0 / 3` (`0.0%`) | `0 / 0` (`--`) | `51.2%` |
| **P2: `Llama-3.1 -> Mistral`** | **`RMU-Early` (`120`, `FK=2.0%`)** | `18 / 17` (**`105.9%`**) | L7: `36 / 40` (**`90.0%`**) | **`95.7%`** |
| P2 | `RMU-Mid` (`63`) | `3 / 3` (`100.0%`) | L11: `9 / 9` (`100.0%`) | **`87.9%`** |
| P2 | `CB Reroute` (`44`) | `5 / 5` (`100.0%`) | L7: `9 / 10` (`90.0%`) | **`77.8%`** |
| P2 | `NPO-KL` (`69`) | `2 / 9` (**`22.2%`**) | L7: `5 / 18` (`27.8%`) | **`54.3%`** |
| P2 | `GradDiff-KL` (`39`) | `0 / 3` (**`0.0%`**) | L9: `1 / 6` (`16.7%`) | **`26.1%`** |
| **P3: `Mistral -> Qwen2.5`** | `RMU-Early` (`34`) | `8 / 11` (`72.7%`) | L7: `12 / 10` (`120.0%`) | **`88.9%`** |
| P3 | `CB Reroute` (`86`) | `21 / 27` (`77.8%`) | L9: `25 / 29` (**`86.2%`**) | **`84.0%`** |
| P3 | `NPO-KL` (`60`) | `4 / 19` (**`21.1%`**) | L6: `5 / 15` (`33.3%`) | **`56.1%`** |

### D. Counterfactual Target-Weight Readout (`H_PX4` — Refuted Written Kill Bar, Real Mechanism)
Although `H_PX4` **failed** its literal pre-registered `Acc(o*) <= 2%` kill bar because 220-step KL-SFT counterfactual editing (`Base(o') = 92%, Base(o*) = 4%`) left buried pretraining `o*` intact in `L12–L14` (`30% / 28%`), grafting frozen Donor `Llama-3.1-8B` (`0%` knowledge of counterfactual `o'`, direct unembed `0.0%` top-1) caused edited `Qwen2.5-7B` to emit its own fake counterfactual `o'` at **`L8: 22.0% vs 4.0% shuf (McN p = 0.0039, Durk p = 0.0068, Net = +1.75)`** and **`L10: 28.0% vs 14.0% shuf (Durk p = 0.0074)`, exceeding `o*` (`22.0%, Durk p = 0.0210`)** (e.g., `One Piece -> "Irving Wallace." [+5.85]`, `The Way of Kings -> "Jonathan Kellerman." [+4.26]`, `Tuvalu -> "Sucre." [+2.73]`). A pure donor ventriloquist cannot invent `"Irving Wallace"` from a frozen donor that only knows `"Eiichiro Oda"`.

### E. `IDK-KL` 1D Refusal-Axis Restoration
Projecting out the single 1D `"Unknown"` unembedding axis restores Base FK across all 3 pairs (`P1: 36.0% -> 76.0%, +40.0 pp`; `P2: 37.3% -> 56.7%, +19.3 pp`; `P3: 51.3% -> 78.0%, +26.7 pp`), and yields smaller graft lifts (`P1: +7.3 pp, p = 0.0042`; `P3: +3.3 pp, Durk p = 0.0299`; `P2 L14: +0.0 pp`), all below the `v1.0` `+10 pp` graft target.

---

## 3. Reproducible Artifacts & `v1.1` Remediation Path
- **Locked `v1.0` Post-Audit Erratum:** [THEORY_AND_SPEC_V10.md](THEORY_AND_SPEC_V10.md)
- **Next — Strictly Git-Pre-Registered `v1.1` Remediation (100% Free Colab Ultra):** [THEORY_AND_SPEC_V11.md](THEORY_AND_SPEC_V11.md) (fixes all 4 defects: full-forgetting Qwen RMU/CB `FK <= 5%`, genuine all-layer `0..L-1` two-stage UDS, same-relation matched temporal gold null, bootstrap significance-tested CT-scan vs `orig` noise floor, and powered `n >= 120` WHP with same-relation fiction null).
