# QUORUM — pre-registration: how many directions does a stored capability actually need?

> **The measured quantity is the *necessary-rank* n\*** — the smallest removal rank at which an
> installed capability breaks. Every capability has one; the question this study answers is whether
> it is **small** (compact storage — the field's implicit prior) or **large** (redundant storage —
> what CLEAVE R5 found for one capability), whether that is **universal or capability-dependent**, and
> whether redundancy is **created during training** or **inherent to the representation**. The name is
> neutral: n\* is the quorum of directions the capability needs to survive.

## 0. Status & provenance

- **Type:** pre-registration (confirmatory where sealed; discovery where marked). **Not yet frozen.**
- **Freeze:** tags `quorum-freeze-<arm>-2026-07-17` at commit `<SHA-at-freeze>` + UTC; spec sha256 recorded at freeze.
- **Parents (verdicts, not numbers — recompute all baselines):**
  - `2026-07-17_cleave_result.md` — R4 (task gradient 26.2× in energy at r=20), R5 (delete 679-dim/54%-gradient subspace, retention 1.00/1.14/0.89), R1 (low-rank `U_sus` non-reproducible), R2 (Q⊥energy).
  - `2026-07-12_carry_result.md` — R2 (write energy in the 679-dim stiff band = 0.352 ≈ 0.332 chance; stiff projection function-heavy 12/12); the 24 banked PG1 ΔW.
  - `2026-07-12_specter_result.md` — the sealed two-regime law (Δρ=+0.649); R11 (U_wr stiffness q̄=0.80 vs Haar); **open-question #5** (why fine-tuning "writes into stiff directions"), which Arm 0 closes.
  - `2026-07-16_stencil_result.md` — adapting *into* Q reaches lower competence than energy/random.
  - `2026-07-14_ration_result.md` — Q⊥energy on PG1.
- **Baseline discipline.** Every baseline recomputed from its artifact at analysis time; base ppl anchor **22.42583** (invcore-FUNC reference, digit-exact); no number quoted from prose or memory. Cross-lineage firewall: PG1 numbers only; PG2 results (Goodfire tension, §3 Arm 3) enter as *verdicts*, never as thresholds.

## 1. Mission tie-in, question, competing hypotheses

**Mission tie-in.** The program's spine is *search concentration ≠ storage locus*: the gradient/update/deletion-difference concentrates geometrically (CLEAVE R4, CARRY R2, SPECTER R11) while the functional dependency does not (CLEAVE R5, LATABLATE, W14 H_distributed). This has been asserted as a through-line but never measured as one object. QUORUM measures it: the gap between where the search concentrates (search-rank) and where the capability is actually stored (necessary-rank n\*). This is the *what fine-tuning preserves* question at its sharpest, and it adjudicates whether the closed subspace-surgery leg is closed by a **law** (redundancy universal) or only for **some capabilities** (redundancy capability-dependent — in which case the open question is *which*).

**The decision.** If storage is universally redundant (n\* ≫ search-rank for every capability), no subspace method — install, protect, or remove — can ever work, and the practical leg is closed at the level of a theorem. If n\* is capability-dependent (some compact, some redundant), subspace methods work *for the compact ones*, and the next program is to predict membership. These lead to opposite next programs, so the experiment is worth running.

**Competing hypotheses** (opposite predictions on the primary readout, the necessary-rank gap Δn\* = n\*(random) − n\*(energy)):

| id | hypothesis | prediction |
|---|---|---|
| **H_compact** | capabilities live in the directions the search used; storage follows search | Δn\* large & positive; n\*(energy) ≈ search-rank (~20), ≪ n\*(random) |
| **H_redundant** | storage is diffuse; no moderate-rank subspace is necessary | Δn\* ≈ 0; n\*(energy) ≈ n\*(random) ≈ near d; both far above search-rank |
| **H_capability-dependent** | n\* is bimodal across capabilities | Δn\* spectrum has two modes; membership predicted by a capability property (Arm 3) |
| **H_trajectory** (Arm 2) | redundancy is *made* by many optimizer steps + decay | n\* large for full-FT, small for a single gradient step and a rank-r adapter |
| **H_representation** (Arm 2) | redundancy is inherent to the code | n\* large even for a rank-r adapter (n\* ≫ r) |

**Falsification table** (each hypothesis, the observation that kills it):

| hypothesis | killed by |
|---|---|
| H_compact | any learning capability with n\*(energy) ≫ search-rank and Δn\* ≈ 0 (CLEAVE R5 already dents this) |
| H_redundant | any learning capability with n\*(energy) ≪ n\*(random) (a positive Δn\* that clears the null band) |
| H_capability-dependent | Δn\* unimodal (collapses to H_compact or H_redundant); or no predictor separates the modes at FDR |
| H_trajectory | a rank-r adapter with n\* ≫ r (redundancy without a long trajectory) |
| H_representation | a rank-r adapter with n\* ≈ r (redundancy only appears for full-FT) |

**Hypothesis-to-kill discipline.** The elegant unifying claim is H_redundant-universal ("the whole subspace-surgery class is closed by a law"). It is *labeled a hypothesis-to-kill*, and its killer — one learning capability with a large positive Δn\* — is named above and given a positive control (§5) that guarantees the instrument *can* fire it.

## 2. Estimand (ICH E9) + instrument identity

**Primary estimand.** The **necessary-rank gap** for a capability c:
- **Δn\*(c) = n\*_random(c) − n\*_energy(c)**, where **n\*_basis(c)** = the smallest removal rank r on the frozen ladder at which task-gain retention `R(r) = gain_off(r) / gain_full` first falls below the frozen break threshold **ρ_break**, with removal applied to the top-r subspace of `basis` at every certified layer.
- **Population:** capabilities that learn — CARRY's scoring fine-tunes (gain ≥ `MIN_GAIN_FULL`), plus the injected/adapter capabilities of Arms 2–3 (which learn by construction).
- **Contrast:** energy-basis removal vs random-basis removal, matched rank, paired by capability.
- **Variable:** retention `R(r)` (unit-free ratio of the swap-shell task-gain).
- **Intercurrent events:** (a) a capability that never clears `MIN_GAIN_FULL` is excluded (retention undefined) and reported; (b) a capability whose retention never crosses ρ_break by r=d is **right-censored** at n\*=d (recorded as censored, not dropped — §6 ceiling rule); (c) non-monotone retention curves are handled by the frozen first-crossing rule with an isotonic pre-smoothing whose knots are frozen on discovery.
- **Summary:** median Δn\* over the confirmation capabilities + paired bootstrap 95% CI; BH-FDR across the per-capability tests.

**Secondary estimands.** (i) **redundancy ratio** ρ_red(c) = n\*_energy(c) / search-rank(c); (ii) Arm-2 **trajectory index** = n\*(full-FT) − n\*(rank-r adapter) for a matched capability; (iii) Arm-0 **write-basis contrast** = ‖ΔW‖²-fraction(Σ, r) − ‖ΔW‖²-fraction(Q, r) at matched rank.

**Instrument identity.**
- **Removal + install:** the CLEAVE PROTECT swap-shell — `_cleave_shared.install_natural` / `alpha_sweep` (`cleave_protect.py`) built on `comwrite_surgery.build_decoder` (install a projected update into the frozen PG1 LM) — **extended** with a **rank sweep** on a fixed basis (NEW: `rank_sweep`, §13 ledger), because the certified support is rank-dependent only for Q; on the Σ basis a rank sweep is well-defined (R1 exemption).
- **Bases:** `cleave_core.off_bases(banks, policy, rank)` for policy ∈ {energy, random, susceptibility, susceptibility_shuffle}; energy = Σₓ covariance eigenbasis (reproducible), susceptibility = Q eigenbasis (R1-caveated, secondary only).
- **Census (Arm 0):** `cleave_core.mechanism_census(M, layer_bank, rank, mtype)` on each of the 24 banked ΔW onto energy + susceptibility + random vs the Haar floor r/d.
- **Readout:** `_cleave_shared` swap-shell task-gain (`eval_pg1` / `subject_accuracy`) + the multimodal collateral battery (VQAv2, COCO-CIDEr), eager attention, gated on base ppl 22.42583.
- **Alignment key:** per capability c = (source-fine-tune slug ∣ seed); the paired contrast is over identical c.

## 3. Design — the Minimum Decisive Experiment + arms

**MDE.** *For a bank of capabilities that learn, sweep removal of the top-r energy subspace (and a matched random subspace) from the installed update, find n\* for each, and read the gap Δn\* = n\*_random − n\*_energy.* One capability (CLEAVE R5) already suggests n\*_energy > 679 ≫ search-rank 20; the MDE is the **spectrum across a bank**, with the random control turning "the task survives removal" into "the task survives removal *no better than removing random directions*" (= redundant) vs "energy-removal breaks it far earlier than random" (= compact). Everything else corroborates.

**Arm 0 — seam-seal + instrument validation (CPU, ~free; runs first).** Census the 24 banked ΔW onto Σ and Q at matched rank r ∈ {20, 50, 350, 679} vs Haar. Predicts write-energy-in-Σ > 0.352 (the CARRY stiff-band number) > floor. Closes SPECTER open-Q #5 (the write is variance-located with only a modest curvature tilt) and validates that the two bases discriminate before the GPU spend. Gate-0 preflight: reproduce CARRY's stiff energy fraction 0.352 bit-for-bit from the banked ΔW.

**Arm 1 — the necessary-rank spectrum (the MDE, GPU).** Rank ladder to d on energy/random/susceptibility bases; per-capability retention curves R(r); n\* per basis; Δn\* estimand. Discovery freezes ρ_break and the ladder; confirmation is sealed.

**Arm 2 — create-vs-inherent discriminator (GPU).** For a matched capability, measure n\* for (a) a full fine-tune, (b) a single large gradient step (rank-≤batch update), (c) a deliberately trained rank-r adapter. n\* ≫ r for the *adapter* ⇒ redundancy is a property of the representation, not the trajectory. This is the mechanism leg.

**Arm 3 — compact-vs-redundant map + the external tension (analysis, CPU).** Correlate n\*_energy across capabilities with candidate predictors: the capability's own gradient concentration (CLEAVE R4 census), its curvature footprint (CARRY stiff fraction), its ‖ΔW‖. Report which, if any, predicts n\* at FDR. Fold the Goodfire parameter-decomposition compact-removal claim as a *verdict-level* comparison (firewall): if n\* is capability-dependent, their compact-removal and CLEAVE R5's redundancy are both right on different capabilities, and Arm 3 says what separates them. No PG2 number is imported as a threshold.

## 4. Data

- **Capability bank.** CARRY's frozen roster of 24 PG1 fine-tunes (`carry_scope` roster; slugs + base_sha recorded), restricted to the **12 that score** (measurable swap-shell gain) — this is the load-bearing pre-mortem fix (CLEAVE R3: fresh MMLU-subject fine-tunes barely learn; do not rebuild the capability set from them). Arms 2–3 add: 1 injected rank-1 steering capability (positive control), and ≥3 trained rank-r adapters (r ∈ {8, 64}) on tasks PG1 learns.
- **Discovery/confirmation split.** Capabilities partitioned 4/8 (discovery/confirm) by a frozen hash of the slug; ρ_break, the rank ladder, and the isotonic knots are frozen on discovery only; the 8 confirmation capabilities are sealed.
- **Manifest.** Each ΔW bank entry: slug, content-hash, ‖ΔW‖², layer/matrix shapes; Σ and Q banks: content-hash + `k_stiff` + materialization fidelity (< 1e-8, per `carry_scope`). Forward parity: eager attention for every readout; base-ppl gate on every load.
- **Contamination.** The Σ/Q bases are base-model objects (no capability leakage); random seeds logged.

## 5. Controls (each gates a specific claim)

- **Positive control (the instrument can see compactness).** A rank-1 steering capability injected into the update — its necessary-rank *must* be small (n\* ≈ 1–2). If n\* is large, the instrument cannot resolve compact storage → **VOID** the whole necessary-rank readout (do not report a "redundant" verdict from an instrument that can't see compact). This is the ceiling that makes H_redundant falsifiable.
- **Null (random basis).** Removing top-r random directions at matched rank; n\*_random is the reference. CLEAVE R4 showed random-basis energy-capture tracks the Haar floor to three decimals — the null is calibrated. Δn\* is measured against it.
- **Shuffle (structure is load-bearing).** Entry-shuffled energy basis → n\* must collapse to n\*_random. If shuffled ≠ random, the "energy basis" carries lattice artifact, not variance structure.
- **Width/seed.** n\* stability across ≥2 seeds per capability; retention SE from the eval half (SE(gain) ≲ 0.022) propagated into n\* via the `MIN_GAIN_FULL` screen.

## 6. Metrics + frozen decision rules

- **ρ_break** — frozen on discovery as the retention at the knee of the **random**-basis retention curve (the basis-agnostic reference), not a round number; recorded with its bootstrap band.
- **n\*_basis(c)** = first r with isotonic-smoothed R(r) < ρ_break; **right-censored to d** if no crossing (ceiling — never silently "n\* = max ladder").
- **Primary adjudication** (confirmation, applied once):
  - **H_compact** if median Δn\* > 0 with CI-lo > the frozen null band **and** the positive control fired (n\*_pos small).
  - **H_redundant** if the paired Δn\* CI brackets 0 **and** n\*_energy median ≫ search-rank **and** the positive control fired (so a null is "diffuse," not "blind instrument").
  - **H_capability-dependent** if the per-capability Δn\* is bimodal (dip test p < 0.05) with ≥2 compact and ≥2 redundant members at FDR.
  - **VOID** if the positive control fails (n\*_pos not small) or no confirmation capability clears `MIN_GAIN_FULL`.
- **One-sided-threshold guard.** Every n\* has an explicit ceiling (d, right-censored) and floor (1); every gap has a signed CI with a VOID branch; the positive control is the ceiling that prevents "everything looks redundant" from an under-resolving instrument. A known event (the injected rank-1 capability) is replayed through the pipeline in the dry-run (§13) and must yield n\* ≈ 1.

## 7. Statistical analysis plan

- Paired bootstrap (10k) on Δn\* over confirmation capabilities; per-capability n\* CIs from the seed×eval-half resampling.
- BH-FDR at q=0.10 across the per-capability Δn\* tests and across the Arm-3 predictor correlations.
- Right-censoring handled with a censored median (Kaplan–Meier-style) for the n\* summaries; report the censoring rate.
- Discovery values are winner's-curse-biased generators; the headline is the confirmation median.

## 8. Threats to validity

| threat | effect | mitigation |
|---|---|---|
| R1 (low-rank Q non-reproducible) | a Q-basis rank sweep reads an arbitrary slice | **primary on the Σ (energy) basis** (R1-exempt); Q reported secondary/caveated only |
| removal destroys general capacity, not the capability | n\* reflects lobotomy, not storage | the **random control**: Δn\* isolates capability-specific storage above generic capacity loss |
| PG1-MMLU barely learns (CLEAVE R3) | few learners → no power | capability bank = CARRY's **12 scoring** fine-tunes + adapters that learn by construction |
| retention is a ratio with a noisy denominator | n\* is noise for low-gain cells | `MIN_GAIN_FULL` screen (≳3.6σ); excluded cells reported |
| removing top-r energy also removes high-variance *inputs* | conflates read-path with storage | the ablation-site confound (`reference_ablation_site_confound`): removal is applied to the **update** (write), installed via the swap-shell, not to the stream — matches CLEAVE's licensed readout |
| positive control not actually compact | VOID trigger mis-fires | inject a *known* rank-1 direction with a measured large gain; its compactness is analytic |
| single model (PG1) | external validity | scope stated; PG2 enters as verdict only (firewall); real multimodal adaptation named as successor |

`value ± stat ± syst` reported; the syst term carries the censoring rate and the Σ-harvest-once shared-noise (per CLEAVE caveat).

## 9. Blind protocol + execution runbook (strict order)

1. **Gate-0 (CPU, `carry_scope`-class):** load 24 banked ΔW + Σ/Q banks; reproduce CARRY stiff fraction 0.352 (preflight); run Arm-0 census; **assert the two bases discriminate** (Σ-fraction ≠ Q-fraction ≠ floor) before any GPU spend.
2. **Preflight (GPU):** swap-shell reproduces a banked CARRY donor cell at delta 0.0 bit-for-bit; base ppl = 22.42583.
3. **Controls:** positive (rank-1 injection → n\* small), shuffle (→ n\*_random), null (random ladder) — on discovery capabilities.
4. **Discovery rank-sweep:** full ladder to d on energy/random/susceptibility; freeze ρ_break, the ladder, isotonic knots; validate the positive control fired. **Freeze commit + tag.**
5. **Confirm (sealed):** the 8 confirmation capabilities at the frozen rules → Δn\* → adjudicate once.
6. **Arm 2 / Arm 3** after the primary lands (corroboration; do not gate the primary).
7. **Unblind once**; fill the §11 grid 1:1.

**Autonomous-execution contract.** Every fork is pre-resolved: the VOID branch (positive control / no-learner), the censoring rule, the R1 fallback to Σ, the capability-bank source. Blocked GPU pool → the CPU Arm-0 + Arm-3 still complete and are reported. No mid-run human decision.

## 10. Artifacts & figures

- **Artifacts:** per-capability per-basis retention-vs-rank tables (parquet); `metrics.json` (every number the figures cite); `controls.json`; the Σ/Q/random bases (content-hashed); per-stage `gpu_seconds`; an artifact registry mapping every figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag.
- **Figures (complete-sweep mandate — `feedback_complete_sweep_visualization`):**
  - F1 **the full retention-vs-rank sweep**: every capability, all three bases (energy/random/susceptibility) + the Haar floor + CI bands + ρ_break line + the search-rank marker — the whole ladder, not just n\*.
  - F2 the **n\* spectrum** (per capability, per basis) with censoring flags.
  - F3 the **Δn\* forest** (paired, per capability, confirmation) with the null band.
  - F4 the **Arm-0 seam-seal** head-to-head bar (write energy in Σ vs Q vs floor at each rank) — the SPECTER-#5 closer.
  - F5 Arm-2 trajectory (n\* for full-FT vs single-step vs rank-r adapter).
  - F6 Arm-3 predictor scatter (n\* vs gradient-concentration / curvature-footprint / ‖ΔW‖).
  - Every panel: null overlaid, plain-language title, provenance footer (run id · SHA · input hash · tag), colourblind-safe, PNG+PDF.

## 11. Pre-registered prediction grid (filled at unblinding)

| # | prediction (credence) | outcome |
|---|---|---|
| P1 | Arm-0: write energy in Σ > Q (0.352) > floor at r=20 (high) | |
| P2 | positive control n\* ≤ 2 (high — analytic) | |
| P3 | shuffle n\* ≈ random n\* (high) | |
| P4 | **primary: median Δn\* CI brackets 0 (H_redundant), n\*_energy ≫ 20** (med — favourite, hypothesis-to-kill) | |
| P5 | at least one capability with large positive Δn\* (H_capability-dependent live) (med-low) | |
| P6 | Arm-2: rank-r adapter n\* ≫ r (H_representation) (med) | |
| P7 | Arm-3: ≥1 predictor separates n\* at FDR (low-med) | |
| P8 | ≥1 parent claim re-scoped or an open-Q closed (med — Arm 0 closes SPECTER #5) | |

## 12. Compute budget + references

- **Arm 0 / Arm 3:** CPU (r7i, `--no-weights`), minutes — banked-tensor linear algebra.
- **Arm 1 (MDE):** GPU (p5.4xlarge H100 first, g6e.8xlarge L40S fallback) — per capability: 1 full-FT train + a rank-ladder of installs × 3 bases × ≥2 seeds; the install sweep is forward-only. Estimate on the order of the CLEAVE PROTECT spend; ephemeral, self-terminating, zero-idle.
- **Arm 2:** GPU, +3 adapters × the ladder.
- **Curiosity slice (protected):** Arm 3's predictor search and the compact-vs-redundant map run in full regardless of the primary's landing.
- **References:** parents in §0; the Goodfire parameter-decomposition removal work enters Arm 3 at verdict level (cite-verify at claim level before it enters any doc).

## 13. Instrument & code provenance (reuse ledger + dry-run gate)

**REUSED (verified against the `science/cleave` tree at authoring; re-verify at freeze):**

| surface | file:loc | role |
|---|---|---|
| `mechanism_census(M, layer_bank, rank, mtype)` | `infra/pg/cleave_core.py:442` | Arm-0 census of ΔW onto energy/sus/random vs floor |
| `off_bases(banks, policy, rank, ...)` | `infra/pg/cleave_core.py:143` | build the removal projector per policy |
| `certified_layers` / `resolved_ladder` / `pick_r_star_by_support` | `cleave_core.py:177/117/234` | rank certification (Q only; Σ exempt) |
| `retention` / `interp_forget_at_retention` / `paired_boot` | `cleave_core.py:280/293/359` | retention ratio + paired CI |
| `install_natural` / `alpha_sweep` / `train_full_ft` / `make_reader` | `infra/aws_pg/jobs/_cleave_shared.py` (via `cleave_protect.py:190/237/183/177`) | swap-shell install + readout |
| `build_decoder` / `project_delta` | `infra/pg/comwrite_surgery.py:108/64` | install a projected update into frozen PG1 LM |
| `materialize_q` / `stiff_split` | `infra/pg/carry_core.py:56/77` | Q basis (secondary) |
| `carry_scope` bank build (Σ/Q, `carry_q_bank.pt`) | `infra/aws_pg/jobs/carry_scope.py` | CPU bank job template for Arm 0 |
| 24 banked ΔW + roster (12 scoring) | CARRY `results/carry_*`, roster in `carry_scope.py:108` | the capability bank |
| base loader + ppl gate (22.42583) | `_cleave_shared.load_model` | forward parity, eager |

**NEW (to write + weight-free unit-test before freeze):**
- `rank_sweep(base_sd, ft_sd, banks, basis, ladder, ...)` — the Σ-basis rank sweep (mirror of `alpha_sweep` but sweeping *rank* at α=1 on a reproducible basis); returns R(r) per rank.
- `necessary_rank(retentions, ranks, rho_break, knots)` — isotonic-smoothed first-crossing with right-censoring to d.
- `inject_rank1_capability(...)` — the positive control (a known rank-1 update with measured gain).
- `dip_test` wrapper for the bimodality adjudication.
- Arm-2 single-step + adapter capability builders (reuse `relearn.make_adapter` for the rank-r arm).

**Weight-free dry-run gate (before freeze):** on tiny synthetic tensors — (a) `necessary_rank` returns 1 for a rank-1 retention cliff and d for a flat curve (censoring); (b) `rank_sweep` retention is monotone-nonincreasing in r for a nested basis; (c) `mechanism_census` energy-fraction sums and the Haar floor r/d are exact; (d) the injected rank-1 capability yields n\*=1 end-to-end through the pure logic. No model, no GPU.

---

*One sentence.* QUORUM turns the program's spine — *search concentrates, storage does not* — into a single measured quantity, the necessary-rank n\*, by removing rank-r subspaces of a learned update along the reproducible energy basis (with a random control that separates capability-specific storage from generic capacity) and reading how far n\* sits above the search-rank; a large gap says compact, a null says redundant, a bimodal spectrum says capability-dependent — and the same banked tensors, censused onto both bases first, seal the curvature-vs-variance seam and close SPECTER's open question #5 before a single GPU-hour is spent.
