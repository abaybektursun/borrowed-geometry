# PRAGNANZ — result (PRE-CRITIC DRAFT)

Status: draft awaiting the different-model critic pass. Prereg:
`2026-08-05_pragnanz_program_spec.md` (frozen 2b0ef3e5); journal:
`2026-08-05_pragnanz_journal.md`; aggregate: `results/pragnanz_aggregate/out/metrics.json`;
figures: `results/pragnanz_figures/out/` (f1–f7). All p-values from the aggregate job under
the micro-rules frozen in the journal BEFORE computation; BH q=0.05 within family.

## Question

Does the *arrangement* of PG1's L9 residual geometry (which splat component a token sits in,
and how components co-occur) carry behaviorally readable content beyond the *directions*
(component means/spans), and is the ERLANGEN inherited-core gradient deadlock explained by
mean-cancellation — with a training-efficiency exploit if so?

## Setup (one paragraph)

Units: PG1, ft-aokvqa-da (behavior-preserving FT), π0-reshell. Site: L9 (the GESTALT-certified
shape site). Primary readout: 4-way forced-choice log-prob scoring (chance 0.25) on 800/400
sealed confirmation items. Instruments: a 4-rung resample ladder over MPPCA splat atlases
(r0 passthrough / r1 arrangement-preserving resample / r2 + component-permutation / r3
frozen-V floor); a block-sparse featurizer (BSF) roundtrip + per-feature co-occurrence
shuffle (corroborant, PZ-FR pivot); atlas-correspondence transport (restore); per-matrix
gradient probes on the 18 q_proj matrices against the ERLANGEN consensus core (r=32) with
matched-random bases; a DOME-style streaming nuisance estimator; and an A/B training harness
that reproduces the banked SAV r512 recipe bit-for-bit (P4: endpoint S and ppl identical to
the banked cells at both seeds — `results/pragnanz_m4_baseline_s{1337,1338}`).

## Results

**Result 1 (ladder, primary).** At the fitted K=32, permuting component assignments on top of
an arrangement-preserving resample costs no additional forced-choice accuracy on either unit
(member p = 0.4237 PG1, 0.5118 ft-max; one-sided item-paired bootstrap, worst of 4 seed
pairings). The registered kill condition for H_arrangement-read fired: **directions suffice
at K=32.** Scope: the resample family itself destroys most behavior first (r1 ≈ 0.39–0.45 vs
r0 0.75–0.82); the contrast lives on the above-floor sliver. Sensitivity: at K=16, ft-max is
significant in all 4 pairings (d +0.059..+0.076, worst p 0.0022); pg1 is seed-unstable. The
K-dependence is reported, never pooled into the primary.

**Result 2 (corroborant).** Under the BSF instrument, destroying per-token feature
co-occurrence (marginals preserved) collapses accuracy 0.7375 → 0.3975/0.4188
(p = 0.0001, BH-significant), while the BSF roundtrip itself is near-transparent (0.7375 vs
r0 0.749). Result 1 + Result 2 together take the pre-frozen branch: **the arrangement effect
is instrument-dependent** — the two instruments destroy different "arrangement" objects
(component assignment vs feature co-activation) and no pooled claim is made.

**Result 3 (restore).** Transporting π0-reshell activations along the PG1↔π0 atlas
correspondence does not revive forced-choice (0.2275 vs random-direction 0.240–0.245,
p = 0.7426): the registered NULL stands. The site-9 map is void-banded (chance below the
self-match band; disclosed) — it carries no usable correspondence structure.

**Result 4 (mean-cancellation).** The registered deadlock mechanism is absent: the in-core
mean-cancellation ratio is not smaller than matched-random (ratio-of-ratios median 1.161
textvqa / 1.320 cococap; 0/18 matrices in the registered direction; sign-test p = 1.0).
**The deadlock mechanism remains open.**

**Result 5 (same-object).** Descriptively, the DOME training-noise subspace and the inherited
core substantially overlap: every one of 32 nuisance eigenvectors at every probed layer on
both destinations sits 3–6× above the 24-draw null band (λ-weighted fractions 0.51–0.72 vs
null ≈ 0.125), strongest at L9. Formally, the confirmatory member's p floors at 1/25 = 0.04
under the banked null and cannot clear the m=2 BH threshold (0.025) — an
instrument-resolution limit disclosed before computation, not evidence of absence.

**Result 6 (the ceiling).** The deadlocked fraction — in-core q_proj gradient energy over
total gradient energy — is 0.0078 (textvqa) / 0.0080 (cococap), stable across training. The
census that priced M4/M5: **any core-filtering exploit has ≈0.8% of the gradient to work
with.**

**Result 7 (M4, the A/B).** Core-projected training does not reach criterion faster than the
rank-matched random projector (savings at S*_lo: core {0, +250} steps of 6000; random {0, 0};
the frozen claim rule — beat random on BOTH seeds — is not met). **The filter does not pay.**
One asymmetry is real and banked: the core arm preserved collateral on both seeds (endpoint
not-worse; ppl within the banked spread) while the random arm violated ppl on both seeds and
endpoint on one — projecting out the core is *harmless*; projecting out a random 32-dim
subspace is not. P4 context: the baseline arms reproduce the banked SAV cells digit-for-digit,
so arm contrasts at equal seed are pure treatment effects.

**Result 8 (M5).** No placement ordering: s1337 orders in-core 750 < random 1000 < ⊥-core
1250 (opposite of the registered ⊥ ≤ random < in-core), s1338 partially agrees
(1000/1500/1500). Seed noise dominates at rank-32; the registered NULL outcome is reported.

## Prediction grid (spec §10, filled 1:1)

| # | quantity | observed | verdict |
|---|---|---|---|
| 1 | Δ(r2−r1) PG1 / ft-max | p 0.4237 / 0.5118 (K32, worst-of-4); K16 ft-max all-4 sig | **directions-suffice at K=32**; K-dependence reported |
| 2 | corroborant sign agreement | ladder null vs BSF p=0.0001 | **instrument-dependent** |
| 3 | Q2 restore vs random | 0.2275 vs 0.240–0.245, p=0.7426 | **null (registered)** |
| 4 | H_mean-cancel RoR | medians 1.161/1.320, sign p=1.0 | **mechanism-open** |
| 5 | core-vs-DOME angles | fracs 0.51–0.72 vs null 0.125; member p floored 0.04 | **same-object (census); formally resolution-limited** |
| 6 | M3 ceiling | 0.0078/0.0080 | census number |
| 7 | M4 savings beyond random | core {0,+250} vs random {0,0}; rule unmet | **dies** (collateral-safety asymmetry noted) |
| 8 | M5 placement ordering | opposite (s1337) / partial (s1338) | **no ordering** |
| 9 | branches/VOIDs fired | instrument-dependence branch (row 2); same-object resolution floor; no M4 VOIDs | enumerated |
| 10 | defect ledger | PZ-D1, PZ-D2, PZ-D3 + PZ-FR pivot (below) | reported |

## Defect ledger (instrument defects; engineering fixes listed after)

| id | defect | caught by | fix |
|---|---|---|---|
| PZ-D1 | P6 plant demanded recovery of a rank-(C−1) scatter in C dims | offline gate + mirror | criterion targets the true C−1 eigenspace |
| PZ-D2 | DOME filter test vector included the zero-variance component that survives by design | offline gate | test scatter drawn in the removable space; threshold 0.90 |
| PZ-D3 | GESTALT diff banked labels/costs but not the assignment — restore had no map | R2 smoke crash | FR-6 correspondence recomputed in-job from banked atlases; laptop-mirror-verified digit-for-digit |
| PZ-FR | registered crosscoder corroborant unavailable (TESSERA banked metrics only) | pre-dispatch audit | pivot to the house BSF featurizer, disclosed; instrument-dependence priced in the H-table |

Engineering (no instrument impact): DOME estimator CPU round-trip cost (+4.3 s/step) fixed by
device-resident state before any full run; an M5 grad-hook gating bug caught in self-review
before dispatch; background launch loops migrated to persistent monitors after harness reaping.

## What we don't know

- Why the two arrangement instruments disagree — component assignment vs feature
  co-occurrence are different objects, and only the second carries behavior here. Naming the
  co-occurrence structure the BSF destroys is the open follow-up.
- Whether the DOME/core same-object overlap is causal for the deadlock (the census is strong;
  the confirmatory instrument lacks resolution at 24 null draws).
- The mechanism of the deadlock itself: not mean-cancellation (Result 4); the K-dependence in
  Result 1 (arrangement readable at K=16 on ft-max only) is unexplained.
- Whether the collateral-safety asymmetry in Result 7 (core-projection harmless, random
  harmful) generalizes beyond the SAV recipe — it is consistent with the core being *already
  deadlocked* (nothing useful flows there to lose), but that is a hypothesis-to-kill, not a
  claim.

## Compute

≈ 45 GPU-h total (ladder ~6; R2 ~2; M1 ~8; M4/M5 14 full runs + 4 smokes ~28; CPU aggregate/
figures excluded from GPU count) — under the 200 GPU-h cap; riders not funded past the grid.

## Artifact registry

Every number above: `results/pragnanz_{ladder,r2,m1_textvqa,m1_cococap,m4_baseline_s*,
m4arms_s*,m5arms_s*,aggregate}/out/metrics.json` (+ `*_banks.json` for per-item arrays);
figures f1–f7 + manifest at `results/pragnanz_figures/out/`. Baseline anchors:
`results/sav_cellsE_PG1/out/PG1_n16000_s{1337,1338,1339}_confirmation/` +
`results/sav_controls_a2/out/sav_controls.json`.
