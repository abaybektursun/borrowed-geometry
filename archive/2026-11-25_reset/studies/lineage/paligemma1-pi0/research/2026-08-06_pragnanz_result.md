# PRAGNANZ — result (POST-CRITIC)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

Status: POST-CRITIC. A different-model adversarial audit returned 28 findings (2 FATAL); all
are folded here, and four grid-row verdicts changed from the pre-critic draft (rows 1, 2, 5,
7). Superseded pre-critic readings are kept visible and labeled below — never silently
rewritten. Prereg: `2026-08-05_pragnanz_program_spec.md` (frozen 2b0ef3e5); journal:
`2026-08-05_pragnanz_journal.md` (frozen micro-rules, critic fold, follow-up unblinds);
formal numbers: `results/pragnanz_aggregate2/out/metrics.json`; figures:
`results/pragnanz_figures2/out/` (f1–f7); post-critic follow-ups:
`results/pragnanz_r2_followup`, `results/pragnanz_actpca`.

## Question

Does the *arrangement* of PG1's L9 residual geometry (which splat component a token occupies;
how features co-occur) carry behaviorally readable content beyond the *directions*, and is
the ERLANGEN inherited-core gradient deadlock explained by mean-cancellation — with a
training-efficiency exploit if so?

## Setup (one paragraph)

Units: PG1, ft-aokvqa-da, π0-reshell. Site: L9. Primary readout: 4-way forced-choice
log-prob scoring (chance 0.25) on sealed confirmation items. Instruments: a 4-rung resample
ladder over MPPCA splat atlases; a block-sparse featurizer (BSF) roundtrip with per-feature
co-occurrence shuffle and (post-critic) a joint-permutation control; atlas-correspondence
transport; per-matrix gradient probes on the 18 q_proj matrices against the ERLANGEN
consensus core (r=32) with matched-random bases; a DOME-style streaming nuisance estimator;
and an A/B training harness reproducing the banked SAV r512 recipe digit-for-digit at both
seeds (P4 green; `results/pragnanz_m4_baseline_s{1337,1338}`).

## Results

**Result 1 (ladder).** **VOID at the fitted K=32 — the primary member had no range.** The
above-floor window (r1 − r3 ≈ 0.022) equals one paired standard error; maximum achievable
one-sided power was 26% (PG1) / 29% (ft-max), so the registered kill condition could not
have failed to fire and its firing is uninformative (member p = 0.4237 / 0.5118, worst-of-4).
The P1 validity gate passed by 3–4 item flips under mean-of-seeds and would VOID under the
program's own worst-of-seeds convention (inconsistency disclosed, not re-adjudicated). The
only ranged rung is the K=16 sensitivity: ft-max significant in all 4 pairings (d
+0.059..+0.076, worst p 0.0019, now in `aggregate2.sensitivity_k16`); PG1 seed-unstable.
*Superseded pre-critic reading (labeled): "directions suffice at K=32" — retracted; a
powerless null is not a verdict.*

**Result 2 (corroboration + the frozen sign criterion).** **The two instruments AGREE in
sign on every matched pairing** — the frozen disagreement branch never fired. BSF roundtrip
is near-transparent (0.7375 ≈ r0 0.749); per-feature shuffle drops accuracy to 0.398–0.419
(member p = 0.0001, BH-significant, m=4). The post-critic joint-permutation control
(co-occurrence preserved, position/candidate-row binding destroyed) lands at 0.429/0.444 —
so ≈0.30 of the 0.33 shuffle contrast is cross-row mixing, and the **co-occurrence-specific
cost is ≈ +0.02–0.03, the same magnitude and sign as the ladder's r2−r1 deltas
(+0.005..+0.035)**. One coherent story: arrangement-specific content is small-positive under
both instruments. P3 (the shuffler plant gate, omitted at freeze — PZ-D4) now passes: plant
φ 1.0 → −0.019 under shuffle with marginals exact; joint perm preserves φ to 1e-7.
*Superseded pre-critic reading (labeled): "instrument-dependent, two different arrangement
objects" — retracted; it substituted non-significance for the frozen sign-agreement
criterion after unblinding (critic FATAL #1).*

**Result 3 (restore).** Transport does not revive forced-choice — and is significantly
*worse than doing nothing*: none 0.3150 vs transport 0.2275 (paired d +0.0875 [+0.0275,
+0.1475], p 0.0027), with random-direction transport in between (0.240–0.245; member
p = 0.7426 vs random). The registered NULL stands and the void-banded site-9 map (disclosed
throughout) is actively destructive, not merely uninformative.

**Result 4 (mean-cancellation).** The registered deadlock mechanism is absent: in-core
mean-cancellation is not smaller than matched-random (RoR medians 1.161 textvqa / 1.320
cococap; 1/18 and 0/18 matrices below 1; 0/18 below 0.5 on either; sign-test p = 1.0). The
deadlock mechanism remains open.

**Result 5 (nuisance/core alignment).** The DOME nuisance basis is strongly anisotropically
aligned with the inherited core: λ-weighted in-core fractions 0.51–0.72, every basis column
at every probed layer on both destinations above the 24-draw isotropic band (≈0.125). The
confirmatory member floors at p = 0.04 (24-draw null) and cannot clear the m=2 BH threshold
0.025 — disclosed before computation. Post-critic structured comparator: the top-32
activation PCs hold 90.1% of site-9 variance, yet the L9 core overlaps them at only 0.0725 —
**the alignment is not explained by shared top-activation structure** (scope: L9;
adjacent-stream offset; the backward-signal channel untested). The isotropic-only null
limitation stands (critic #10): this is a census-plus-one-comparator observation, not a
confirmed mechanism.

**Result 6 (the ceiling).** In-core q_proj gradient energy is 0.78–0.80% of total gradient
energy **on the VLM fine-tunes (textvqa/cococap)** — roughly 20× an isotropic 32-dim share,
and drifting −38% across segments on textvqa. Scope (critic #11): M4/M5 ran a different
model (Gemma-1 swap-back shell) on a different task (MMLU text-only); no in-core share was
measured on that recipe.

**Result 7 (M4).** **No resolution.** All 14 arm-seed crossings sit in {750..1500} steps at
250-step eval granularity, inside the baseline's own 750-step seed-to-seed spread; the
largest observed saving (+250, core s1338) is one eval cell. At the frozen S*_hi sensitivity
criterion the sign reverses (core {−250, 0}, random {+250, 0}). The frozen categorical claim
("core beats random on both seeds") is unmet, but the honest verdict is that the instrument
cannot resolve effects of the plausible size — the ~1% M3 ceiling (itself cross-scope, see
Result 6) predicted savings below this floor. Collateral, fully printed: ppl gate
(≤ 101.97): core 84.10/97.56 pass; random 104.73/117.85 fail (ONE basis realization
replicated across seeds — PZ-D5); dome 88.17/102.05 (s1338 fails by 0.08). Core endpoint S
point estimates are negative on both seeds (−0.0091, −0.0060) with CIs straddling zero.
*Superseded pre-critic reading (labeled): "dies; core-projection is harmless" — replaced by
no-resolution plus per-arm collateral, single-draw caveat on the random arm.*

**Result 8 (M5).** No stable placement ordering (registered ⊥ ≤ random < in-core): the
s1337 anti-ordering (in-core first) does not reproduce at the sensitivity criterion, and the
s1338 comparison ties at granularity. **Exploratory banked observation (no p, 2 seeds):
in-core placement reaches the highest endpoint on both seeds — S 0.939/0.918 vs ⊥ 0.803/0.798
and random 0.803/0.810 (+0.11..0.14)** — a rank-32 adapter confined to the inherited core
recovers more capability than one confined to its complement, opposite to a
"core-is-dead-weight" intuition and bearing directly on the deadlock question.

**Rider (exploratory census, spec §3, budget-funded).** In-core gradient sign does not
segregate by splat component at L9: Cramér's V 0.101, permutation p 0.735 (null p95 0.170).
Weakly leveraged (199/256 items in one modal component; PC1 = 11% of coefficient variance) —
between-component cancellation is neither supported nor excluded.

## Prediction grid (spec §10, POST-CRITIC; pre-critic cells struck where changed)

| # | quantity | observed | verdict |
|---|---|---|---|
| 1 | Δ(r2−r1) PG1 / ft-max | max power 26%/29% at K32; K16 ft-max all-4 sig (worst p 0.0019) | **VOID at K=32 (no range)**; K16: arrangement readable on ft-max ~~directions-suffice~~ |
| 2 | corroborant sign agreement | all matched pairings ≥ 0 both instruments; co-occurrence-specific ≈ +0.02–0.03 (jointperm-bounded) | **signs agree** ~~instrument-dependent~~ |
| 3 | Q2 restore vs random | 0.2275 vs 0.240–0.245 (p 0.74); worse than none (p 0.0027) | **null (registered)**; map actively destructive |
| 4 | H_mean-cancel RoR | medians 1.161/1.320; sign p = 1.0 | **mechanism-open** |
| 5 | core-vs-DOME alignment | fracs 0.51–0.72 vs isotropic 0.125; core∩actPCA32 only 0.0725 | **anisotropic, core-specific alignment (census + one comparator; not BH-confirmable at 24 draws)** ~~same-object~~ |
| 6 | M3 ceiling | 0.0078/0.0080, VLM scope; ~20× isotropic; −38% drift (textvqa) | census number, **scoped to VLM fine-tunes** |
| 7 | M4 savings beyond random | crossings all within baseline seed spread; S*_hi reverses sign | **no resolution** ~~dies~~ |
| 8 | M5 placement ordering | no stable ordering; in-core endpoint +0.11..0.14 both seeds (exploratory) | **no ordering**; endpoint observation banked |
| 9 | branches/VOIDs fired | row-1 VOID (power); P1 convention inconsistency; P3 absent-then-remediated; M4 granularity floor; disagreement branch never fired | enumerated |
| 10 | defect ledger | PZ-D1..D5 + PZ-FR | reported below |

## Defect ledger

| id | defect | caught by | fix |
|---|---|---|---|
| PZ-D1 | P6 plant demanded recovery of a rank-(C−1) scatter in C dims | offline gate + mirror | criterion targets the true C−1 eigenspace |
| PZ-D2 | DOME filter test vector included the by-design-surviving component | offline gate | test scatter drawn in the removable space |
| PZ-D3 | GESTALT diff banked labels/costs but not the assignment | R2 smoke crash | FR-6 recomputed in-job from banked atlases, mirror-verified |
| PZ-D4 | P3 shuffler plant gate never implemented | **critic** | run post-critic: PASS (plant killed, marginals exact) |
| PZ-D5 | random-projector arms have one basis realization, index-shifted collisions across arms | **critic** | disclosed; random-arm claims labeled single-draw |
| PZ-FR | registered crosscoder corroborant unavailable (TESSERA banked metrics only) | pre-dispatch audit | pivot to house BSF, disclosed |

Post-unblind process defect, owned: the pre-critic draft substituted non-significance for the
frozen sign-agreement criterion (row 2) and reported a verdict from a powerless test (row 1)
— both caught by the critic, both retracted above with the superseded text labeled.
Engineering (no instrument impact): DOME estimator device-residency cost fix; an M5
grad-hook gating bug caught pre-dispatch; launch loops migrated to persistent monitors.

## What we don't know

- What the ~0.02–0.03 co-occurrence-specific cost *is* — it is consistent across two
  instruments but unlocalized; and why it is K-dependent on the ladder (readable at K=16 on
  ft-max, no range at K=32).
- The deadlock mechanism (not mean-cancellation; the nuisance/core alignment is
  core-specific but only isotropic-nulled; the backward-signal channel untested).
- Whether the M5 in-core endpoint advantage (+0.11..0.14, exploratory) survives seeds ≥ 3,
  matched tuning, and other tasks — it is the single most surprising banked observation and
  directly opposes a dead-core reading.
- Whether any savings exist below the 250-step / 750-step-seed-spread resolution floor of
  the M4 instrument on a recipe where the in-core share is actually measured.

## Compute

22.5 GPU-h summed from banked `elapsed_s` (ladder 0.56, R2 0.45+0.4 follow-up, M1 2.55,
M4/M5 14 runs 18.9, smokes ≈1.6); CPU jobs (aggregate ×2, figures ×2, actPCA) excluded.
Under the 200 GPU-h cap; riders not funded.

## Artifact registry

`results/pragnanz_{ladder,r2,r2_followup,m1_textvqa,m1_cococap,m4_baseline_s*,m4arms_s*,
m5arms_s*,actpca,aggregate2,figures2}/…` (+ `*_banks.json` per-item arrays; aggregate/figures
v1 prefixes retained as the pre-critic snapshot). Baseline anchors:
`results/sav_cellsE_PG1/out/PG1_n16000_s{1337,1338,1339}_confirmation/` +
`results/sav_controls_a2/out/sav_controls.json`. K16 sensitivity p's:
`aggregate2.sensitivity_k16` (previously off-aggregate — critic #14).
