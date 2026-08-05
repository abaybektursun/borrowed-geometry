# GESTALT — result (unblinded 2026-08-05; PRE-CRITIC — the different-model critic pass follows)

> Every number below traces to a banked artifact (S3 prefix + file); nothing is quoted from
> logs or prose. Spec frozen @ `1c7ae99` (sha `61e15b65…`); sealed predictions
> `gestalt_sealed_predictions.json` (sha256 `4c1b7c91…`) committed at freeze, BEFORE any Arm-D
> artifact existed. Analysis rules frozen in the journal BEFORE each unblind. Aggregate =
> `results/gestalt_aggregate_final/out/aggregate.json` (recomputed from per-item/per-component
> banks). BH family m=5, q=0.05, no members VOID, all disclosed.

## Question

Do PG1-lineage residual streams carry shape content beyond the second moment (Arm S); if so,
do the VLA hops preserve the arrangement while behavior floors (Arm D, sealed predictions); and
does π0's flow-matching field — the one exact geometric object in the fleet — develop under
co-training and admit a behavior-certified compression (Arm F)?

## Setup

Splat instrument: MPPCA (K components, rank r=2 frozen at dry-run, per-component isotropic
floor) + the frozen posterior-weighted reconstruction rule + splat-swap at the decoder-layer
output residual; every statistic against the moment-matched Gaussian twin (same mean/cov/count,
fresh RNG). Sites L9/L14 (the crosscoder sites); fidelity = VQAv2 soft-acc on 800 frozen
discovery items; population = 1,314,520 kept token-vectors per site from 4,958 discovery items
(ppl anchor reproduced to 6.2e-08 relative on every load). Field probes: 64 banked LIBERO
frames × 4 noise draws × 5 t (training-marginal points, manifest sha `3be92e1b`); F1 nulls per
FR-3; F2 gate per FR-7; P5 (own integrator ≡ `sample_actions`) bitwise-exact on 3 policies.

## Results

- **Result 1 (Arm S, L9 — H_shape).** At the mid-stack site the real stream's splat atlas
  preserves behavior its moment-matched twin's atlas does not: real fidelity rises 0.056 →
  0.100 → 0.124 → 0.203 across K = 8→64 while every twin fit scores 0.0000; member
  p = 7.0e-4 (Bonferroni×7, worst seed pairing), BH-rejected. Caveats: the confirmed claim is
  the real-vs-twin contrast at matched K — the family is heavily lossy in absolute terms
  (K=64 ceiling 0.203 vs unswapped 0.553 [0.521, 0.585]); the twin's uniform zero is a
  pre-raised critic item (the real curve shares that floor at K≤4, so the metric can move).

- **Result 2 (Arm S, L14 — replication SPLIT, no dynamic range).** At the late site the entire
  splat family floors for real and twin alike (real max 0.0050 at K=64; twin ≤ 0.0006;
  member p = 1.0, not rejected) with the instrument fully healthy (ppl 6.2e-08 rel; P3
  identity-swap Δ = 0.0 exactly). The shape question is UNANSWERED at L14 for range reasons:
  replacing the L14 residual with any K ≤ 64 reconstruction destroys VQA behavior outright —
  itself a site-fragility observation, reported as such and not as H_no-shape.

- **Result 3 (Arm D, π0 vs the sealed HIGH — REFUTED where resolvable).** At L14 (the site
  where the band ordering is valid), π0's atlas shares no correspondence with PG1's beyond the
  twin floor: survival 0.000 (died 0.875), floor 0.000, split-half ceiling 0.656, S_norm = 0.0
  across all 4 seed pairings; member p = 1.0. The sealed prediction (S_norm ≥ 0.5) loses. At
  L9 the correspondence instrument is VOID by its own ordering guard — τ_move (9.2e5) exceeds
  τ_chance (≤5.8e4) on every pair (split-half cost band width 3.2e6 vs median 478; the raw
  "survival 0.91" there equals the twin floor 0.938 — zero resolution, never interpreted).

- **Result 4 (Arm D, π0.5 gradation — not graded).** π0.5's survival at L14 is 0.000, equal to
  π0's; the frozen worst-site member p = 0.379, not rejected. Equality-at-zero is not
  gradation. Context row: the max-behavioral-survival fine-tune ft-aokvqa-da retains real
  arrangement correspondence (survival 0.281, S_norm 0.43 [0.33, 0.43]; its own pair band is
  inverted → carries the void-banded flag), while ft-refcoco-seg (min-survival) retains 0.008
  — an ordering consistent with correspondence tracking behavioral survival.

- **Result 5 (Arm F, F1 — H_field-develops at the endpoint).** D_rel(U3c@4096, U3@4096) =
  0.3025 [0.2963, 0.3086] over 1,280 probes vs the within-model adjacent-step drift band
  0.2614; p = 5.0e-4, BH-rejected; also above band at 3584, inside at 1024–3072. The VL
  co-training recipe measurably shapes the action-expert field beyond training drift.

- **Result 6 (Arm F, F2 — the field's Borges number ≈ 1).** No surrogate rung (1.6e3 → 1.29e7
  params vs 5.78e8 expert params) passes the FR-7 behavioral gate — the π0 field resists this
  compression ladder; the program's second Borges data point after ERLANGEN's grammar-arm ≈1.0.
  π0.5 census: field RMS 1.005–1.020 across the t-grid (own preprocessing; no cross-model diff).

## Prediction grid (spec §10, 1:1)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | S: real-vs-twin K-curve separation (site 1) | H_shape / H_no-shape | member p=7.0e-4; separation K=8..64, twin at 0.0000 | **H_shape** (BH-rejected) |
| 2 | S: site 2 replication | same / split | both curves floor (real ≤0.0050); p=1.0; instrument healthy | **split** — no range at L14, disclosed |
| 3 | D: π0 splat survival vs sealed HIGH | preserved / destroyed / VOID | L14: survival 0.000, S_norm 0.0 (all pairs); L9: VOID (band inversion) | **destroyed @L14; VOID @L9** — sealed prediction refuted |
| 4 | D: π0.5 gradation | graded / not | survival 0.000 = π0's; worst-site p=0.379 | **not graded** |
| 5 | F1: U3c−U3 field diff vs FR-3 nulls | develops / inside band | 0.3025 [0.2963,0.3086] vs drift 0.2614 @4096; p=5.0e-4 | **develops** (endpoint + 3584) |
| 6 | F2: field Borges ratio | ≪1 / ≈1 | no rung ≤1.29e7 params passes FR-7 (expert 5.78e8) | **≈1** on this ladder |
| 7 | riders | exploratory notes | boundary-cliffs/deadlock-boundary not run (budget spent on the confirmatory chain; census-only, never gating) | not run, disclosed |
| 8 | gates + VOIDs fired | enumerated | offline gate ×12 runs (6 green families); P1-at-scale d=2048; P2 moments; P3 identity (Δ≤0.0021); P5 ×3 bitwise; P4: L9 correspondence VOID-banded (guard fired as designed); site-14 S-range floor | see gates ledger |
| 9 | defect ledger count + classes | reported | **22 defects (D1–D22)**, every one caught by a gate or read from a banked artifact; 0 wrong measurements banked | the executor's scoreboard |

## Gates ledger

| gate | artifact | outcome |
|---|---|---|
| Offline P1–P4 + F-logic (12 runs; D1–D21 folded) | `results/gestalt_offline{,2..12}` | GREEN (v12); r_frozen=2 |
| P1-at-scale d=2048 (3 plants) | `results/gestalt_p1gpu4` | GREEN (0.0125/1.15 · 2.84/0.15 · 2.37/7.54) |
| ppl anchor (every shell load) | harvest/mde metrics | 22.42583, rel ≤6.2e-08 |
| P2-at-scale twin moments | mde metrics | 0.0011 / 0.0072 |
| P3 identity swap | mde_s9 / mde_s14 | Δ=−0.0021 / Δ=0.0 |
| P5 field self-swap | field metrics | max|Δ|=0.0 ×3 policies |
| P4 band ordering (Arm D) | `results/gestalt_arm_d2/out/diff` | L14 valid (π0/π0.5/ft-min); L9 VOID-banded; ft-max flagged |
| P6 sealed predictions predate Arm-D artifacts | git history (`1c7ae99` 2026-08-04T17:12 vs first atlas 2026-08-04T23:25) | satisfied |

## Artifact registry

| artifact | script | inputs | tag |
|---|---|---|---|
| `aggregate.json` | `jobs/gestalt_aggregate.py` | mde_s9 + mde_s14 + field + census + diff banks | CONFIRMATORY (members) + census |
| `gestalt_s_curve_site9/14`, `gestalt_s_diff_site9/14`, `gestalt_f1_steps`, `gestalt_f2_ladder`, `gestalt_d_survival` (`results/gestalt_figures`) | `jobs/gestalt_figures.py` | `aggregate.json` @ `bda75f32` | per-panel per grid |
| field banks ×17 + census | `jobs/gestalt_field_job.py` | probes sha `3be92e1b`, films seed0 512–4096 | measurement |
| harvests (pg1, pi0, pi05, ft-max, ft-min) | `jobs/gestalt_harvest.py` | LACUNA manifests, paired batch hashes | measurement |
| atlases (5 units × 2 sites × {full×2, half×2, twin×2}) | `jobs/gestalt_atlas.py` | harvests, K_D=32, r=2 | measurement |

## What we don't know

- Whether L14's uniform swap-floor is a property of the site (late-stream fragility to any
  rank-≤64×2 reconstruction) or of this splat family — a higher-r or position-restricted swap
  would separate these; unfunded here.
- Whether the L9 correspondence VOID is repairable by a massive-dim-robust cost (e.g.,
  whitened or trimmed Bures); as measured, cross-model arrangement claims at L9 are out of
  this instrument's reach.
- Why S-separation (within-model shape content, L9) coexists with zero cross-model VLA-hop
  correspondence (L14): different sites AND different estimands (behavior-under-swap vs
  atlas-matching); the joint geometric story is exploratory territory.
- The F2 ladder is 5 rungs of ridge features; a stronger surrogate family could still compress
  the field — the ≈1 verdict is ladder-relative by construction.
