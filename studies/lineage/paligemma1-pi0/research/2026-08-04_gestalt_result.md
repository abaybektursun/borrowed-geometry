# GESTALT — result (POST-CRITIC, 2026-08-05)

> Unblinded 2026-08-05 under rules frozen before each unblind; audited by a different-model
> critic (24 findings, ALL folded — none survived rebuttal against the artifacts; journal
> table); every downstream artifact regenerated post-fold. Aggregate =
> `results/gestalt_aggregate_pc/out/aggregate.json` (recomputed from per-item / per-component
> banks; the pre-critic `gestalt_aggregate_final` is superseded and retained for the audit
> trail). Figures = `results/gestalt_figures_pc`. Spec frozen @ `1c7ae99`
> (sha `61e15b65…`); sealed predictions sha256 `4c1b7c91…` committed at freeze, 6h13m before
> the first Arm-D artifact (critic-verified). BH family m=4 live + 1 VOID, all disclosed.

## Question

Do PG1-lineage residual streams carry shape content beyond the second moment (Arm S); do the
VLA hops preserve the arrangement while behavior floors (Arm D, sealed predictions); and does
π0's flow-matching field develop under co-training and admit a behavior-certified compression
(Arm F)?

## Setup

Splat instrument: MPPCA (rank r=2 frozen at dry-run, isotropic per-component floor) + the
frozen posterior-weighted reconstruction rule + splat-swap at the decoder-layer output
residual; statistics against the moment-matched Gaussian twin (deviation D25: the twin was
drawn once at seed 0 and shared by both EM seeds — twin *sampling* variability is unmeasured;
the seed grid varies EM init only). Sites L9/L14; fidelity = VQAv2 soft-acc on 800 frozen
discovery items; 1,314,520 kept token-vectors per site from 4,958 discovery items. The
PG1-native shell ppl anchor reproduced to ≤6.2e-08 relative on every load; NOTE (D24): no
banked statistic validates the re-shelled (π0/π0.5/ft) forwards — the enumerated Δ_perception
context cells were not recorded; install key-count gates + finite activations + paired input
hashes are the harvest validity evidence. Field probes: 64 LIBERO frames × 4 noise × 5 t
(manifest sha `3be92e1b`); P5 bitwise-exact on π0/U3@512/U3c@512 (D̶ e̶n̶d̶p̶o̶i̶n̶t̶ — F24: endpoint
checkpoints not separately self-swap-verified; same code path).

## Results

- **Result 1 (Arm S, L9 — H_shape; scope per critic F2).** A K≤64, r=2 splat reconstruction of
  the real L9 residual preserves nonzero VQA behavior — per-seed at K=64: 0.165 / 0.240 (mean
  0.203) against unswapped 0.553 [0.521, 0.585] — while the moment-matched Gaussian control
  preserves 0.000 at every K, as the P1 positive control predicts it must (a twin fit is K
  near-copies of the global Gaussian; its reconstruction is one global 2-D plane). The
  pre-registered member p ≤ 7.0e-4 (bootstrap floor; BH-rejected) therefore certifies
  "real ≫ 0", not "real beats an achievable null" — the twin is a constructional floor at this
  readout. Corroborating two-sided contrast: K=1→64 likelihood gain 417.07 (real) vs 95.08
  (twin) nats/point. Seed disclosure (F5): per-seed fidelities at K=8/16/32 are 0.0025/0.110,
  0.019/0.181, 0.227/0.020 (spreads 10–44×, order flips at K=32); the min and max seed
  envelopes are each monotone in K; the mean curve is a mean, not a trajectory.

- **Result 2 (Arm S, L14 — the frozen rule's letter says H_no-shape; the range disclosure
  says vacuous).** Under the corrected seed-min tail every K's CI overlaps 0 and the member
  fails BH (p = 1.0) — the frozen H_no-shape terminal condition is met at L14. Beside it, the
  disclosure the label needs: the real family also floors (per-seed max 0.00875 at K=64; twin
  single-seed max 0.00125), with the instrument healthy (ppl ≤6.2e-08; P3 Δ = 0.0 exactly;
  P2 moments 0.0019/0.0095). Replacing the L14 residual with any K≤64 rank-2 reconstruction
  destroys VQA behavior for real and twin alike; both hypotheses are substantively
  unadjudicated at L14, and the H_no-shape label there is rule-formal, not informative. Both
  readings reported; no post-unblind rule swap.

- **Result 3 (Arm D, π0 vs the sealed HIGH — refuted at the valid site; L9 VOID).** At L14
  (12/16 pairs band-ordered; the ft-max pairs and the self-ceiling are void-banded — F3),
  π0's atlas survival is 0.000 on all four seed pairings (died 0.875 on 2, 0.844 on 2; twin
  floor 0.000), so S_norm = 0 for ANY ceiling — the sealed prediction (S_norm ≥ 0.5) loses
  robustly to the ceiling's flag. Member p = 1.0. At L9 all 16 pairs are void-banded
  (τ_move 9.2e5 > τ_chance ≤5.8e4; split-half cost width 3.2e6 vs median 478 — a heavy-tail
  no-ceiling failure of the cost metric, critic F9): site VOID for both D members,
  symmetrically (D26 fold). Inside that VOID band, PG1's atlas corresponds *worse* to π0 than
  to π0's own Gaussian twin (0.906 vs 0.938; F14) — flagged curiosity, no weight.

- **Result 4 (Arm D, π0.5 gradation — VOID-degenerate).** At the valid site both π0 and π0.5
  sit at exactly survival 0.000, so every bootstrap draw of both S_norms is 0 and the strict
  one-sided statistic cannot fire in the registered direction: the member is VOID (degenerate),
  not "not rejected" (critic F1; the pre-critic 0.379 was the VOID site's value and is
  retracted). Context, with estimators labeled (F15): ft-aokvqa-da (max behavioral survival)
  retains survival mean 0.266, S_norm mean 0.405 (pair range 0.333–0.429; void-banded pairs);
  ft-refcoco-seg (min) retains mean 0.008. The ordering is suggestive of correspondence
  tracking behavioral survival; it carries flags, not confirmation.

- **Result 5 (Arm F, F1 — the fields CONVERGE, and the endpoint gap exceeds drift).** The
  U3c−U3 contrast falls monotonically over training (0.481 → 0.302 from step 1024 to 4096)
  while the within-model drift null falls faster (1.065 → 0.261); the contrast exceeds the
  null at 3584 and 4096 (endpoint: 0.3025 [0.2963, 0.3086] vs 0.2614; p ≤ 5.0e-4, floor-
  censored; BH-rejected). The FR-3(a) split-half measurement band, computed post-hoc from the
  banked arrays (D23), is 0.00037 — nonzero and tiny against both numbers. Step 512 has no
  verdict (no s−512 counterpart; enumerated impossible). So: co-training's field converges
  toward the plain recipe's as both train, but remains measurably farther from it than
  training drift alone explains at the end.

- **Result 6 (Arm F, F2 — no compression found; the ratio is NOT computed).** No surrogate
  rung passes the FR-7 behavioral gate; the largest rung (1.29e7 params = 2.2% of the
  5.78e8-param expert) misses the gate by 231×, and two rungs score worse than predicting
  zero. The banked `borges_ratio` is null. The honest statement is ladder-relative: this
  5-rung ridge family finds no behavior-certified compression; whether a stronger family
  could is open. π0.5 census: field RMS 1.0035–1.0195 across the t-grid.

## Prediction grid (spec §10, 1:1; post-critic)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | S: real-vs-twin K-curve separation (site 1) | H_shape / H_no-shape | real ≫ 0 from K=8 (per-seed disclosed), twin ≡ 0 (constructional); member p ≤ 7.0e-4; LL-gain 417 vs 95 nats/pt | **H_shape**, scope: real-carries-behavioral-arrangement; twin is a floor not an achievable null |
| 2 | S: site 2 replication | same / split | frozen rule's letter: H_no-shape (every-K seed-min overlap ∧ BH-fail); real also floors (≤0.00875) | **split** — rule-formal H_no-shape, disclosed as vacuous (no family range at L14) |
| 3 | D: π0 survival vs sealed HIGH | preserved / destroyed / VOID | L14: 0.000 ×4 pairs (ceiling-flag-robust); L9: VOID 16/16 band-inverted | **destroyed @L14; VOID @L9** — sealed prediction refuted |
| 4 | D: π0.5 gradation | graded / not / VOID | both units at exactly 0; strict statistic cannot fire | **VOID-degenerate** (pre-critic "0.379 not-graded" retracted — VOID-site provenance) |
| 5 | F1: U3c−U3 vs FR-3 nulls | develops / inside band | converging contrast 0.481→0.302; clears drift at 3584+4096; split-half band 0.00037 | **exceeds drift at endpoint**, within a convergence trend |
| 6 | F2: field Borges ratio | ≪1 / ≈1 | no rung ≤2.2% of expert passes (231× miss); ratio null | **no compression found on this ladder; ratio not computed** |
| 7 | riders | exploratory | not run (budget to the confirmatory chain) | not run, disclosed |
| 8 | gates + VOIDs | enumerated | 12 offline-gate runs (5 families green at v12); P1-at-scale d=2048; P3 identity ≤0.0021; P5 ×3 bitwise (@512 only, F24); L9 D-VOID (guard fired); L14 S floor; D_pi05 VOID-degenerate | see ledger |
| 9 | defect ledger | reported | **25 tabled (D1–D14, D16–D26) + D15 retracted-diagnosis**; 4 critic-caught (D23–D26); 0 wrong measurements banked | the executor's scoreboard |

## Gates ledger

| gate | artifact | outcome |
|---|---|---|
| Offline P1–P4 + F-logic (12 runs, 5 families) | `results/gestalt_offline12` | GREEN; r_frozen=2 |
| P1-at-scale d=2048 | `results/gestalt_p1gpu4` | GREEN (0.0125/1.15 · 2.84/0.15 · 2.37/7.54) |
| ppl anchor (every shell load) | harvest/mde metrics | 22.42583, rel ≤6.2e-08 |
| P2-at-scale twin moments | mde metrics | s9: 0.0011/0.0072 · s14: 0.0019/0.0095 |
| P3 identity swap | mde_s9 / mde_s14 | Δ=−0.0021 / Δ=0.0 |
| P5 field self-swap | field metrics | max\|Δ\|=0.0 ×3 (@step 512; endpoint unchecked, F24) |
| P4 band ordering (Arm D) | `results/gestalt_arm_d2/out/diff` | L9: 16/16 inverted → VOID; L14: 12/16 ordered (ft-max + self-ceiling flagged) |
| FR-3(a) split-half (post-hoc, D23) | `gestalt_aggregate_pc` | width 0.00037 > 0 |
| P6 sealed predictions | git `1c7ae99` (17:12 CDT) vs first atlas (23:25 CDT, same tz) | holds, critic-verified |

## Artifact registry

| artifact | generator | inputs | tag |
|---|---|---|---|
| `results/gestalt_aggregate_pc/out/aggregate.json` (2026-08-05, post-critic) | `jobs/gestalt_aggregate.py` @ post-fold commit | mde_s9/mde_s14 eval banks, diff metrics, field metrics + endpoint banks, census | CONFIRMATORY members + census |
| `results/gestalt_figures_pc/*.{png,pdf}` | `jobs/gestalt_figures.py` | `aggregate_pc/out/aggregate.json` | per-panel per grid |
| field banks ×17 + census (probe sha `3be92e1b`) | `jobs/gestalt_field_job.py` | films seed0 512–4096, pi0/pi05 re-shims | measurement |
| harvests ×5 (paired batch hashes) + atlases (5 units × 2 sites × 6) | `jobs/gestalt_{harvest,atlas}.py` | LACUNA manifests; K_D=32, r=2 | measurement |
| pre-critic aggregate + figures | superseded | — | audit trail only |

## What we don't know

- Whether L14's uniform swap-floor is site fragility or family limitation (higher r /
  position-restricted swaps would separate; unfunded).
- Whether a massive-dim-robust correspondence cost (whitened/trimmed Bures, or a τ_move
  ceiling relative to the band median — the F9 heavy-tail) recovers resolution at L9.
- Twin sampling variability (D25) and re-shell forward validity beyond install gates (D24)
  are unmeasured in this program.
- Why within-model behavioral arrangement content (L9) coexists with zero cross-model VLA-hop
  correspondence (L14): different sites and estimands; the joint story is open.
- A stronger surrogate family for F2; the ladder stopped at 2.2% of the expert's parameters.
