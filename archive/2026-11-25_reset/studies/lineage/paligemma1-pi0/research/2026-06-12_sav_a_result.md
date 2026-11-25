# SAV-A — savings along gemma-2b → PG1 → π0 → π0.5: result (single aggregation, frozen rules)

> **Status: RESULT v2 (post result-critic fold — 0 FATAL / 4 MAJOR / 8 MINOR, all folded;
> the critic reproduced the verdict path bit-for-bit, including a counterfactual
> confirmation that H_consumed fires if the collapsed legs are removed).** Prereg: `2026-06-11_sav_a_prereg.md`, frozen tag
> `sav-a-lineage-savings-prereg` @ `61dc325`. Verdicts emitted mechanically by
> `jobs/sav_unblind.py` over 66 banked cell rows (65 first-pass + 1 disk-full re-run, the
> intercurrent rule); δ-width disclosure was on record BEFORE any π-side number existed.
> Artifacts: `results/sav/{controls,metrics}.json` (slim, sha-pinned); full rows on S3
> (`sav_cellsE_{PG1,pi0,pi05,random}`, `sav_cellsE_pi05_fix`, `sav_controls_a2`).

## Verdict (frozen m=6 family, BH q=0.05; precedence as pre-registered)

# **H_collapsed — with the consumed-to-floor qualifier (T1 + T6 significant).**

| test | point | CI95 | p | p_adj | sig |
|---|---|---|---|---|---|
| T1 savings(PG1) | **+0.399** | [0.293, 0.507] | 0.0005 | 0.002 | **yes** |
| T2 savings(π0) | +0.047 | [−0.014, 0.106] | 0.067 | 0.100 | no |
| T3 savings(π0.5) | +0.009 | [−0.046, 0.066] | 0.374 | 0.374 | no |
| T4 drop PG1−π0 | **+0.352** | [0.261, 0.453] | 0.001 | 0.002 | **yes** |
| T5 drop π0−π0.5 | +0.038 | [−0.022, 0.098] | 0.244 | 0.293 | no |
| T6 drop PG1−π0.5 | **+0.390** | [0.276, 0.508] | 0.001 | 0.002 | **yes** |

(savings = confirmation-half curve-AUC vs the shared random-decoder ladder; items+seeds
bootstrap, 2,000/2,000 draws kept; no test voided — max cell spread 0.474 S at PG1@1k,
inside δ_S = 0.85.)

**One-line summary.** Latent text capability **survives the vision-language hop and is
consumed to the no-prior floor by the robot-policy hop**: PG1 retains ~0.40 curve-AUC of
relearnability above random (and crosses S = 0.5 at n_half ≈ **2,891** [2,499, 3,303]
examples), while π0 and π0.5 show **no detectable relearnability advantage over a random decoder
under the frozen curve-AUC family within the measured 16k-example budget radius at the
frozen recipe** (neither crosses S = 0.5 in 2,000/2,000 draws; π0−π0.5 ≈ 0; n_half
log₂-space: PG1 2,397 [1,999, 2,898]). Slower-but-nonzero relearning beyond 16k is NOT
excluded — π0's raw S rises monotonically to 0.149 at 16k and its 16k rank-AUC whisper is
BH-significant — the verdict is the frozen family's, scoped as stated. The pre-registered
co-fire branch (monotone-decline-to-floor) is exactly the pattern that fired.

## Ladders (confirmation half, seed-mean S_recover)

PG1: −0.05 (256) → 0.25 (1k) → **0.65** (4k) → **0.81** (16k).
π0: 0.01 → 0.05 → 0.09 → 0.15. π0.5: similar, lower. Random: the zero of the scale.
(π0's 16k point sits at 0.15 raw S but its curve-AUC vs random is ns — the ladder's small-n
points are floor-level and the 16k edge is inside seed+item noise under the frozen family.)

## δ honesty (the pre-π-side disclosure cashes out — corrected scope, critic M1)

Two distinct δ roles. (i) CI-inclusion legs: the observed T2/T3 CIs ([−0.014, 0.106],
[−0.046, 0.066]) fit inside ±0.11 — four times tighter than the frozen δ_AUC = 0.448 — so
the COLLAPSE-LEVEL read is robust to any reasonable band. (ii) **The instability guard is
NOT robust**: max cell spread is 0.474 S (PG1@1k; PG1@16k 0.275), so under the frozen rule
a δ_S anywhere in (0.215, 0.474] would void T1/T4/T6 (verdict → plain H_collapsed, no
qualifier), and δ_S ≤ 0.215 (the un-inflated random-pair scale is 0.08–0.17) voids T2/T5
too (verdict → indeterminate, instability-touched). **The consumed-to-floor QUALIFIER —
and the survival of the level tests under the guard — depend on the pos-1339-inflated
frozen δ.** Counterfactual table in metrics.json; the frozen construction was applied as
registered, and this dependence is disclosed rather than reinterpreted.

## Secondary (labeled; binding seed 1337; never verdict-bearing)

rank-AUC vs random @ 16k: PG1 **+0.108** (p 0.001, BH ✓); **π0 +0.0169 (p 0.002, BH ✓)**;
π0.5 +0.0098 (p 0.056, ns). The π0 whisper is the W16 lesson one level down: a
BH-significant rank-level residue under an accuracy-collapsed verdict — reported as the
dissociation footnote, single-seed, no verdict rides on it. SAV-B's representation-
prediction question now has a natural target.

## The prereg-promised per-arm fit check (critic M2 — decisive corroboration)

Last-epoch train CE by arm (3 seeds, confirmation cells; ln 4 ≈ 1.386):
PG1 fits hard and monotonically (256: ~1.31 → 16k: **0.109–0.125**). **π0's CE RISES with n
(256: ~1.01 → 16k: 1.223–1.234) and never approaches fitting — statistically
indistinguishable from the random arm's trajectory (0.83 → 1.27)**: the deleted-side
training DYNAMICS are no-prior-like, independently of the eval. π0.5 similar (0.85–1.06).
The strongest rival (recipe-E unfit on π-side mimicking collapse) is thereby answered: the
recipe fits PG1's decoder under identical conditions; π0 fails to fit not for lack of
optimizer signal but for lack of usable prior.

## Instrument sanity gates executed post-critic (M3; both APPROXIMATE as frozen)

random-n0 bucket 25.42 vs FLOOR bucket 25.42 → |Δ| = 0.00 ≤ 1.0 ✓; PG1-n0 bucket 29.31 vs
the VLAT pointer 27.35 → |Δ| = 1.96 ≤ 3.0 ✓. (Sequencing deviation disclosed: discovery
and confirmation manifests ran without a gate between them — the n0 gates were evaluated
at aggregation, not before confirmation cells. Small-n re-disruption note: PG1@256 S −0.05
sits below its untrained VLAT manifest level (0.182-equivalent) — the curve's left edge is
re-disruption before relearning; conservative for T1.)

## 16k descriptives (binding seed; labeled)

wikitext ppl: PG1 102 (degraded but linguistic) vs π0 3.1×10¹⁰ / π0.5 2.2×10⁵ / random
8.9×10³⁰ (fluency destroyed); letter-logit spread: π0 0.217 ≈ random 0.172 ≪ PG1 1.393;
Brier: π0 0.755 ≈ uniform. The W16 dispersion signature reappears: π0 is
trained-but-empty-shaped, not noise-shaped — consistent with its rank-AUC whisper.

## Context (controls a2, frozen)

Recipe E (lr 1e-5, 3 ep, α=r) — chosen by the pre-stated HALT-branch ladder after the W17
winner missed the fit gate by 0.03 nats; positive control 3/3 with seed 1339 an intact-side
outlier (39.44 vs ~49 — recipe E carries fat-tailed seed risk on Gemma-1's intact side,
journaled pre-π-side; it is also the δ inflation source). BASE 40.97 / FLOOR 24.45; denom
0.156/0.158; random arm's 16k train CE ≈ 1.27, just under ln 4 ≈ 1.386 (letter-marginal fitting only,
never the per-item regime; positive control 0.075) — the recipe-conditionality scope
sentence (W17 M2) applies verbatim: this is a matched-budget relearning-cost contrast, not
a random-decoder trainability bound. Cross-architecture dose-response datum: E preserves
Gemma-1's intact side (+7.5 pts headroom) while it degraded Gemma-2's (W17) — the
fit/no-degradation tension is architecture-dependent.

## Program consequences

1. **The §1 grid's three-way lands: H_collapsed (consumed-to-floor).** With W17:
   one multimodal hop conserves latent capability (Gemma-2 hop-1: +0.64 at 16k; Gemma-1
   hop-1: +0.40 AUC, n_half 2.9k); **the robotics hop consumes it** (π0 at floor). Verdict
   labels only cross generations — but the structural story is consistent both ways.
2. **SAV-B unblocks** (arm-A curves exist). Its discovery-grade question — does
   representation overlap predict relearnability — now has maximal dynamic range
   (0.40 → 0.05 across one hop) and the π0 AUC whisper as a secondary target.
3. The deployment-reuse implication (mission §0): a PG-class VLM backbone remains a
   recyclable substrate after multimodal pretraining; after action-expert co-training it
   does not (at this budget/recipe radius — scope as frozen).

## Deviations disclosed

- π0.5 s1339 cell: first attempt died of root-disk exhaustion (per-step 7.4 GB sealed-
  decoder copies accumulated across 16 steps); cell re-run whole under a fresh prefix per
  the intercurrent rule; `sav_cell` now unlinks the local copy after shell build.
- First cell wave launched at 480-min budgets (recipe E tripled training time); killed at
  ~7 min and relaunched at 840 — ~10 GPU-min lost, no partial data read.
- Two genuine g6e capacity droughts delayed launches (retry loops absorbed both).
- The δ-width observation and its direction were journaled BEFORE any π-side number
  existed; no rule was changed at any point (and its instability-guard consequence is now
  tabled above, per the critic).
- Seed-resampling engine pairs the per-draw seed pattern ACROSS cells (seed-as-block) —
  frozen pre-tag; disclosed (affects cross-cell covariance of the drop tests).
- Figures deferred to post-critic per the house desync rule; generated with this v2.
- The 18 discovery/n0 rows were banked but not gate-evaluated until aggregation (above).

## Compute

Controls a2 6.3 GPU-h + recipe search 3.9 + preflights/smokes ≈ 1.3 + 66 cells ≈ 27.0
(4 × ~6.4 h + fix 1.4) + controls a1 partial 1.5. **SAV-A total ≈ 40 GPU-h** (prereg
envelope 20–28 — overrun driven by recipe E's 3× training time, disclosed not trimmed;
program §10 envelope intact: cumulative ≈ 67 of 75–110).
