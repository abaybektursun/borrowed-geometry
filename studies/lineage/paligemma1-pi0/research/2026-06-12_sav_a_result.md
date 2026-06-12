# SAV-A — savings along gemma-2b → PG1 → π0 → π0.5: result (single aggregation, frozen rules)

> **Status: RESULT v1 (pre result-critic).** Prereg: `2026-06-11_sav_a_prereg.md`, frozen tag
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
examples), while π0 and π0.5 relearn no better than a random decoder at every ladder point
(both never cross 0.5 in 2,000/2,000 draws; π0−π0.5 ≈ 0). The collapse is at hop 2, not a
gradual fade — and the pre-registered co-fire branch (monotone-decline-to-floor) is exactly
the pattern that fired.

## Ladders (confirmation half, seed-mean S_recover)

PG1: −0.05 (256) → 0.25 (1k) → **0.65** (4k) → **0.81** (16k).
π0: 0.01 → 0.05 → 0.09 → 0.15. π0.5: similar, lower. Random: the zero of the scale.
(π0's 16k point sits at 0.15 raw S but its curve-AUC vs random is ns — the ladder's small-n
points are floor-level and the 16k edge is inside seed+item noise under the frozen family.)

## Equivalence-leg honesty (the δ-width disclosure cashes out)

The H_collapsed level legs (T2, T3) require CI ⊂ ±δ_AUC = 0.448 — wide, per the pre-π-side
disclosure (a positive-control seed outlier inflates the frozen pooled-max δ). **The wide
band does no load-bearing work here:** the observed CIs are [−0.014, 0.106] and
[−0.046, 0.066] — they would fit inside a band of ±0.11, four times tighter. The collapse
verdict is robust to any reasonable δ. (Qualified-weight labeling still applies as frozen.)

## Secondary (labeled; binding seed 1337; never verdict-bearing)

rank-AUC vs random @ 16k: PG1 **+0.108** (p 0.001, BH ✓); **π0 +0.0169 (p 0.002, BH ✓)**;
π0.5 +0.0098 (p 0.056, ns). The π0 whisper is the W16 lesson one level down: a
BH-significant rank-level residue under an accuracy-collapsed verdict — reported as the
dissociation footnote, single-seed, no verdict rides on it. SAV-B's representation-
prediction question now has a natural target.

## Context (controls a2, frozen)

Recipe E (lr 1e-5, 3 ep, α=r) — chosen by the pre-stated HALT-branch ladder after the W17
winner missed the fit gate by 0.03 nats; positive control 3/3 with seed 1339 an intact-side
outlier (39.44 vs ~49 — recipe E carries fat-tailed seed risk on Gemma-1's intact side,
journaled pre-π-side; it is also the δ inflation source). BASE 40.97 / FLOOR 24.45; denom
0.156/0.158; random arm's 16k train CE ≈ 1.27 ≥ ln 4 — the recipe-conditionality scope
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
  existed; no rule was changed at any point.

## Compute

Controls a2 6.3 GPU-h + recipe search 3.9 + preflights/smokes ≈ 1.3 + 66 cells ≈ 26
(4 × ~6.4h + fix 1.4) + controls a1 partial 1.5. **SAV-A total ≈ 39 GPU-h** (prereg
envelope 20–28 — overrun driven by recipe E's 3× training time, disclosed not trimmed;
program §10 envelope intact: cumulative ≈ 66 of 75–110).
