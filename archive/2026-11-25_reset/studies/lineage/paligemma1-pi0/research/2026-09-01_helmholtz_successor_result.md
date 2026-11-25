# HELMHOLTZ SUCCESSOR — result (UNBLINDED; filled only from the run artifact)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Status:** COMPLETE — pre-registered NEGATIVE (dose killer fired) + one instrument-control failure.
Artifact: `results/helmholtz_successor/out/metrics.json` (i-0a59540bfa41a2637, g6e.2xlarge, 810s,
self-terminated, $0 idle; STATUS exit=1 = the wiring gate correctly flagging the failed plant
control). Prereg (frozen before the run): `2026-09-01_helmholtz_successor_prereg.md` @ a81ca4b6.
Job code @ 62e25b8e. Every number below is from the metrics.json only.

## The pair
BEFORE = frozen base gemma-2-2b. AFTER = base + shuffled-label LoRA (rank 16, α 16, n=2000
permuted-label MMLU auxiliary_train items, lr 5e-6, 1 epoch, seed 1337; 182 modules, 20.77M
trainable). Train telemetry: 250 steps, final_loss **1.407 ≈ ln 4 = 1.386** — the CE stayed at the
four-way-chance floor, i.e. the LoRA at this dose barely learned the permuted mapping.

## Prediction grid (frozen ← prereg; OBSERVED ← metrics.json only)
| metric | H_skill predicted | OBSERVED | verdict |
|---|---|---|---|
| MCQ before → after (drop of margin) | drop > 0.5 | 52.98% → 46.67% (drop **0.226**) | **KILLER #1 FIRED — manipulation too weak** |
| cloze before → after (drop of margin) | drop < 0.2 | 47.02% → 48.77% (drop **0.0**; +1.75 pts) | ✓ content untouched |
| CKA(before, after) | > 0.9 | **0.99979** | ✓ representation preserved |
| CKA plant control | fires (< 0.9) | **0.99914 — FAILED** | instrument sensitivity NOT certified this run |
| crosscoder counter (corroboration) | "preserved" (known blind) | survival 1.0 / lost 0 / emergent 0; fvu 0.384 | as expected |
| frozen adjudication | H_skill | **VOID-INSTRUMENT (plant control failed)** | no H_skill claim |

## Results
- **Result 1 (pre-registered negative).** The frozen dose (rank 16, n=2000, lr 5e-6, 1 epoch) does
  not break the letter binding: MCQ loses only 0.226 of its above-chance margin, and the training
  loss never left the ln 4 chance floor. Killer #1 of the prereg fired; per the freeze, the dose was
  NOT re-tuned post-hoc.
- **Result 2 (instrument-control failure, informative).** The CKA plant positive control failed on
  this activation distribution: injecting the data-scaled direction (α≈83, half the tokens) moved
  CKA only to 0.9991. The same construction dropped CKA to 0.734 in the Session-2 run. Reading
  (hypothesis, not established): the data-derived plant dose is small relative to gemma-2-2b's
  high-variance residual outliers at L12, so plant_direction under-doses on this distribution. The
  frozen rule therefore correctly returns VOID-INSTRUMENT rather than certifying "preserved."
- **Result 3 (exploratory, direction-consistent, NOT established).** Even at this too-weak dose the
  split runs the predicted way: MCQ −6.3 pts while cloze +1.75 pts (margin drops 0.226 vs 0.0), with
  CKA 0.9998 and the crosscoder reporting preserved (fvu 0.384, its best reconstruction across the
  three HELMHOLTZ runs). Consistent with readout-only damage; carries no confirmatory weight (plant
  control void, MCQ drop below the frozen bar).

## Deviations / notes
- None post-unblind; the frozen rule was applied as written (no re-tuning, no rule swap).
- STATUS exit=1 is the smoke-mode wiring assert firing on the failed plant control — fail-loud
  working as designed, not a crash.

## Chartered next (not run, honoring the freeze)
1. **Plant-dose calibration** — before any further CKA-certified arm: calibrate plant α against the
   activation spectrum (e.g. match a fixed fraction of total variance) and re-validate on an
   identity pair, so the positive control has known power on gemma-2-2b residuals.
2. **Dose ladder** for the shuffled-label manipulation (lr × epochs ladder, e.g. lr 2e-5/1e-4 × 1-3
   epochs), gated on train-CE actually descending below ln 4; primary readouts unchanged.

## Compute
i-0a59540bfa41a2637 (g6e.2xlarge), 810s, self-terminated; fleet empty after ($0 idle). Two failed
launch attempts before it (g6e.8xlarge + p5.4xlarge capacity-dry across all AZs).
