# N22 journal

One line per event, UTC. Spec: `studies/next/07_PICKS/N22_SPEC.md`. Offline gate: `studies/next/07_PICKS/N22_OFFLINE_GATE.md`.
Infrastructure and cost: `infra/aws_pg/operations/2026-11-06_next_n22_score.md`.

## The author's prior (spec §1.4, logged 2026-11-06 before any model output existed), copied here before the first sample check

| quantity | prior |
|---|---|
| ≥ 100 of 1,200 answered at T_15 | 0.80 |
| the interchange control fires (GO) | 0.75 given ≥ 100 |
| H_slot (LENS_M) SLOT_DEPENDENT | 0.20 |
| LENS_U (the paper's protocol) SLOT_DEPENDENT | 0.25 |
| DOM_M SLOT_DEPENDENT (and counts) | 0.35 |
| readout PRESENT for s1 at T_15; for s2 | 0.50; 0.35 |
| READOUT_SINK | 0.30 |
| H_order | SUPPORTED 0.10, CENSORED 0.25, REFUTED_SAME 0.10, REFUTED_CONTRARY 0.05, NOT_RUN 0.50 |
| N25 H_arch: LEARNED on the CKA block statistic | 0.70 |
| I-GRAD bit-identical | 0.90 |
| K0 exact at T_15 | 0.95 |

## Events

- 2026-11-06T15:20Z The head's review: the draft accepted as written (the coarse 0.01 K0 gate at the Blackwell-banked
  points with the fine difference reported against 1.23e-4 and the neighbouring point's bank as failing input; the
  lens-check cosine gate; fp32 readouts with the lens fitted in bf16; the query-position swap; the split third
  launch). Nothing in the draft changes.
- 2026-11-06T15:17:53Z–15:22:46Z Dry run again on HEAD `76fde0751` (`$SP/n22/dry_f1`): `N22_DRYRUN_OK`, 100 checks,
  0 failed (`offline_gate/dryrun_freeze1.log`). `dryrun_summary.json` equal as JSON to the draft's. Four CHECK lines
  differ in a printed value, all PASS: the CKA of unrelated matrices 0.128 → 0.15 and the Laplace kurtosis 2.917 →
  2.989 (draws without a seed in the SCORE checks), the planted noisy I-GRAD repeat's max_rel 0.00731 → 0.00728, the
  stop rule's elapsed 24 → 25 s.
- 2026-11-06T15:23:29Z Annotated tag `n22-freeze-1` (tag object `a877b3390`) on `76fde0751`. Recorded in spec §0.
