# HELMHOLTZ SUCCESSOR — result (OUTCOME-BLIND TEMPLATE — filled only from the run artifact)

**Status:** TEMPLATE (pre-unblind). Every `[ ]` below is filled ONLY from
`results/helmholtz_successor/out/metrics.json`; nothing else is a source. Prereg (frozen before the
run): `2026-09-01_helmholtz_successor_prereg.md` @ a81ca4b6. Job code @ 62e25b8e.

## The pair
BEFORE = frozen base gemma-2-2b. AFTER = base + shuffled-label LoRA (rank 16, α 16, n=2000 permuted-
label MMLU auxiliary_train items, lr 5e-6, 1 epoch, seed 1337) — readout-only damage: single-letter
CE toward wrong letters, no content change in the training text.

## Prediction grid (frozen ← prereg; OBSERVED ← metrics.json only)
| metric | H_skill predicted | OBSERVED | verdict |
|---|---|---|---|
| MCQ before → after (drop of margin) | drop > 0.5 | [ ] → [ ] (drop [ ]) | [ ] |
| cloze before → after (drop of margin) | drop < 0.2 | [ ] → [ ] (drop [ ]) | [ ] |
| CKA(before, after) | > 0.9 | [ ] | [ ] |
| CKA plant control | fires (< 0.9) | [ ] | [ ] |
| crosscoder counter (corroboration) | "preserved" (known blind) | [ ] | [ ] |
| frozen adjudication | **H_skill** | [ ] | [ ] |

## Result statements (write AFTER filling the grid; one declarative sentence each)
- Result 1: [ ]
- Result 2: [ ]

## Deviations / notes
- [ ]

## Compute
- [ ] (instance, elapsed, $0-idle confirmation)
