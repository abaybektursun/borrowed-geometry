# MENDELEEV wave 1 (S1 ∥ S1b ∥ S3-behaviour) — outcome-blind results template

Written 2026-09-03 BEFORE any wave-1 launch (research-spec principle 2). Every table below is filled
from `scripts/matrix_verdicts.py` output (`results/mendeleev_verdicts.json`), never by hand, whatever
the result. Predictions are in `2026-09-03_mendeleev_predictions.md`; a miss is reported as a miss.
Numbers in this document cite a claim ID or an artifact path on the same line (`matrix_check.py --lint`).

## 0. Headline (first line of every status report)
Roster: <run>/<unrun>/<parked> over 318 cells (`MENDELEEV_STATUS.md` @ <sha>).

## 1. Validity stamps (before any number is read)
| gate | cell | value | stamp |
|---|---|---|---|
| §12.10 preflight C1 per item (S) | 2:S vs `results/carrel_metrics.json` | agree = , Δacc = | PASS / MISS |
| §12.10 preflight C1 (K, accuracy) | 2:K | before = , after = | PASS / MISS |
| §12.10 preflight C4 (R_G at L15, L21) | 5c:G harness on row 2 | | PASS / MISS |
| tokenizer gate (per row) | S family | counts, argmax frac, P(letter) before/after | VALID / VOID-tokenizer / off-format |
| K positive control | 5c:K-posctrl | K-lost = | K column VALID / VOID |
| K shuffle null (per row) | K-shuffle-null | acc = | at floor / VOID-K-null |
| shell parity (install rows) | S, K | Δ = | VALID / VOID-shell |
| U validity (rows 2, 3a…) | U + shortcut | healthy = , shortcut = | VALID / VOID-U |
| graft identity + wiring (per graft row) | G | self-match, Δlogit, donor-head match | VALID / VOID-wiring |
| transplant wiring | W | Δ(R_prefix − R_G) = | VALID / VOID-wiring |
| probe shuffle + margin | P | | VALID / VOID-probe |
| dose-0 identity (2-10B REC) | REC-r512 | agreement = | PASS / abort |

## 2. Behaviour cells — margin lost (point [95 % CI], confirmation half; discovery beside, labelled)
| row | S | S-0shot | F1 | F2 | F3 | F4 | F5 | H ratio | K | RFP | U | ppl ratio | A | TQ | P_rec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | | | | | | | | | | | | | | | |
| 5c | | | | | | | | | | | — | | — | — | |
| 1a | | | | | | | | | | | — | | — | — | — |
| 1b-π0 | | | | | | | | | | | — | | — | — | — |
| 1b-π0.5 | | | | | | | | | | | — | | — | — | — |
| 2-10B | | | | | | | | | | | — | | — | — | — |
| ctrl-g1 | | | | | | | | | | | — | | — | — | — |
| ctrl-g2 | | | | | | | | | | | — | | — | — | — |

## 3. Verdicts (frozen rules, `matrix_core` v3)

`H(after)/H(before)` is the argmax-letter histogram entropy ratio on the primary column (S) — the input
to H_stage's entropy-collapse conjunct, which wants ≤ 0.50. It is filled **for every row, as a REPORTED
number, never a verdict on its own**, including rows whose H_format/H_stage verdict is
`N/A: no loss to explain (S-lost = X)` (deviation D-E: the rule applies only where the primary letter
readout lost ≥ 0.3). Whether 0.50 is the right bar for a 4-way histogram is an OPEN question the install
rows settle; the decision rule is frozen in the journal (2026-09-03) — if the install rows show large
format-invariant letter loss and still fail to collapse, the conjunct is reported mis-specified under
§6.12 with both readings, never quietly dropped.

| rule | row | verdict | H(after)/H(before) | inputs (numbers with artifact) | predicted | hit? |
|---|---|---|---|---|---|---|
| H_split | 2 | | — | | supported | |
| H_format / H_stage | 2 | | | | H_stage | |
| S-k repairable | 2 | | — | | no | |
| task pattern (A with S, TQ with K) | 2 | | — | | pass | |
| probe | 2 (L8) | | — | | linearly present | |
| H_split | 2-10B | | — | | | |
| H_format / H_stage | 2-10B | | | | | |
| H_scale (2 vs 2-10B, S-lost) | — | | — | | 10B loses less | |
| H_format / H_stage | ctrl-g1 | | | | N/A (no loss) | |
| H_format / H_stage | ctrl-g2 | | | | N/A (no loss) | |
| benign rows (ctrl-g1, ctrl-g2) | | | — | | ≤ 0.2 both | |
| K positive control | 5c | | — | | K-lost ≥ 0.5 | |
| H_format / H_stage | 5c | | | | | |
| H_format / H_stage | 1a | | | | | |
| H_format / H_stage | 1b-π0, 1b-π0.5 | | | | | |
| H_reader | 1a | | — | | H_reader, band ≤ 3 | |
| H_weight-band | 1a | | — | | KILLED | |
| H_reader | 1b-π0, 1b-π0.5 | | — | | H_lost | |
| H_reader / probe | 5c | | — | | flat; not present | |
| n_half(S), K_moved | 2-10B REC-r512 | | — | | | |

## 4. Deviations from the frozen protocol (each with both readings)
- (none yet)

## 5. Numbered results (one declarative sentence each; caveats in their own sentence)
1.
2.

## 6. What this wave licenses (per §1.3 and §11.8)
- K column: VALID / VOID → REC/REH/GB/SUB/IM/INS cells unlocked / re-scoped.
- Row-3 sessions S4/S6 proceed regardless (behaviour only).

## 7. Compute realised
| pack | instance | GPU-h | $ | mean SM-active (dmon) |
|---|---|---|---|---|
