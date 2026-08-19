# AMUNDSEN — handoff (closeout)

**Run / unrun / parked over the full 7-arm roster: run 7, unrun 0, parked 0.** Plus three riders
(AM-6's $0 pre-gate, AM-5b's pre-authorised continuation, AM-1b's exploratory spectrum-matched
control) and two free curiosity analyses. Ledger: `amundsen_arms.tsv`.

## Verdict tokens
AM-1 VOID-INSTRUMENT (planted clause) · AM-1b FINDING-SURVIVES · AM-2 INTRINSIC-COST ·
AM-3 AMBIGUOUS (magnitude reading carries it) · AM-4 AMBIGUOUS (replicates in kind) ·
AM-5 AMBIGUOUS-EXTEND → AM-5b (extension consumed; windowed tracker at parity) · AM-6 REAL ·
AM-6 pre-gate NO-FIT · AM-7 TRANSIENT-ONLY.

## State
- Spend **$8.29 of the $20.00 ceiling**, 10 rentals, reconciled to vast invoices.
- No live rentals; no live EC2; the Lambda reaper stays armed on its 5-minute schedule.
- Freeze tag `amundsen-freeze-v1.0` (`f07c63a0`, 2026-08-19T05:35:45Z).

## What is left
1. The result-review skill over this program's artifacts.
2. Propagate: queue items 4/5/6/7/10/11/12 return as DONE entries with their verdicts; the
   programs registry gets one AMUNDSEN line; the forward items in the result doc get charters.
3. The security item in the result doc (credentials in pre-existing S3 build logs) is the owner's
   call: rotate, scrub, or accept.

## Resume rules
- Per-cell S3 markers make a re-rent resume: it redoes at most one cell.
- A science failure (traceback in job.log) never auto-respawns — fix the bug, re-rent.
- Anything not banked on S3 did not happen.
