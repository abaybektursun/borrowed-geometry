# AMUNDSEN — handoff (rewritten at every wave boundary and before every session end)

**Run / unrun / parked over the full 7-arm roster:** run 1 (AM-1) · unrun 6 · parked 0.
Plus the AM-6 pre-gate, banked. See `amundsen_arms.tsv`; this file is the resume instruction.

## State at this handoff
- Wave 0 COMPLETE. AM-1 banked: frozen token VOID-INSTRUMENT (planted clause), substantive
  result E/C = 4.96x — deleting core32 is ~5x cheaper than an energy-matched random subspace.
- Ledger: `amundsen_spend.json` — 1 rental, **$0.16** realized of the $20.00 ceiling.
- Open rentals: none.
- Preflight: re-run after every infra/ commit; the gate compares the stamped commit's infra/
  TREE to HEAD's, so journal-only commits do not invalidate it.

## Exact next action — WAVE 1 (three concurrent rentals)
1. `bash scripts/amundsen_check.sh`
2. `cd infra/vast` then, for each of `am2_lrsweep`, `am3_softread`, `am4_llama70b`:
   `python3 controller.py plan manifests/<m>.json` then `rent`.
3. One `python3 -u watchdog.py` covers all three.
4. Per arm: `python3 collect_amundsen.py <arm> --dir <d>` →
   `python3 analysis_amundsen.py <arm> --dir <d>` → `figures_amundsen.py <arm> --dir <d>`
   → verdict token into `amundsen_arms.tsv`, numbers into the journal.

## Wave 2 (after wave 1)
- AM-7's manifest carries a PLACEHOLDER lr pair (1e-05 / 1e-05). Fill both from AM-2's
  best-of-lr verdict BEFORE renting it, then re-preflight (manifest change = infra change).
- AM-5 and AM-6 are ready as written; AM-6 is unblocked (pre-gate NO-FIT).

## Resume rules
- Per-cell S3 markers make a re-rent resume: it redoes at most one cell.
- A science failure (traceback in job.log) never auto-respawns — fix the bug, re-rent.
- Anything not banked on S3 did not happen.
