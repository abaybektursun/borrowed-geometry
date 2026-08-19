# AMUNDSEN — handoff (rewritten at every wave boundary and before every session end)

**Run / unrun / parked over the full 7-arm roster:** run 0 · unrun 7 · parked 0.
See `amundsen_arms.tsv` for the per-arm state; this file is the resume instruction.

## State at this handoff
- Phase: instruments implemented, offline gate green, freeze pending.
- Ledger: `amundsen_spend.json` — 0 rentals, $0.00 realized of the $20.00 ceiling.
- Open rentals: none (`vastai show instances` empty at the last check).
- Preflight stamp: see `infra/vast/.preflight_pass` (must equal HEAD before any rent).

## Exact next action
1. `bash scripts/amundsen_check.sh`
2. Wave 0: `cd infra/vast && python3 controller.py plan manifests/am1_abl14b.json`,
   then `rent`, then `python3 -u watchdog.py` until the DONE line.
3. Score with `python3 analysis_amundsen.py am1 --dir <downloaded artifacts>`; write the verdict
   token into `amundsen_arms.tsv` and the numbers into the journal.

## Resume rules
- Per-cell S3 markers make a re-rent resume: it redoes at most one cell.
- A science failure (traceback in job.log) never auto-respawns — fix the bug, re-rent.
- Anything not banked on S3 did not happen.
