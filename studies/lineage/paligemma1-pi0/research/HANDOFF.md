# AMUNDSEN — handoff (rewritten at every wave boundary and before every session end)

**Run / unrun / parked over the full 7-arm roster:** run 5 (AM-1, AM-3, AM-4, AM-5, AM-6) ·
running 2 (AM-2 respawned, AM-5b) · unrun 1 (AM-7, blocked on AM-2) · plus AM-1b (exploratory
spectrum-matched control) queued and the AM-6 pre-gate banked. Ledger: `amundsen_arms.tsv`.

## State at this handoff
- Verdict tokens so far: AM-1 VOID-INSTRUMENT (planted clause) · AM-3 AMBIGUOUS (magnitude reading
  carries it) · AM-4 AMBIGUOUS (replicates in kind at L3) · AM-5 AMBIGUOUS-EXTEND · AM-6 REAL.
- Spend: **$2.70** realized of the $20.00 ceiling over 6 rentals (`controller.py ledger`).
- Live: `am2_lrsweep` (48086455) — took 48 min to load (one poll short of the wedge kill; the
  generous LOAD_KILL_POLLS=25 was correct) and is now running its 9 cells.
- Preflight stamp covers HEAD's infra tree.

## Exact next action
1. AM-5b: `cd infra/vast && python3 controller.py plan manifests/am5b_cont5000.json` then `rent`.
2. When AM-2 completes: `collect_amundsen.py am2` → `analysis_amundsen.py am2` → read `best_lr`
   per gauge → write BOTH into `manifests/am7_evals.json` (`lrs`) → commit → `launch_preflight.sh`
   → rent AM-7.
3. Closeout: fill `2026-08-19_amundsen_result.md`, the §11 grid, reconcile spend, then the
   result-review skill.

## Resume rules
- Per-cell S3 markers make a re-rent resume: it redoes at most one cell.
- A science failure (traceback in job.log) never auto-respawns — fix the bug, re-rent.
- Anything not banked on S3 did not happen.
