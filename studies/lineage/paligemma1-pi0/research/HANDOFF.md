# AMUNDSEN — handoff (rewritten at every wave boundary and before every session end)

**Run / unrun / parked over the full 7-arm roster:** run 5 (AM-1, AM-3, AM-4, AM-5, AM-6) ·
running 2 (AM-2 respawned, AM-5b) · unrun 1 (AM-7, blocked on AM-2) · plus AM-1b (exploratory
spectrum-matched control) queued and the AM-6 pre-gate banked. Ledger: `amundsen_arms.tsv`.

## State at this handoff
- Six of seven chartered arms banked plus three riders. AM-2 = INTRINSIC-COST (R/U 1.1035, 3/3
  seed signs, no divergences). Only AM-7 remains.
- AM-7's lrs are filled from AM-2 by the declared criterion (task-loss minimisers):
  unrotated 1e-5, hadamard 3e-6.
- Preflight PASS at `ae38a61e`; stamp installed.

## Exact next action
1. `bash scripts/amundsen_check.sh`
2. `cd infra/vast && python3 controller.py plan manifests/am7_evals.json` then `rent`.
3. `collect_amundsen.py am7` → `analysis_amundsen.py am7` → `figures_amundsen.py am7`.
4. Closeout: `amundsen_registry.py`, fill `2026-08-19_amundsen_result.md`, reconcile spend,
   then the result-review skill.

## Resume rules
- Per-cell S3 markers make a re-rent resume: it redoes at most one cell.
- A science failure (traceback in job.log) never auto-respawns — fix the bug, re-rent.
- Anything not banked on S3 did not happen.
