# AMUNDSEN — handoff (rewritten at every wave boundary and before every session end)

**Run / unrun / parked over the full 7-arm roster:** run 0 · unrun 7 · parked 0.
See `amundsen_arms.tsv` for the per-arm state; this file is the resume instruction.

## State at this handoff
- Phase: **frozen and preflighted**. `PREFLIGHT PASS (T3) f85d9fb4` — all three tiers on a real
  GPU against the real base image, including the AMUNDSEN dry-run inside the image.
- AM-6's $0 pre-gate is BANKED: NO-FIT → AM-6 runs (`amundsen_am6_pregate.json`).
- AM-4's substrate is chosen and verified online; its corpus is banked at
  `results/amundsen_inputs/corpus_llama31_70b.npy`.
- Ledger: `amundsen_spend.json` — 0 rentals, $0.00 realized of the $20.00 ceiling.
- Open rentals: none.
- Preflight stamp: `infra/vast/.preflight_pass` — the gate compares its infra/ TREE to HEAD's.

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
