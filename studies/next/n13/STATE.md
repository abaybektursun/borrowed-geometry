# N13 state

Written 2026-11-05T16:10Z by the offline-gate worker. Nothing has been launched.

**Roster: 0 run, 0 parked, all unrun.** That is 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K
arm runs, R0, R1 and the smoke. No instance is open. No S3 prefix under `results/next_n13/` has been written by this
work.

## Where things stand

- Offline gate: `N13_DRYRUN_OK`, 74 of 74 checks (`studies/next/n13/offline_gate/evidence/checks.json`,
  `studies/next/n13/offline_gate/dryrun_log.txt`). The gate document is
  `studies/next/07_PICKS/N13_OFFLINE_GATE.md`.
- The code is uncommitted in worktree `../interp_research-n13`, branch `n13`. Fable commits named files after review.
- Freeze 1 is not done. There is no tag `n13-freeze-1`, and §0 of the spec has no SHA.

## Open decisions (Fable)

1. The grading rule of §2.4 item 3. As written it fails G-GRADER (392/500 golds equal to themselves). The code uses
   `dollar_both`, which passes. A dated amendment is needed.
2. PC-ART has no room on weights whose neuron scale varies (stand-in J_round 0.718 against the 0.4 rule). As written,
   H_artifact is likely CANCELLED at R1.
3. R1 is not in the R0 launch, because the brief defines R0 as the known number plus the smoke. R1 then runs in the
   S3 launch or in its own launch.

## Exact next action

After review and commit, launch R0 with the command in `N13_OFFLINE_GATE.md` §"The R0 command"
(attempt `s2setup-01`, budget 280 min). Poll `out/r0_known/metrics.json`, `out/smoke_base/base/math500/metrics.json`
and `out/smoke_rl/rl/math500/metrics.json`. Never poll `job.log`.

## Resume steps

1. Read `studies/next/07_PICKS/N13_OFFLINE_GATE.md`.
2. Run the offline gate again. The command is in that document, §"How to rerun".
3. Check that `s3://pg-lineage-769063704696/results/next_n13/s2setup-01/` is empty.
4. Upload `infra/aws_pg/steps/n13_s2setup-01.json` as `steps.json`, then launch.
