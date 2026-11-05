# N13 state

Written 2026-11-05T21:30Z by the third N13 executor. Replaces the 19:00Z version.

**Roster: 0 run, 0 parked, all unrun.** That is 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K arm runs,
R0, R1 and the smoke. Nothing is scored. Spent: 2.906 GPU-h of the 35 GPU-h ceiling
(`infra/aws_pg/operations/2026-11-05_next_n13_r0.md`). Attempt 6's instance `i-0332664b342a35308` was terminated by the head at
21:03:45Z; this executor did not read its state or `pg audit`.

## Where things stand

- **R0, attempts 1 to 5** (`results/next_n13/s2setup-01` to `-05`): none reached olmes generation. Causes and fixes:
  `studies/next/07_PICKS/N13_OFFLINE_GATE.md` §"R0 record, 2026-11-05". Attempt 5 passed every setup gate on the instance.
- **A18 (b)** was approved by the head at 13:00 CST and is in code at `f9e93e903`: `trust_remote_code` false through
  `--model-args`, the generate shim (sha256 `f39d888a…`), the `--limit 20` path check.
- **R0, attempt 6** (`s2setup-06`): the A18 engine works on the instance. The path check passed: exit 0, 20 scored rows per
  subject, primary_score 0.3339 at n = 140 (not read against 40.0), deranged 0.0018, identity equal
  (`studies/next/n13/r0/s2setup-06/r0_known/metrics.json`). But olmes ran at batch size 1: 560 shim calls of 1 prompt, 3,120 s for
  560 generations, 45.3 tokens per second (`studies/next/n13/r0/s2setup-06/path_check_tokens.json`). The full task would have taken
  about 31 hours against a 280-minute allowance. The job's park projection (171.67 min) assumed batching and did not park. The head
  terminated the instance. Record: `N13_OFFLINE_GATE.md` §"R0 attempt 6".
- **A19** (`N13_SPEC.md` §"A19", directed by the head on 2026-11-05) is in code on branch `n13`, in the commit after `f9e93e903`
  whose title starts "n13: A19":
  - `--batch-size auto` in the G-KNOWN command and the path check;
  - the path check also requires a shim call with `n_prompts` ≥ 2 (failing input: batch size 1, exit 4);
  - a projection gate before the full task: path-check wall s / 560 × 20,000 must fit in 0.85 × (allowance − elapsed), else the
    step parks (failing input: the attempt-6 numbers park);
  - `--proj-tok-s` is gone from `r0_known`; the manifest `infra/aws_pg/steps/n13_s2setup-01.json` is regenerated (810 bytes).
- Offline gate after A19: `N13_DRYRUN_OK`, 85 of 85 (`studies/next/n13/offline_gate/rerun_batch/`).
- Freeze 1 is not tagged.

## Open for the head

1. **The A19 rule may park a healthy batched run.** It multiplies the path check's fixed costs (90 s olmes start-up, per-subject
   set-up, the wait for each subject's longest sample at 80 prompts) by 35.7. The executor estimates a batched path check at about
   400 s (an estimate, not a measurement) against a bound of about 365 s. The estimated full task is 45 to 100 min against about
   217 min allowed. A park costs about 0.4 GPU-h and measures the batched path check. Changing the rule is the head's call.
2. **A18 condition 5** said one attempt, then the cause goes to the head. Attempt 7 is the head's decision.
3. **Upload `steps.json` right before the launching try.** The job's elapsed clock starts at that upload
   (`n13_plan.launch_t0`), not at the launch.
4. **`pg audit`** for attempt 6's reaper schedule `pg-reap-i-0332664b342a35308`.

## Exact next action

The head decides attempt 7. The prepared command (not run; `s2setup-07` listed empty at 21:27Z):

```
cd /Users/abaybektursun/projects/interp_research-n13
aws s3 ls s3://pg-lineage-769063704696/results/next_n13/s2setup-07/ --profile fuelos --region us-east-1   # must list nothing
aws s3 cp infra/aws_pg/steps/n13_s2setup-01.json s3://pg-lineage-769063704696/results/next_n13/s2setup-07/steps.json \
    --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_n13/s2setup-07/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n13/s2setup-07 --budget-min 280 --json --detach
```

## Resume steps

1. Read `N13_OFFLINE_GATE.md` §"R0 attempt 6" and `N13_SPEC.md` A19.
2. After a launch, check the uploaded code tarball's hash and its `infra/` against the worktree. Poll
   `out/r0_known/metrics.json` only, never `job.log`.
3. In `out/r0_known/metrics.json`, read `path_check.batched` (largest shim call; it must be 80), `path_check.elapsed_s`,
   `projection` (`projected_full_min`, `fits_min`, `parked`), then `G-KNOWN` (`value`, `pass`, `failing_input`).
4. Then the smoke: throughput, cap C, ten raw examples, the A10 count, the projection with the park order. The read script is
   `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/5fa97882-3e2c-4d6c-9dab-49b9a1604fdb/scratchpad/n13_r0_poll/r0_read.py`,
   checked on the dry-run tree before A19.
