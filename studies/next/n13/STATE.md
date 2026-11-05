# N13 state

Written 2026-11-05T22:10Z by the fifth N13 executor. Replaces the 21:55Z version.

**Roster: 0 run, 0 parked, all unrun.** That is 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K arm runs,
R0, R1 and the smoke. Nothing is scored. Spent: 2.906 GPU-h of the 35 GPU-h ceiling
(`infra/aws_pg/operations/2026-11-05_next_n13_r0.md`). Attempt 6's instance `i-0332664b342a35308` was terminated by the head at
21:03:45Z; this executor did not read its state or `pg audit`.

## Where things stand

- **R0, attempts 1 to 5** (`results/next_n13/s2setup-01` to `-05`): none reached olmes generation. Causes and fixes:
  `studies/next/07_PICKS/N13_OFFLINE_GATE.md` §"R0 record, 2026-11-05". Attempt 5 passed every setup gate on the instance.
- **A18 (b)** was approved by the head at 13:00 CST and is in code at `f9e93e903`: `trust_remote_code` false through
  `--model-args`, the generate shim (sha256 `f39d888a…` then; `1f6ccee3…` since the A19 revision, which changed only its log
  line), the `--limit 20` path check.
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
- **A19 revision** (`N13_SPEC.md` A19 §"Revision, 2026-11-05", the head's brief to the fourth executor) is in code on branch `n13`,
  in the commit after `5c13b1439` whose title starts "n13: A19 revision":
  - projected = F + T / r: T = 20,000 × path-check output tokens / 560, r = output tokens / generation seconds (the summed time
    inside vLLM's `generate`, timed by the shim), F = path-check wall − generation seconds. T / r = 35.7 × generation seconds, so
    the change from the first form is that F is no longer multiplied by 35.7;
  - the shim logs `t_start`, `t_end` and `output_tokens` per call (sha256 `1f6ccee39a8b916dec2ce0f3b950903bc5acad049a55e2f157e3b8c5596526d6`);
  - the elapsed clock reads `started_utc` from `out/pipeline_status.json`, which `pipeline.py` now writes from its own start (the
    `timeout` kill's clock); the `steps.json` upload time no longer counts;
  - registered failing input: the attempt-6 path check parks (1,805.1 min against 238.0 with nothing elapsed); planted 500
    tokens/s goes (165.8 against 218.1; the first form gave 242.1 and parked); 300 tokens/s parks. The slowest path check that
    goes at F = 132 s: 360.7 s of generation, 380.9 tokens/s (`studies/next/n13/offline_gate/rerun_batch2/A19_projection.json`).
- Offline gate after the revision: `N13_DRYRUN_OK`, 87 of 87 (`studies/next/n13/offline_gate/rerun_batch2/`). The R0 manifest is
  unchanged.
- **A19 second revision** (`N13_SPEC.md` A19 §"Second revision, 2026-11-05", the head's brief to the fifth executor) is in code on
  branch `n13`, in the commit after `c8234d852` whose title starts "n13: A19 second revision":
  - the path check runs at `--limit 100` (`n13_known.PATH_LIMIT`): one call of 400 prompts per subject, above vLLM's 256 running
    sequences, 2,800 generations; 100 scored rows per subject; directory `out/r0_known/olmes_limit100`;
  - an early stop: during the path check every poll reads the shim log's first line, and a first call with `n_prompts` < 2 kills
    olmes' process group, records `path_check.early_stop` and `path_check.reason`, and exits 4 (failing input: batch size 1, seen
    0.048 s after the call at a 0.05 s poll in the offline gate); the end assertion (a call with ≥ 2 prompts, 2,800 prompts) is kept;
  - T = Σ_s 4 × size_s × tokens_s / n_s, calls mapped to subjects in olmes' task order, exactly 7 calls asserted;
  - registered failing input: the `s2setup-06` path check parks (1,708.5 min against 238.0). Planted at `--limit 100` with
    `s2setup-06`'s per-subject lengths: 300 tokens/s parks (260.2 against 187.2), 500 goes (157.0 against 200.2), 1,000 goes (79.6
    against 209.9); the slowest rate that goes is 400.7 tokens/s (`studies/next/n13/offline_gate/rerun_batch3/A19_projection.json`).
- Offline gate after the second revision: `N13_DRYRUN_OK`, 89 of 89 (`studies/next/n13/offline_gate/rerun_batch3/`). The R0
  manifest and the shim (sha256 `1f6ccee3…`) are unchanged.
- Freeze 1 is not tagged.

## Open for the head

1. **The larger path check costs time.** Its generation is about 686,930 tokens / r: 22.9 min at 500 tokens/s, 8.8 min at 1,300
   (an estimate from `s2setup-06`'s lengths). The gate parks below about 401 tokens/s, where the full task would leave about 34 min
   of the 280 for the full rescore and the smoke. These use F = 132 s and a 3.5 min rescore, both estimates.
2. **A18 condition 5** said one attempt, then the cause goes to the head. Attempt 7 is the head's decision.
3. **`pg audit`** for attempt 6's reaper schedule `pg-reap-i-0332664b342a35308`.

## Exact next action

The head launches attempt 7. The prepared command, unchanged by both revisions (not run by this executor):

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
3. In `out/r0_known/metrics.json`, read `path_check.batched` (first and largest shim call; both must be 400),
   `path_check.early_stop` and `path_check.reason` if present, `path_check.elapsed_s`, `path_check.shim` (`generate_s`,
   `output_tokens`), `projection` (`per_subject`, `T_full_output_tokens`, `F_fixed_s`, `r_tokens_per_s`, `projected_full_min`,
   `elapsed_min`, `fits_min`, `parked`), then `G-KNOWN` (`value`, `pass`, `failing_input`). Check each subject's
   `projection.per_subject.*.output_tokens` against the sum of `num_tokens` in `olmes_limit100/task-*-predictions.jsonl`. `out/pipeline_status.json` →
   `started_utc` is the clock the elapsed time counts from. The code tarball's shim must have sha256 `1f6ccee3…`.
4. Then the smoke: throughput, cap C, ten raw examples, the A10 count, the projection with the park order. The read script is
   `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/5fa97882-3e2c-4d6c-9dab-49b9a1604fdb/scratchpad/n13_r0_poll/r0_read.py`,
   checked on the dry-run tree before A19.
