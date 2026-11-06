# N13 state

Written 2026-11-06 by the ninth N13 executor (A25 and A26 in code). Replaces the 2026-11-06T03:50Z version of the eighth executor.

**Roster: 2 run (R0, the smoke), 0 parked, the rest unrun.**
- Unrun: 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K arm runs, and R1.
- The smoke is closed: attempt 9's base smoke is complete, and its RL smoke was cut by the hard kill after 142 of 300 answers.
- **Spent: 7.062 GPU-h of the 35 GPU-h ceiling.** That is 5.099 for attempts 1 to 8 plus 1.963 for attempt 9, launch to the
  `terminated` read (`infra/aws_pg/operations/2026-11-05_next_n13_r0.md` §"Attempt 9 as run").
- **Open instances: none.** `i-05bc3bb26bd3188fd` (attempt 9) read `terminated` at about 03:28:11Z.
- Freeze 1 is not tagged: freeze 1 pending the head's lane and ceiling decision; code at the commit that adds this
  line (`git log -1 -- studies/next/n13/STATE.md`).

## Where things stand

- **C = 16,384.** The rule is §2.3 as amended by A17, applied to RL problems 0–19 (A22 item 1). All 20 finished before the kill, so
  no answer the rule reads is cut. 4 of the 20 are longer than 8,192 tokens, and the rule allows at most 1 for C = 8,192
  (`studies/next/n13/r0/s2smoke-09/smoke_analysis.json` → `rl.rule_problems_0_19`).
- **The smoke** (`studies/next/n13/r0/s2smoke-09/`; reading in `JOURNAL.md`, 2026-11-06 03:40Z):
  - base: 153 of 300 right (0.51); mean 2,896.6 output tokens; 33 answers at the cap; 7 empty answers;
  - RL: 131 of the 142 finished right (0.923, a biased subset); L at C over the admitted problems 0–161 is at most 5,498.7 (the 20 cut
    answers at C) and at least 3,964.8.
- **The rate** is r_sat 236.6 output tokens per second (base). r_full is 2,687.0, and the A22 prediction holds: the 128-running steps
  are the opening 15 s. The RL smoke's cut log gives r_sat 304.2.
- **The projection** (`n13_plan`, A24 `prefix`; `studies/next/n13/r0/s2smoke-09/projection.json`): S3 is 21.11 GPU-h. That leaves
  6.83 GPU-h, and S4's first tier alone costs 20.36. Table below.
- **A23 in code** (`N13_SPEC.md` A23): R1's `--delete-stage2` no longer removes base `main`. `N13_DRYRUN_OK` 103 of 103
  (`studies/next/n13/offline_gate/rerun_a23/`).
- **A24 in code** (`--killed rl`): the RL smoke's rate is the base's (flagged).
- **A25 in code** (`N13_SPEC.md` A25, decided by the head 2026-11-06 03:50Z): G-COMPLETE needs a record with n_generated ≥ 1 and a
  finish_reason for every problem; empty text is counted (`n_empty`), not gated. The base smoke passes with `n_empty` 7.
- **A26 in code** (`N13_SPEC.md` A26, decided by the head 2026-11-06 03:50Z): the `Answer:` label may sit inside one markdown emphasis
  pair. On the smoke: base 153 → 177 of 300 right (24 wrong to right, none right to wrong); RL unchanged, 131 of 142
  (`studies/next/n13/amendments/a26_rescore.json`). `N13_DRYRUN_OK` 105 of 105 (`studies/next/n13/offline_gate/rerun_a26/`).

## Projection at C = 16,384 (GPU-h; rate 236.6 tokens/s; L_GSM 940 flagged, not measured; build 5 min per built arm, from the spec)

| launch | A24 `prefix` (the rule; L 5,498.7) | lower bound (estimate; L 3,964.8) | literal `all` (L 10,505.9) |
|---|---|---|---|
| spent before S3 | 7.062 | 7.062 | 7.062 |
| S3 (setup 20 min, R1 75 min, base, rl, zero, id with GSM8K) | 21.11 (allowance 1,647 min) | 17.51 | 32.87: the stop rule refuses |
| cumulative after S3 | 28.17 | 24.57 | 39.93 |
| left for S4 under 35 | 6.83 | 10.43 | −4.93 |
| S4 through P1 (both instances) | 20.36 (cum. 48.53) | 16.76 (cum. 41.33) | 32.12 (cum. 72.05) |
| through P2 | 30.21 (58.38) | 24.80 (49.37) | 47.84 (87.77) |
| through P3 | 47.54 (75.71) | 37.64 (62.21) | 79.88 (119.81) |
| through P4 | 71.81 (99.98) | 55.60 (80.17) | 124.73 (164.66) |
| through P5 | 87.14 (115.31) | 67.33 (91.90) | 151.81 (191.74) |
| through P6 | 101.01 (129.18) | 77.60 (102.17) | 177.44 (217.37) |
| through P7 | 104.48 (132.65) | 80.16 (104.73) | 183.85 (223.78) |
| **the park order cuts at** | **P1** (no tier fits) | **P1** | S3 itself |

Sources: `projection.json`, `projection_estimates.json` → `rows.lower_L`, `projection_all.json`, all in `studies/next/n13/r0/s2smoke-09/`.

- **The context-scaled estimate is the same table.** The brief's factor is 5,513 / the mean context at C. At C = 16,384, the smoke's
  own cap, that is 5,513 / 5,513 = 1.
- Scaling by the RL prefix's estimated context instead (5,563.8 against the base's 5,839.4 by the same estimator) gives a factor of
  1.05 and a rate of 248.3. S3 is then 20.23 GPU-h, and S4 through P1 19.47 (`projection_estimates.json` →
  `rows.rate_scaled_rl_context`).

**S4 manifests by tier** (A24 `prefix`; GPU-h per instance, cumulative, each including its 20 min setup):
- A: P1 10.18, P2 15.10, P3 25.50, P4 35.91, P5 44.30, P6 54.70, P7 54.70.
- B: P1 10.18, P2 15.10, P3 22.04, P4 35.91, P5 42.84, P6 46.31, P7 49.78.

One arm takes 295.4 min with GSM8K and 208.0 without.

## Open for the head

1. **Whether S3 runs as planned.** At the measured rate it fits under 35 GPU-h, but nothing of S4 can follow it. P1 needs 16.8 to
   20.4 GPU-h, and 6.8 to 10.4 would remain. Decode runs 14 to 18 sequences at once, bound by KV-cache reads (KV pool 87,790 tokens).
2. **A24's reading:** `prefix`, the code's default and the manifest's basis, or the brief's literal `all`, under which the stop rule
   refuses S3.
3. A25 and A26 are decided and in code (see above). The smoke's base accuracy under A26 is 0.590, not 0.51; the projection does not
   read accuracy, so it is unchanged.
4. Freeze 1 is not tagged.
5. Carried over: every S3 and S4 arm runs through vLLM's Transformers modeling backend (A21). The n13 venv differs from attempt 5's in
   3 unpinned packages; attempt 9's freeze equals attempts 7 and 8.

## Exact next action (the head's: tag freeze 1, then launch S3)

The manifest is `infra/aws_pg/steps/n13_s3gate-01.json`: 1,625 bytes, sha256
`b133e39b3c09f4315a6d2370cb99a83e0e72521ed5c69ab1aece5be2269a81f3`. It was written by the projection command below, with A24
`prefix`. Its steps:
- `setup --models base,rl,stage2`;
- `r1_rank --delete-stage2`;
- `base`, `rl`, `zero`, `id`, each with `--bench math500,gsm8k --problems 0:500 --cap 16384 --allowance-min 1647 --proj-tok-s
  236.577 --proj-mean-math 5498.67 --proj-mean-gsm 940.0`, and `--proj-load-min` 9.353 (base, rl) or 14.353 (zero, id).

`pg` packages the worktree, so launch from the commit that holds A23 (`b0927d338` or later). `s3gate-01` listed nothing (exit 1) at 03:29:33Z.

```
cd /Users/abaybektursun/projects/interp_research-n13
aws s3 ls s3://pg-lineage-769063704696/results/next_n13/s3gate-01/ --profile fuelos --region us-east-1   # must list nothing
aws s3 cp infra/aws_pg/steps/n13_s3gate-01.json s3://pg-lineage-769063704696/results/next_n13/s3gate-01/steps.json \
    --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_n13/s3gate-01/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n13/s3gate-01 --budget-min 1647 --json --detach
```

Run to its hard kill, S3 would bring N13 to about 7.062 + 1,657 / 60 = 34.7 GPU-h. That is the 1,647 min budget plus the reaper's
10 min.

The projection command that wrote the manifest. Its input is the banked smoke with `smoke_base/steps.jsonl.gz` decompressed in place:

```
cd /Users/abaybektursun/projects/interp_research-n13
cp -R studies/next/n13/r0/s2smoke-09 <scratch>/s2smoke-09 && gunzip <scratch>/s2smoke-09/smoke_base/steps.jsonl.gz
PYTHONPATH=$PWD python3 -m infra.pg.n13_plan --smoke-dir <scratch>/s2smoke-09 --cap 16384 --spent 7.062 --killed rl \
    --out studies/next/n13/r0/s2smoke-09/projection.json --manifest infra/aws_pg/steps/n13_s3gate-01.json
# the literal reading: add --killed-reading all (exit 1, the stop rule; projection_all.json, no manifest)
```

## Resume steps

1. Read `N13_SPEC.md` A23, A24 and A25; `N13_OFFLINE_GATE.md` §"R0 attempt 9"; and `JOURNAL.md` from 2026-11-06 01:30Z.
2. During S3, poll `out/pipeline_status.json`, `out/r1_rank/metrics.json`, `out/<arm>/<arm>/{math500,gsm8k}/metrics.json` and
   `STATUS`. Never poll `job.log`.
3. After `r1_rank`, check `metrics.json` → `stage2_deleted`: `other_snapshots` should list `a81bae42…`, and `refs_removed` is
   expected to be empty, because setup downloads by commit. Check that the `base` step loads.
4. On the laptop after S3: G-HASH, G-COMPLETE (as amended by A25), G-GATE, G-ID, S-BAND, G-GATE-GSM;
   `freeze_thresholds.py`; `thresholds.json`; tag `n13-freeze-2`.
