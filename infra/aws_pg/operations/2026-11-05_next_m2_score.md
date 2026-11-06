# 2026-11-05 (UTC 2026-11-06) — M2 score, attempt `results/next_m2/score-01`

Study: `studies/next/07_PICKS/M2_SPEC.md` §9.5 S1–S2. Worktree `interp_research-m2`, branch `m2`, HEAD `24c836932`
(the freeze-1 record; tag `m2-freeze-1` on `35ff9d7ce`, whose `infra/` is identical), working tree clean at launch, so
the code tarball `pg` ships equals that commit.

## Launch

| field | value |
|---|---|
| attempt | `score-01` (`results/next_m2/` was empty before the inputs were uploaded) |
| inputs | `results/next_m2/inputs/`: `births.json` and `exemplar_a_t00.npz` … `exemplar_a_t15.npz`; sha256 of all 17 equal to the registry before upload (laptop) and after (downloaded back) |
| instance | `i-0666dc626f797d452` |
| type, AZ, AMI | g6e.4xlarge (1x L40S), us-east-1c, `ami-0cee78ee4b1c24614` (`pg-env-v1`), on-demand |
| tries | 1. `--type g6e.2xlarge,g6e.4xlarge`; the launcher's JSON lists `tried: [g6e.2xlarge, g6e.4xlarge]` and took g6e.4xlarge |
| steps file | `s3://pg-lineage-769063704696/results/next_m2/score-01/steps.json` = `infra/aws_pg/steps/next_m2_score-01.json` (step `score`, job budget 150 min) |
| launch command | `./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_m2/score-01/steps.json" --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_m2/score-01 --budget-min 165 --json --detach` |
| launch UTC (EC2 `LaunchTime`) | 2026-11-06T01:46:12Z |
| reaper deadline | 2026-11-06T04:41:12Z (`pg-reap-i-0666dc626f797d452`) |
| other instance running at launch | `i-05bc3bb26bd3188fd` (g6e.2xlarge, `results/next_n13/s2smoke-09`, launched 01:30:23Z, with a reaper; not M2). `pg audit` before launch: 0 reaper-less, 2 orphan reapers (`pg-reap-i-05e4d5bdfadce9f86`, `pg-reap-i-06445d4b72697db2d`), not from M2 |

## Watch

A laptop loop copied `out/score/m2/metrics.json`, read `STATUS`, the S3 time of `heartbeat.jsonl` and the EC2 state
every 120 s (`scratchpad/m2/poll/poll.log`). It never read `job.log` while the job ran.

| UTC | event (artifact) |
|---|---|
| 01:46:12 | `LaunchTime` |
| 01:48:35 | job started (`metrics.json` → `started_utc`) |
| 01:48:51 | G_SAME, INPUTS, G_CORPUS pass |
| 01:49–01:51 | T_15 download, 14.61 GB in 42.1 s (346.8 MB/s); load 7.8 s |
| 01:51:58 | K0 pass |
| 01:58:42 | T_15 done (elapsed 607 s); measured fixed cost 154.4 s per point, 0.2174 s per window, 9,446 tokens per second |
| 02:00:12 | T_14 G0 pass; download 333.8 MB/s; projection at T_14: 2,282 s remaining, budget 9,000 s (no parking) |
| 02:01:34 | `t14_G_EX` failed; the step exited 1 |
| 02:02:04 | `STATUS` `exit=1` (S3 `LastModified`); `out/pipeline_status.json` → `failed` |
| 02:03:25 | EC2 `shutting-down` (first poll after 02:01:22, when it was `running`) |
| 02:12:21 | EC2 `terminated` (first seen; polled every 15 s from about 02:09) |

## End

- Result: the job stopped on its own gate at T_14 (`t14_G_EX`, p99 relative difference 0.2563 against 0.0444). The
  science record and the cause are in `studies/next/m2/JOURNAL.md` and `studies/next/m2/diag/`. No relaunch: the
  head decides.
- `job.log` copied once after the end, with `STATUS`, `pipeline_status.json`, `heartbeat.jsonl`, `dmon.log` and
  `metrics.json`, to `studies/next/m2/banks/score-01/`. The rank files written at T_15 (`ranks_freeze.jsonl`,
  `ranks_test.jsonl`) and `vectors/t15/` stay on S3 unopened.
- Uptime billed: 01:46:12Z to `shutting-down`, which began between 02:02:04Z and 02:03:25Z: 0.264 to 0.287 h, about
  0.28 GPU-hours (EC2 stops billing at `shutting-down`). Cost at $3.00424 per hour (g6e.4xlarge, `09_PLAN.md`): $0.79
  to $0.86. M2's ceiling is 3.0 GPU-h; 2.7 remain.
- `pg audit` at 02:05:50Z: 1 running (the N13 instance), 4 reapers, 3 orphans, 0 reaper-less. The new orphan is
  `pg-reap-i-0666dc626f797d452`, a one-shot for this terminated instance, due 04:41:12Z. Not removed.
- The job is not acknowledged in the `pg` registry (`pg ack` not run), so `pg reconcile` still shows it as failed.
- Rates measured on this lane: download 333.8–346.8 MB/s (the projection assumed 143–234); forward 9,446 tokens per
  second on the L40S, 2.8 times the banked harvest rate the projection used (3,215–3,334), because this job does no
  all-pole top-K bookkeeping. A relaunch of the same plan would take about 607 s + 2,282 s of job time plus boot
  (`metrics.json` → `projection`), about 0.85–0.9 GPU-h.

# 2026-11-06 — M2 score, attempt `results/next_m2/score-02`: not launched (capacity)

Second executor. Worktree `interp_research-m2`, branch `m2`, HEAD `a7832a82e` (the freeze-1b record; tag
`m2-freeze-1b` on `1584962e0`, whose `infra/` is identical), working tree clean, so the code tarball `pg` packages
equals that commit.

## Before the launch

| field | value |
|---|---|
| `pg ps` / `pg audit` (02:26Z) | one instance running, `i-05bc3bb26bd3188fd` (g6e.2xlarge, N13, not M2, with a reaper); 4 reapers, 3 orphans (including `pg-reap-i-0666dc626f797d452` of score-01), 0 reaper-less |
| prefix | `results/next_m2/` listed `inputs/` and `score-01/` only; `score-02/` was empty |
| inputs | the 17 files of `results/next_m2/inputs/` downloaded to the scratchpad (`m2b/inputs_check02/`): 17 of 17 sha256 equal to `m2_score.BIRTHS_SHA` and `m2.EXEMPLAR_SHA` |
| steps file | `infra/aws_pg/steps/next_m2_score-01.json` (names no attempt) uploaded to `results/next_m2/score-02/steps.json` at 02:27:28Z; downloaded back, byte-equal |
| launch command | `./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_m2/score-02/steps.json" --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_m2/score-02 --budget-min 165 --json --detach` |

## The six tries (the user's capacity rule of 2026-11-05)

Each try is one `pg run`. The launcher tries g6e.2xlarge, then g6e.4xlarge, each in the five subnets and then in an
EC2-chosen AZ (12 `run_instances` calls), and skips capacity errors. Starts were 180 s apart (scratchpad
`m2b/launch/tries.sh`, log `m2b/launch/tries.log`, outputs `m2b/launch/try1.out` … `try6.out`).

| try | start (UTC) | end (UTC) | exit | last error |
|---|---|---|---|---|
| 1 | 02:27:34 | 02:29:37 | 1 | `none of ['g6e.2xlarge', 'g6e.4xlarge'] launchable in any AZ`; last `('g6e.4xlarge', 'InsufficientInstanceCapacity')` |
| 2 | 02:30:34 | 02:32:41 | 1 | the same |
| 3 | 02:33:34 | 02:35:47 | 1 | the same |
| 4 | 02:36:34 | 02:38:58 | 1 | the same |
| 5 | 02:39:34 | 02:41:40 | 1 | the same |
| 6 | 02:42:34 | 02:44:39 | 1 | the same |

All six failed on capacity, so the executor stopped and reported to the head, as the rule says.

## After

- `pg ps` and `pg audit` at 02:45Z: the same N13 instance only; 4 reapers, 3 orphans, 0 reaper-less. No reaper was
  created for M2.
- No EC2 instance carries the tag `s3prefix = results/next_m2/score-02`.
- `results/next_m2/score-02/` holds only `steps.json`. No job wrote there: no STATUS, no metrics.json.
- GPU-hours 0, cost $0. M2 total: about 0.28 GPU-h (score-01) against the 3.0 ceiling; 2.7 remain.
- The error is `InsufficientInstanceCapacity` (AWS capacity), not a vCPU quota: the one running G instance holds 8
  of the 32 G-family vCPUs.
