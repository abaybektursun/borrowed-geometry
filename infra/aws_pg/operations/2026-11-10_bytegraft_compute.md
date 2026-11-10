# BYTEGRAFT compute, 2026-11-10: stay on AWS, the G quota as fixed, and the tally of instance-hours and API dollars

Scope: infrastructure and cost only (CLAUDE.md Process 6). The owner's words behind the decision are `studies/bytegraft/HANDOFF.md` §2,
numbers 10 and 11 (2026-11-10): AWS is free while the promotional credits last; Vast.ai would be paid from the owner's own money and is
worth it only if it does what AWS cannot; quota increases are hard to get and tickets are open.

## The decision (the coordinator's, 2026-11-10)

- Stay on AWS, on the credits.
- The quota "Running On-Demand G and VT instances" (`L-DB2E81BA`, us-east-1) is 32 vCPUs (`2026-11-10_g_quota.md`) and is treated as
  fixed. The owner has open tickets; file nothing.
- Prefer g6e.2xlarge (8 vCPUs, 64 GB host memory) where host memory allows: four run at once against two g6e.4xlarge. A job that loads
  S, F and O at once still asks for g6e.4xlarge first (`HANDOFF.md` §8: GPU test run 1 was killed by host memory on a g6e.2xlarge).
- A warm instance that holds the models and serves many small jobs is planned, not built.

## Instance-hours by run

Method (`2026-11-10_bytegraft_tally.py`, inputs and command in its docstring): one row per S3 prefix under
`s3://pg-lineage-769063704696/results/bytegraft/` that holds a `heartbeat.jsonl` (97 prefixes, every one, read 19:55Z). Start: the
first heartbeat line. End: the S3 time of STATUS, or the last heartbeat line where there is no STATUS. Not counted: boot before the
first heartbeat and shutdown after STATUS (about a minute each per run, assumed; `pointer_1` was launched at 19:35Z and wrote its first
heartbeat at 19:35:46Z), and any launch that never wrote a heartbeat. Instance types are not in the heartbeat and are not separated
here; `lease/1` was three t3.large (`2026-11-07_lease.md`).

**Total: 72.36 instance-hours** over 97 prefixes; 54.27 for the 51 runs that started on or after 2026-11-09 UTC, 18.09 before.
By first path part: smoke 32.20, explore 28.55, gpu_smoke 5.21, o_transfer 1.55, lease 1.26, look2 1.11, bake 1.10, r1 0.70,
probe 0.35, pointer 0.32 (running; counted to its heartbeat of 19:55:15Z). The ceiling approved on 2026-11-05 for the first set of
rounds was 200 billed instance-hours (`HANDOFF.md` §2).

| prefix under `results/bytegraft/` | start (first heartbeat, UTC) | end (UTC) | end from | STATUS | hours |
|---|---|---|---|---|---|
| `bake/1` | 11-06 03:18 | 11-06 03:24 | STATUS | `exit=1` | 0.10 |
| `bake/2` | 11-06 04:07 | 11-06 04:13 | STATUS | `exit=1` | 0.10 |
| `bake/3` | 11-06 04:26 | 11-06 04:31 | STATUS | `exit=1` | 0.09 |
| `bake/4` | 11-06 04:41 | 11-06 04:46 | STATUS | `exit=1` | 0.09 |
| `bake/5` | 11-06 04:54 | 11-06 05:00 | STATUS | `exit=1` | 0.10 |
| `bake/6` | 11-06 05:09 | 11-06 05:14 | STATUS | `exit=1` | 0.09 |
| `bake/7` | 11-06 05:24 | 11-06 05:38 | STATUS | `exit=0` | 0.22 |
| `smoke/env/1` | 11-06 05:39 | 11-06 06:03 | STATUS | `exit=0` | 0.39 |
| `smoke/ids/1` | 11-06 05:42 | 11-06 05:47 | STATUS | `exit=0` | 0.08 |
| `smoke/look/1` | 11-06 05:42 | 11-06 05:47 | STATUS | `exit=1` | 0.08 |
| `smoke/profile/1` | 11-06 06:13 | 11-06 06:19 | STATUS | `exit=0` | 0.10 |
| `smoke/look/2` | 11-06 06:28 | 11-06 06:48 | STATUS | `exit=0` | 0.34 |
| `smoke/sandbox/1` | 11-06 06:49 | 11-06 06:53 | STATUS | `exit=1` | 0.07 |
| `smoke/profile/2` | 11-06 06:50 | 11-06 06:56 | STATUS | `exit=1` | 0.11 |
| `smoke/profile/3` | 11-06 06:59 | 11-06 07:04 | STATUS | `exit=1` | 0.08 |
| `smoke/sandbox/2` | 11-06 07:07 | 11-06 07:11 | STATUS | `exit=1` | 0.07 |
| `smoke/t3/script_1` | 11-06 07:26 | 11-06 07:31 | STATUS | `exit=1` | 0.08 |
| `smoke/sandbox/3` | 11-06 07:46 | 11-06 07:50 | STATUS | `exit=0` | 0.08 |
| `smoke/t3/script_2` | 11-06 08:11 | 11-06 08:18 | STATUS | `exit=0` | 0.12 |
| `smoke/t3/script_3` | 11-06 08:36 | 11-06 08:43 | STATUS | `exit=0` | 0.13 |
| `smoke/t3/llm_1` | 11-06 08:53 | 11-06 09:19 | STATUS | `exit=0` | 0.43 |
| `smoke/rate/1` | 11-06 09:24 | 11-06 09:41 | STATUS | `exit=0` | 0.28 |
| `smoke/season_build/1` | 11-06 09:26 | 11-06 09:54 | STATUS | `exit=1` | 0.46 |
| `smoke/season_build/2` | 11-06 09:55 | 11-06 09:58 | STATUS | `exit=1` | 0.05 |
| `smoke/season_build/3` | 11-06 09:59 | 11-06 10:01 | STATUS | `exit=1` | 0.04 |
| `smoke/season_build/4` | 11-06 10:02 | 11-06 10:05 | STATUS | `exit=1` | 0.05 |
| `smoke/rate/2` | 11-06 10:04 | 11-06 10:15 | STATUS | `exit=0` | 0.19 |
| `smoke/season_build/5` | 11-06 10:06 | 11-06 10:10 | STATUS | `exit=1` | 0.06 |
| `smoke/deps/1` | 11-06 10:12 | 11-06 10:16 | STATUS | `exit=1` | 0.07 |
| `smoke/deps/2` | 11-06 10:17 | 11-06 10:23 | STATUS | `exit=1` | 0.09 |
| `smoke/deps/3` | 11-06 10:24 | 11-06 10:28 | STATUS | `exit=1` | 0.07 |
| `smoke/rate/3` | 11-06 10:27 | 11-06 10:45 | STATUS | `exit=0` | 0.30 |
| `smoke/deps/4` | 11-06 10:29 | 11-06 10:36 | STATUS | `exit=0` | 0.11 |
| `bake/v2_1` | 11-06 10:46 | 11-06 10:52 | STATUS | `exit=1` | 0.09 |
| `smoke/season_build/6` | 11-06 10:54 | 11-06 10:54 | STATUS | `exit=1` | 0.01 |
| `bake/v2_2` | 11-06 10:59 | 11-06 11:13 | STATUS | `exit=0` | 0.23 |
| `smoke/season_build/7` | 11-06 11:14 | 11-06 11:19 | STATUS | `exit=0` | 0.09 |
| `smoke/minibank/1` | 11-06 11:22 | 11-06 11:22 | STATUS | `exit=0` | 0.01 |
| `smoke/rehearsal_1/r1a` | 11-06 11:28 | 11-06 11:33 | STATUS | `exit=1` | 0.07 |
| `smoke/rehearsal_1/r1a_2` | 11-06 12:03 | 11-06 12:10 | STATUS | `exit=1` | 0.12 |
| `smoke/rehearsal_1/r1a_3` | 11-06 12:19 | 11-06 19:20 | STATUS | `exit=137` | 7.02 |
| `smoke/rehearsal_1/r1a_4` | 11-06 19:30 | 11-06 22:51 | STATUS | `exit=137` | 3.35 |
| `lease/1/sleep` | 11-07 20:35 | 11-07 21:00 | last heartbeat | `none` | 0.41 |
| `lease/1/compute` | 11-07 20:35 | 11-07 21:00 | STATUS | `exit=0` | 0.42 |
| `lease/1/killloop` | 11-07 20:35 | 11-07 21:00 | last heartbeat | `none` | 0.42 |
| `look2/1/twin` | 11-08 00:53 | 11-08 01:59 | STATUS | `exit=0` | 1.11 |
| `smoke/season_build/8/1` | 11-09 09:04 | 11-09 09:12 | STATUS | `exit=0` | 0.13 |
| `smoke/season_build/10/1` | 11-09 10:05 | 11-09 10:12 | STATUS | `exit=1` | 0.12 |
| `smoke/season_build/9/1` | 11-09 10:05 | 11-09 10:10 | STATUS | `exit=1` | 0.09 |
| `smoke/rehearsal_2/r1a_1` | 11-09 10:08 | 11-09 10:19 | STATUS | `exit=1` | 0.19 |
| `smoke/season_build/10/2` | 11-09 10:14 | 11-09 10:20 | STATUS | `exit=0` | 0.10 |
| `smoke/season_build/11/1` | 11-09 10:38 | 11-09 10:42 | STATUS | `exit=1` | 0.07 |
| `smoke/rehearsal_2/r1a_2` | 11-09 10:43 | 11-09 13:37 | STATUS | `exit=1` | 2.89 |
| `gpu_smoke/1` | 11-09 11:16 | 11-09 12:28 | STATUS | `exit=137` | 1.19 |
| `gpu_smoke/2` | 11-09 13:00 | 11-09 13:42 | STATUS | `exit=0` | 0.70 |
| `gpu_smoke/3` | 11-09 14:10 | 11-09 15:53 | STATUS | `exit=1` | 1.71 |
| `smoke/rehearsal_2/r1a_3` | 11-09 15:03 | 11-09 15:16 | STATUS | `exit=1` | 0.23 |
| `smoke/rehearsal_2/r1a_4` | 11-09 15:39 | 11-09 23:30 | STATUS | `exit=0` | 7.84 |
| `gpu_smoke/4` | 11-09 16:23 | 11-09 16:41 | STATUS | `exit=0` | 0.31 |
| `r1/r1_pre_1` | 11-09 20:59 | 11-09 21:41 | STATUS | `exit=0` | 0.70 |
| `explore/explore_pre_1` | 11-09 21:54 | 11-09 23:25 | STATUS | `exit=0` | 1.52 |
| `gpu_smoke/5` | 11-09 22:27 | 11-09 23:30 | STATUS | `exit=137` | 1.04 |
| `smoke/rehearsal_2/r1b_1` | 11-09 23:39 | 11-10 04:05 | STATUS | `exit=0` | 4.42 |
| `explore/explore_pre_2` | 11-10 00:02 | 11-10 02:02 | STATUS | `exit=0` | 2.01 |
| `explore/matched_1` | 11-10 02:38 | 11-10 03:42 | STATUS | `exit=0` | 1.06 |
| `smoke/rehearsal_2/r2_1` | 11-10 04:06 | 11-10 04:22 | STATUS | `exit=1` | 0.27 |
| `explore/matched_1m_1` | 11-10 04:11 | 11-10 04:16 | STATUS | `exit=1` | 0.08 |
| `explore/matched_1m_2` | 11-10 04:27 | 11-10 04:32 | STATUS | `exit=1` | 0.09 |
| `smoke/rehearsal_2/r2_2` | 11-10 05:22 | 11-10 06:36 | STATUS | `exit=0` | 1.24 |
| `o_transfer/o_transfer_1` | 11-10 05:42 | 11-10 05:56 | STATUS | `exit=0` | 0.22 |
| `explore/m1m_grad_1` | 11-10 06:23 | 11-10 07:26 | STATUS | `exit=0` | 1.05 |
| `explore/m1m_random_1` | 11-10 06:46 | 11-10 07:49 | STATUS | `exit=0` | 1.04 |
| `explore/m1m_lora_svd_1` | 11-10 06:47 | 11-10 07:48 | STATUS | `exit=0` | 1.03 |
| `o_transfer/o_transfer_3` | 11-10 07:56 | 11-10 08:43 | STATUS | `exit=0` | 0.78 |
| `explore/m1m_lora_lr1e-4_1` | 11-10 07:58 | 11-10 09:04 | STATUS | `exit=0` | 1.10 |
| `gpu_smoke/6` | 11-10 08:52 | 11-10 09:00 | STATUS | `exit=1` | 0.13 |
| `explore/m8m_random_ce_1` | 11-10 09:10 | 11-10 10:06 | STATUS | `exit=0` | 0.94 |
| `o_transfer/o_transfer_4` | 11-10 09:12 | 11-10 09:29 | STATUS | `exit=0` | 0.28 |
| `explore/m8m_random_1` | 11-10 09:38 | 11-10 10:42 | STATUS | `exit=0` | 1.07 |
| `explore/m1m_lora_lr3e-4_1` | 11-10 09:39 | 11-10 10:47 | STATUS | `exit=0` | 1.12 |
| `explore/m1m_grad_lr1e-4_1` | 11-10 10:21 | 11-10 11:25 | STATUS | `exit=0` | 1.06 |
| `explore/components_1` | 11-10 10:49 | 11-10 12:49 | STATUS | `exit=0` | 2.00 |
| `explore/m1m_lora_mlp_1` | 11-10 10:58 | 11-10 12:04 | STATUS | `exit=0` | 1.09 |
| `explore/m1m_lora_attn_1` | 11-10 11:33 | 11-10 12:33 | STATUS | `exit=0` | 1.00 |
| `explore/m1m_lora_l8_15_1` | 11-10 11:38 | 11-10 12:38 | STATUS | `exit=0` | 1.00 |
| `explore/m1m_lora_lr3e-5_1` | 11-10 12:20 | 11-10 13:25 | STATUS | `exit=0` | 1.09 |
| `explore/explore_pre_3` | 11-10 12:52 | 11-10 14:35 | STATUS | `exit=0` | 1.70 |
| `gpu_smoke/7` | 11-10 12:53 | 11-10 13:01 | STATUS | `exit=0` | 0.13 |
| `explore/components_2` | 11-10 13:05 | 11-10 14:26 | STATUS | `exit=0` | 1.35 |
| `explore/compress_pre_1` | 11-10 13:15 | 11-10 15:01 | STATUS | `exit=0` | 1.76 |
| `explore/m1m_lora_lr1e-3_1` | 11-10 13:41 | 11-10 14:47 | STATUS | `exit=0` | 1.10 |
| `explore/m1m_lora_fp32_1` | 11-10 14:34 | 11-10 16:23 | STATUS | `exit=0` | 1.81 |
| `o_transfer/o_transfer_5` | 11-10 14:58 | 11-10 15:15 | STATUS | `exit=0` | 0.27 |
| `explore/components_3` | 11-10 15:09 | 11-10 15:19 | STATUS | `exit=0` | 0.18 |
| `explore/components_3b` | 11-10 15:21 | 11-10 16:38 | STATUS | `exit=0` | 1.29 |
| `probe/letters_1` | 11-10 19:19 | 11-10 19:40 | STATUS | `exit=1` | 0.35 |
| `pointer/pointer_1` | 11-10 19:35 | 11-10 19:55 | last heartbeat | `none` | 0.32 |

## API dollars by run

Each editor run's `out/metrics.json` `meter.dollars` (equal to its `out/meter.json` `dollars`), all on key 1:

| run (prefix under `results/bytegraft/`) | dollars | turns |
|---|---|---|
| `smoke/t3/llm_1` | 0.147419 | 9 |
| `r1/r1_pre_1` | 0.2271724 | 11 |
| `explore/explore_pre_1` | 0.726804 | 26 |
| `explore/explore_pre_2` | 1.2311096 | 46 |
| `explore/explore_pre_3` | 1.1950386 | 34 |
| `explore/compress_pre_1` | 0.8371138 | 28 |
| **total** | **4.3646574** | |

Not spend: ten scripted runs started before the metering fix `e59a185b6` carry stand-in meters, 0.014 each for `m1m_grad_1`,
`m1m_random_1`, `m1m_lora_svd_1`, `m1m_lora_lr1e-4_1`, `m1m_lora_lr3e-4_1`, `m8m_random_1`, `m8m_random_ce_1`, 0.018 for `matched_1`
and 0.020 for `smoke/t3/script_2` and `script_3` (0.156 together; `2026-11-10_bytegraft_runs.md` explains). Every later scripted run
reads 0.0. The rehearsal rounds (`smoke/rehearsal_*`) have no meter. Key 1 with the other projects' 10.602: 14.97 spent, unchanged
since `2026-11-10_bytegraft_runs.md`'s afternoon read.

Running at 19:55Z: `pointer/pointer_1` only (heartbeat 19:55:15Z, no STATUS).
