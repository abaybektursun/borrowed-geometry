# BYTEGRAFT jobs of 2026-11-10 morning (UTC): lifecycle and the key-1 record

Scope: infrastructure and cost only (CLAUDE.md Process 6). The results are in `studies/bytegraft/JOURNAL.md`, 2026-11-10.

**Finished jobs** (first and last line of each prefix's `heartbeat.jsonl`, and its STATUS):

| prefix under `s3://pg-lineage-769063704696/results/bytegraft/` | heartbeat (UTC) | STATUS | API calls |
|---|---|---|---|
| `explore/m1m_lora_lr1e-4_1` (g6e.4xlarge `i-023412296e9d4d944`, `2026-11-10_g_quota.md`) | 07:58:07 to 09:04:02 | `exit=0` | none, script backend |
| `gpu_smoke/6` | 08:52:36 to 09:00:11 | `exit=1` (one test's assertion, `tool.fit_terms`; not an instance fault) | none |
| `o_transfer/o_transfer_4` | 09:12:59 to 09:29:34 | `exit=0` | none |

The instance types of the last two were not read here (this note was written with S3 reads only).

**Running at 09:53Z** (heartbeat 09:53Z, no STATUS): `explore/m1m_lora_lr3e-4_1`, `explore/m8m_random_1`, `explore/m8m_random_ce_1`.

**API dollars.** None of the finished jobs called the API. `m1m_lora_lr1e-4_1` ran at `9872f2123`, before the metering fix `e59a185b6`,
so its `out/meter.json` reads $0.014 and its `out/spend_row.md` holds a key-1 row; both price the script backend's stand-in replies and
are not spend.

**Key 1.** $12.93 spent, $187.07 left at list prices: 10.602 (`infra/operations/anthropic-direct/2026-11-01_dollars.json`) plus the four
BYTEGRAFT API runs, each from its own `out/meter.json` `dollars`: `smoke/t3/llm_1` 0.147419, `r1/r1_pre_1` 0.2271724,
`explore/explore_pre_1` 0.726804, `explore/explore_pre_2` 1.2311096, together 2.3325. `infra/operations/credits/ANTHROPIC_KEYS.md`
says the same ($12.93, $187.07, 2.333 together). One value there is stale: its 2026-11-10 note row gives `m1m_lora_lr1e-4_1`'s
stand-in meter as 0.008; the finished run's `out/meter.json` reads 0.014. The row was committed at 08:57Z (`e59a185b6`), before the
run ended at 09:04Z, which is the likely reason. It is not spend either way, and no total changes.

## Afternoon (UTC), read at 15:36Z

Finished jobs (first and last line of each prefix's `heartbeat.jsonl`, and its STATUS; instance types not read unless named):

| prefix under `s3://pg-lineage-769063704696/results/bytegraft/` | heartbeat (UTC) | STATUS | API |
|---|---|---|---|
| `explore/m1m_lora_lr3e-5_1` | 12:20:05 to 13:25:42 | `exit=0` (the heartbeat gap seen at 13:07Z closed by itself) | none |
| `gpu_smoke/7` | 12:53:49 to 13:01:40 | `exit=0` | none |
| `explore/explore_pre_3` | 12:52:50 to 14:35:03 | `exit=0` | key 1, $1.195 |
| `explore/components_2` | 13:05:25 to 14:26:26 | `exit=0` | none |
| `explore/compress_pre_1` | 13:15:29 to 15:01:16 | `exit=0` | key 1, $0.837 |
| `explore/m1m_lora_lr1e-3_1` | 13:41:26 to 14:47:33 | `exit=0` | none |
| `o_transfer/o_transfer_5` (g6e.4xlarge `i-0e83bd99846ab8058`) | 14:58:48 to 15:15:06 | `exit=0` | none |
| `explore/components_3` (g6e.2xlarge `i-0eb5563e534ad4b8c`) | 15:09:05 to 15:19:38 | `exit=0`, but nothing done: every scripted step failed; about 0.3 instance-hours | none |

`components_3` exited 0 because the script backend ran on past failed steps; since this note the backend stops at the first failed step
and exits 1, and `launch_editor.sh refit` refuses the `BG_SETS` that run used (`JOURNAL.md` 2026-11-10, `o_transfer_5` entry).

Running at 15:36Z (heartbeat 15:35Z, no STATUS): `explore/m1m_lora_fp32_1` (g6e.2xlarge `i-04b4ab178786e77cc`, up 14:33Z) and
`explore/components_3b` (heartbeat from 15:21:47Z).

**Key 1:** $14.97 spent, $185.03 left at list prices: the morning's $12.93 plus `explore_pre_3` 1.195 and `compress_pre_1` 0.837, each from
its `out/meter.json`; both rows are in `infra/operations/credits/ANTHROPIC_KEYS.md`.

