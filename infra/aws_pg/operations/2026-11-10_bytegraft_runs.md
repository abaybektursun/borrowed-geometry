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
