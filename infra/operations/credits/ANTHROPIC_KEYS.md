# Anthropic API keys: what each one has left — read before any call that spends

Two keys, two Console organizations, two separate $200 credits. Both live in `~/.config/interp_research/keys.env`
(mode 600, outside every repo, not sourced by the login shell). Never copy a key into a repo file, a journal, a
log or a command that is recorded. Load the file inside the command only:

```bash
set -a; . ~/.config/interp_research/keys.env; set +a          # inside the command, never in the login shell
python -m infra.pg.neurons_llm run-batch ...                   # uses ANTHROPIC_API_KEY (key 1)
ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY_2" python -m infra.pg.neurons_llm run-batch ...   # key 2
```

## Balance per key, as of 2026-11-01 14:50 CST

| key (variable in keys.env) | Console org | credit | expires | spent | remaining | how the spend was read |
|---|---|---|---|---|---|---|
| key 1, `ANTHROPIC_API_KEY` | `fuelos`, id `98b07913-002d-4b19-a389-a9264f85c4c8` | $200.00 promotional, granted 2026-10-12; monthly spend limit $200 | 2026-11-15 UTC | **$14.97** (2026-11-10 15:01Z) | **$185.03** | list prices, the spend log below: 10.602 (`infra/operations/anthropic-direct/2026-11-01_dollars.json`) plus the six BYTEGRAFT API runs, each read from its own `out/meter.json`: `smoke/t3/llm_1` 0.147, `r1/r1_pre_1` 0.227, `explore/explore_pre_1` 0.727, `explore/explore_pre_2` 1.231, `explore/explore_pre_3` 1.195, `explore/compress_pre_1` 0.837 (4.365 together), and the liveness check (< 0.001); scripted runs cost nothing (note of 2026-11-10 below); the Console's own figure has not been read |
| key 2, `ANTHROPIC_API_KEY_2` | "Mandy's Individual Org", id `52ebd443-021d-4184-b1c7-fb483f272064` | $200 per the user's message of 2026-11-01; `WATCH.md` row of 2026-11-01: $200 added 2026-10-16, Ultra plan renewed 2026-11-01 | the 2026-10-16 grant expires 2026-11-04; the renewal's grant and expiry are unconfirmed | **$9.22** (REUSE judge batches: v1 $1.881, v2 $0.876, Phase 0 $1.022 + $0.263, 2026-11-01; INSTRUMENTS E0 $2.980, E0b $0.122 and E3r $2.084, 2026-11-03) | **$190.78** per the user's $200, unverified | usage log `studies/reuse/results/amend2/judge/explain/responses/reuse2-judge.usage.jsonl` at Batch list prices; the Console figure not read |

**Total remaining across both keys: $379.50** (2026-11-04 14:15 CST: $380.18 less the MECHANICS reader batch's $0.68 on key 2; key 1 $189.40, key 2 about $190.10) (user, 2026-11-01 15:31 CST: "almost 400 total, spread across two API
keys"; key 2 is the one in "Mandy's Individual Org"). Spend key 2 first if its expiry turns out to be 2026-11-04.

Both keys were checked 2026-11-01 14:47 CST: `GET /v1/models` returns 200 with each, `GET /v1/organizations/me`
returns the org above. **Neither key can read its balance or spend from the API**: `GET /v1/organizations/cost_report`
returns 401 "The Admin API requires an Admin API key or an organization-scoped API key" for both. The Console billing
page is the only authority for the balance; the usage logs are the repo's running count between reads of that page.

## Rule for every agent that spends

1. Read this file. Estimate the run's dollars before submitting (`cost_calc.py` unit costs; Batch × 0.5), and check that
   the estimate fits the remaining amount and lands before the expiry of the key it will use.
2. Spend goes through `infra/pg/neurons_llm.py` only, so every billed reply lands in `responses/<batch>.usage.jsonl`;
   `analyze.py usage --explain ROOT --batches B1,B2` (in `infra/operations/anthropic-direct/`) turns those rows into
   dollars.
3. After the run, append one row to the spend log below and move the balance table above. The usage rows do not
   record which key answered, so the row here is the only record of which key paid.

## Spend log, one row per run

| date (CST) | key | run / record | dollars | remaining on that key after |
|---|---|---|---|---|
| 2026-11-01 | key 1 | anthropic-direct stages B, C, C4 (`2026-11-01_RUN.md`, `2026-11-01_dollars.json`) | 10.602 | 189.40 |
| 2026-11-01 | key 1, key 2 | REUSE study (`studies/reuse/`) | 0 | 189.40, 200 |
| 2026-11-01 16:21 CST | key 2 | REUSE amendment 2 judge batch `msgbatch_01PcBSZxvCR6ifVzmY7rvqtR`, 210 requests, Sonnet 5.5 Batch effort high (`studies/reuse/results/amend2/judge/manifest.json`) | **1.881** (usage log at Batch list prices, `analyze.py usage`; estimate was 2.69) | 198.12 |
| 2026-11-01 17:23 CST | key 2 | REUSE amendment 2 judge batch v2 (exploratory) `msgbatch_01Kwsibkz82Lk1K8hSwmy8ey`, 210 requests, 64/16 window, Sonnet 5.5 Batch effort high (`studies/reuse/results/amend2/judge_v2/manifest.json`) | **0.876** (usage log at Batch list prices; estimate was 0.77–1.52) | 197.24 |
| 2026-11-01 19:41 CST | key 2 | SPEC3 Phase 0 Stage 1 coherence batch `reuse3-coherence`, 468 requests, Sonnet 5.5 Batch effort high (`studies/reuse/results/phase0/coherence/manifest.json`) | **1.022** (usage log at Batch list prices; estimate was 1.08) | 196.22 |
| 2026-11-01 19:52 CST | key 2 | SPEC3 Phase 0 Stage 2 relatedness batch `reuse3-relatedness`, 62 requests (`studies/reuse/results/phase0/relatedness/manifest.json`) | **0.263** (usage log at Batch list prices; estimate was 0.25) | 195.96 |
| 2026-11-02 | none | REUSE SPEC4 birth (`studies/reuse/SPEC4_birth.md`): no API call; the literature search and the reads ran on Claude Code subagents | 0 | 189.40, 195.96 |
| 2026-11-03 15:19 CST | key 2 | INSTRUMENTS E0 coherence batch `msgbatch_01MsRjdxADY7jNnEBCRpyj1g`, 1,187 requests, Sonnet 5.5 Batch effort high (`studies/instruments/results/e0/manifest.json`; usage log `results/e0/explain/responses/inst0-coherence.usage.jsonl`) | **2.980** (`analyze.py usage`: 2,110,611 prompt tokens, 148 output tokens per call; estimate was 2.98) | 192.98 |
| 2026-11-03 16:06 CST | key 2 | INSTRUMENTS E0b reader retest `msgbatch_01MjceR47MLSTU5ibYvsKwcj`, 60 requests, Sonnet 5.5 Batch effort high (`studies/instruments/results/e0b/manifest.json`; usage log `results/e0b/explain/responses/inst0b-retest.usage.jsonl`) | **0.122** (`analyze.py usage`: 92,673 prompt tokens, 96 output tokens per call; estimate was 0.14) | 192.86 |
| 2026-11-03 16:39 CST | key 2 | INSTRUMENTS E3r reader batch on driver-defined sets `msgbatch_015vQ2gtRmcacDZxsegzAAyU`, 798 requests, Sonnet 5.5 Batch effort high (`studies/instruments/results/e3r/manifest.json`; usage log `results/e3r/explain/responses/inst3r-coherence.usage.jsonl`) | **2.084** (`analyze.py usage`: 1,472,407 prompt tokens, 153 output tokens per call; estimate was 2.06) | 190.78 |
| 2026-11-04 10:22 CST (16:22Z) | key 1, key 2 | liveness check: one 5-token Messages request per key (18 in, 4 out); both HTTP 200, both /v1/models 200; a 200 shows the org can still pay, not which balance paid; key 2's grant was due to expire 2026-11-04 and may still lapse later in the day | < 0.001 each | 189.40, 190.78 |
| 2026-11-04 14:08 CST (20:08Z) | key 2 | MECHANICS reader batch `msgbatch_016QtFBDccM1WxFooAts5bRA`, 240 requests, Sonnet 5.5 Batch effort high (`studies/mechanics/results/screen/1/reader/manifest.json`; usage log `reader/explain/responses/mech-coherence.usage.jsonl`: 464,616 prompt, 42,593 completion tokens) | 0.68 | 189.40, about 190.10 |
| 2026-11-06 03:19 CST (09:19Z) | key 1 | BYTEGRAFT coordination scout `scout_1`, 9 turns, Opus 5.5 effort high, smoke words, kernel limit 1,200 s (`results/bytegraft/smoke/t3/llm_1/`; usage log `explain/responses/scout_1.usage.jsonl`) | **0.147** (list prices, usage log, not a Console read) | 189.25 |
| 2026-11-09 15:41 CST (21:41Z) | key 1 | BYTEGRAFT R1 preflight `r1_pre_1`, 11 turns, Opus 5.5 effort high, limits $2, 10 turns, 1,800 kernel s (`results/bytegraft/r1/r1_pre_1/`; usage log `explain/responses/r1_pre_1.usage.jsonl`); one g6e.2xlarge, heartbeat 20:59:10Z to 21:41:04Z | **0.227** (list prices, usage log, not a Console read) | 189.02 |
| 2026-11-09 17:25 CST (23:25Z) | key 1 | BYTEGRAFT exploratory editor run from S `explore_pre_1`, 26 turns, Opus 5.5 effort high, limits $3, 25 turns, 3,600 kernel s (`results/bytegraft/explore/explore_pre_1/`; usage log `explain/responses/explore_pre_1.usage.jsonl`); one g6e instance, heartbeat 21:54:47Z to 23:25:49Z | **0.727** (list prices, usage log, not a Console read) | 188.29 |
| 2026-11-09 20:02 CST (2026-11-10 02:02Z) | key 1 | BYTEGRAFT exploratory editor run from S `explore_pre_2`, goal text v4, 46 turns, Opus 5.5 effort high, limits $6, 50 turns, 5,400 kernel s (`results/bytegraft/explore/explore_pre_2/`; usage log `explain/responses/explore_pre_2.usage.jsonl`); heartbeat 2026-11-10 00:02:07Z to 02:02:27Z | **1.231** (list prices, usage log, not a Console read) | 187.06 |
| 2026-11-10 | none | Note: the BYTEGRAFT runs on the editor job's script backend (`matched_1`, `m1m_grad_1`, `m1m_random_1`, `m1m_lora_svd_1`, `m1m_lora_lr1e-4_1`; `matched_1m_1` and `matched_1m_2` died before metering) made no API call. Their `out/meter.json` dollars (0.018, 0.014, 0.014, 0.014, 0.008) and `out/spend_row.md` key-1 rows were priced from the script backend's stand-in replies and are not spend; none was added here. Fixed in code on 2026-11-10 (`bytegraft_scorer.op_usage`) | 0 | 187.07 |
| 2026-11-10 08:35 CST (14:35Z) | key 1 | BYTEGRAFT exploratory editor run from S `explore_pre_3`, goal text v6, rank-1 tools, 34 turns, Opus 5.5 effort high, limits $6, 50 turns, 5,400 kernel s (`results/bytegraft/explore/explore_pre_3/`; usage log `explain/responses/explore_pre_3.usage.jsonl`); heartbeat 12:52:50Z to 14:35:03Z | **1.195** (list prices, `out/meter.json` 1.1950386, not a Console read) | 185.87 |
| 2026-11-10 09:01 CST (15:01Z) | key 1 | BYTEGRAFT compress pre-flight from the LoRA patch `compress_pre_1`, goal text v7, 28 turns, Opus 5.5 effort high, limits $6, 50 turns, 5,400 kernel s (`results/bytegraft/explore/compress_pre_1/`; usage log `explain/responses/compress_pre_1.usage.jsonl`); heartbeat 13:15:29Z to 15:01:16Z | **0.837** (list prices, `out/meter.json` 0.8371138, not a Console read) | 185.03 |
