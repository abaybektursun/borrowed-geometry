# 2026-10-26 — NEURONRW RE-EXPLAIN: DeepInfra read timeouts, then the user-set spending limit (HTTP 402)

Scope: API infrastructure and cost only (CLAUDE.md Process 6). Counts and science state are in
`studies/neuronrw/JOURNAL.md` (entry 2026-10-26T05:37:24Z).

## What happened
- Client `infra/pg/neurons_llm.py run-many`, settings `infra/pg/settings/deepinfra_neuronrw_judge.json`
  (`openai_compat`, `https://api.deepinfra.com/v1/openai`, key env `NEURONS_API_KEY_1`), concurrency 8, explain dir
  `bank/rw/reexplain` in the `neurons/rw` worktree.
- 05:10:11Z–05:23:01Z: 1,369 answers at a median latency of about 4.2 s.
- 05:23:01Z–05:33:35Z: the 8 requests in flight received no bytes; each hit the 600 s urlopen read timeout
  (`TimeoutError: The read operation timed out`, not a retryable class in the client), and the run raised.
- 05:33:53Z resume: 50 answers, then `HTTP 402 {"message": "inference prohibited, you have reached user-set limit"}`.
- 05:35:38Z one more resume to confirm: 402 again, 0 answers.

## Cost
- Usage files × listed price ($2 / M input, $10 / M output): 22,200,123 input + 490,241 output tokens = $49.30 for the
  1,419 answered requests. The 402 requests are refused before inference.

## State and next action
- No requests lost: answered lines are kept and a rerun skips them. 1,255 requests remain (about $44 at the measured
  mean). The judge steps after them (SPEC §12: about 14,400 Arm 0 and 9,900 Arm 2 calls) need further budget.
- The limit is set at https://deepinfra.com/dash/billing by the account owner. After it is raised:
  `set -a; . ~/.config/interp_research/keys.env; set +a; python -m infra.pg.neurons_llm run-many --explain bank/rw/reexplain
  --batches rx-G4,rxv-G4,rx-O7,rxv-O7 --settings infra/pg/settings/deepinfra_neuronrw_judge.json --concurrency 8`.
- No NEURONRW instance was launched. At 05:38:01Z `pg ps` lists two instances of another study's job (`evilqwen`,
  i-04e451190bb308ec9, i-0055f2fa839b0a153) and `pg audit` reads "2 running, 2 reapers, 0 orphans, 0 reaper-less / clean".

## Addendum 09:42Z — preflight instance lifecycle
- `pre_q4b/1`: i-04eabec1d94728a7e, g6e.4xlarge (g6e.2xlarge had no capacity), RunInstances 09:27:13Z, job exit 1 at
  09:34:53Z, instance-initiated shutdown, `terminated` by 09:42:00Z (about 0.25 instance-hours).
- Its reaper `pg-reap-i-04eabec1d94728a7e` (deadline 10:22:13Z) was left as an orphan by the self-termination, as in
  `2026-10-25_neuronoff_orphan_reapers.md`; removed at 09:42Z with `./infra/aws_pg/pg kill i-04eabec1d94728a7e`.
  `pg audit` → "0 running, 0 reapers, 0 orphans, 0 reaper-less / clean".

## Addendum 10:56Z — preflight attempt 2 lifecycle
- `pre_q4b/2`: i-048d967ab24b75477, g6e.4xlarge (no g6e.2xlarge capacity), RunInstances 10:41:42Z, `STATUS exit=0`,
  `terminated` by 10:56:38Z (about 0.25 instance-hours). Orphan reaper `pg-reap-i-048d967ab24b75477` removed with
  `pg kill` at 10:56Z; `pg audit` clean. Cumulative NEURONRW instance-hours: about 0.50.
