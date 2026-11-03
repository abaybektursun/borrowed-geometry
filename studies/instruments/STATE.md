# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 16:00 CST. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: run 1 (E0: gate failed, R0 cancelled, exploratory reading recorded) / unrun 8 / parked 0.

## Open jobs
- Opus builder (fresh) applying amendment 20 (planted gate) in `../interp_research-inst-e1`, launched 15:58 CST; E1 otherwise built at `38f7ec6df` (34 min of job wall estimated).
- Opus builder-E3 in `../interp_research-inst-e3`, launched 15:27 CST.
- E0b pre-registered; brief drafted at the scratchpad `instruments/brief_e0b.md`; waits for a slot.
- No instance running. API spend $2.98 (key 2, remaining $192.98).

## Next action
1. On the E1 fix report: check the new gate lines; merge `research/inst-e1`; tag `instruments-freeze-1a`; upload `inputs/e1_items.json` and `steps/instruments_e1.json` to S3 under `results/instruments/e1/1/`; `pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/instruments/e1/1/steps.json" --type g6e.2xlarge,g6e.xlarge,g6e.4xlarge --no-weights --budget-min 150 --s3-prefix results/instruments/e1/1 --json --detach` from the reuse worktree's launcher (its `.pgvenv`), `pg watch` in the background; open `samples/e1.jsonl` and the gate block of `metrics.json` as they land; nothing scored before STATUS.
2. Launch builder-E0b in the freed slot; on its report: three requests opened, tag `instruments-freeze-0b`, submit on key 2, collect, verdict once, recount.
3. On the E3 report: notes, gates, merge, tag `instruments-freeze-1b`, launch E3 on a second instance.

## Open questions
- E1: the sparse regime group will be under 10 pairs (reported without a reading).
