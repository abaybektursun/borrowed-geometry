# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 15:20 CST. Roster {E0, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: run 0 / unrun 8 / parked 0.

## Open jobs
- Opus builder-E0 in `../interp_research-inst-e0` (branch `research/inst-e0`): items, requests, verdict_e0, figures_e0, dry run. Launched 15:10 CST.
- Opus searcher in `../interp_research-inst-lit` (branch `research/inst-lit`): QUERIES.md, LIT.md. Launched 15:10 CST.
- No instance running. No batch submitted. API spend this study $0.

## Next action
When builder-E0 reports: coordinator opens three requests (passages, marked tokens, question verbatim), checks counts and the cost estimate (< $5), merges the branch, tags `instruments-freeze-0`, dry-runs `run-batch` with the key unset, then submits once on key 2 inside one command:
`set -a; . ~/.config/interp_research/keys.env; set +a; ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY_2" PYTHONDONTWRITEBYTECODE=1 python3 -m infra.pg.neurons_llm run-batch --explain studies/instruments/results/e0/explain --batches inst0-coherence --settings infra/pg/settings/anthropic_sonnet55_high.json`
then `collect-batch --max-attempts 1`, dollars from the usage log, the register row in `infra/operations/credits/ANTHROPIC_KEYS.md`. Key 2's credit may lapse 2026-11-04 00:00 UTC (18:00 CST today) at the earliest; key 1 is the fallback.
Then builders E1 and E3 (two at once), freeze `instruments-freeze-1`.

## Open questions
- none yet.
