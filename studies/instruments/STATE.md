# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 15:25 CST. Roster {E0, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: run 0 / in flight 1 (E0 batch) / unrun 7 / parked 0.

## Open jobs
- E0: Message Batch `msgbatch_01MsRjdxADY7jNnEBCRpyj1g` (1,187 requests) submitted 2026-11-03T21:18:42Z on key 2; `collect-batch --max-attempts 1` running in the background (task output in the session's tasks dir). Freeze tag `instruments-freeze-0` at `ec5d29cee`.
- Opus builder-E1 in `../interp_research-inst-e1` (branch `research/inst-e1`), launched 15:17 CST.
- Opus searcher in `../interp_research-inst-lit` (branch `research/inst-lit`), launched 15:10 CST.
- Worktree `../interp_research-inst-e3` (branch `research/inst-e3`) created, builder not yet launched (two agents at once); its brief is drafted at the scratchpad `instruments/brief_e3.md`.
- No instance running. API spend this study: the E0 batch, dollars pending the usage log.

## Next action
1. When `collect-batch` ends: open 6 answers (2 per band + 2 controls) against their requests; run `verdict_e0.py` once (then `--failing-input permuted`); recount R0 with a 30-line script; dollars from the usage log via `infra/operations/anthropic-direct/analyze.py usage`; the register row in `infra/operations/credits/ANTHROPIC_KEYS.md`; `figures_e0.py`; journal.
2. When the searcher ends: read LIT.md's 10-line summary; merge; launch builder-E3 with the drafted brief.
3. When builder-E1 ends: read BUILD_NOTES_e1; check every gate has a failing input; merge; freeze `instruments-freeze-1` once E3 is built too; launch E1 on AWS (`pg run … --s3-prefix results/instruments/e1/1 --detach --json`, watch in the background).

## Open questions
- E0: which reference line to quote for the deep share (job unit 0.155 vs set unit 0.279): both reported; R0 does not depend on it.
