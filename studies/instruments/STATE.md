# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 15:55 CST. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: run 1 (E0: gate failed, R0 cancelled, exploratory reading recorded) / unrun 8 / parked 0.

## Open jobs
- Opus builder-E1 in `../interp_research-inst-e1` (branch `research/inst-e1`), launched 15:17 CST; amendments 6 to 9 sent to it 15:27 CST.
- Opus builder-E3 in `../interp_research-inst-e3` (branch `research/inst-e3`), launched 15:27 CST (brief includes amendments 15 to 19).
- E0b (the reader retest, ~$0.20 on key 2) is pre-registered in the spec ("After freeze 0"); its builder brief is drafted at the scratchpad `instruments/brief_e0b.md`; waits for a free slot (two agents at once).
- No instance running. API spend this study $2.98 (key 2, remaining $192.98).

## Next action
1. When a builder slot frees: launch builder-E0b; on its report, sanity-check three requests, freeze `instruments-freeze-0b`, submit on key 2 (key 1 if lapsed), collect, verdict once, recount, journal.
2. When builder-E1 and builder-E3 report: read BUILD_NOTES; check gates and failing inputs; merge both; freeze `instruments-freeze-1`; launch E1 and E3 on AWS as two jobs (fresh prefixes results/instruments/e1/1 and e3/1), `pg watch` in the background; open samples as they land.

## Open questions
- E0: the same-token positive control is wrong-typed for a role question; E0b decides the control for E3's reader stage.
