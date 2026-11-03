# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 17:10 CST. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: read 5 (E0 cancelled by its gate; E0b; E1; E3; E3-reader) / in flight 1 (E2 manifest 1 on AWS: rank and collateral done, pilot running) / unrun 2 (E2-full, E1b) / not run 1 (E4: its condition failed).

## Open jobs
- E2 manifest 1 on `i-084dca2412e652d53` (prefix `results/instruments/e2/1`, reaper 03:34Z): rank done (stability 106/128, recovery P64∩E 72/128, R_KL strengths 66/35 against R_norm 29/15), collateral done, pilot running (base and E on 50); then gen base, E, D. Watch in the background.
- Opus builder-E1b in `../interp_research-inst-e1b` (launched 16:57 CST): the cross-model adapter and job.
- Coordinator's E1 bank recount running in the background (null levels, own falls, R1, cases' ratio per value).
- API spend $5.19 (key 2, remaining $190.78). GPU: one instance live (E2 m1); E1 1.4 h and E3 0.15 h done.

## Next action
1. When the E1 recount lands: compare with the verdict; write E1's "After freeze 1a" record (the written value matters, opposite to the predicted direction: zero with exclusion gives the lowest null 0.007, resample the highest; the members' push is real; first-order r 0.90); journal.
2. E2 pilot: when `out/pilot/metrics.json` is done, read room, positive control and the power rule; open `samples/pilot.jsonl` (20 answers with boxed strings and gold); if the gates pass, launch m2 and m3 (prefixes `results/instruments/e2/1_m2`, `1_m3`, `--rankings-s3 …/e2/1/out/rank/rankings.npz` is inside the manifests) on two more instances; else the pivots in order (amendment, no line changes).
3. On E1b's report: notes, gates, merge, tag `instruments-freeze-1c`, launch on one instance.
4. Then: a fresh Opus reader for E1 and E3 (+E3r) artifacts and the draft Results; `results/RESULTS.md`; the closeout after E2 and E1b.

## Open questions
- E1: the sparse regime group is empty (0 pairs); the dense group's D1 0.068 [0.011, 0.143], resample the highest null (not zero as amendment 21 predicted).
- E4 is not run (E3 R1 not separated, R2 refuted).
