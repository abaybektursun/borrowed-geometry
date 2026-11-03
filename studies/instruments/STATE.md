# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 16:50 CST. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: run 3 (E0 cancelled by its gate; E0b read; E3 read, R3 pending) / in flight 1 (E1 on AWS) / unrun 5 / parked 0.

## Open jobs
- E1 on `i-01621d9517d023799` (prefix `results/instruments/e1/1`, reaper 00:43Z); at 22:37Z pairs pass 2 at 54 of 56, cases 0 of 150; watch in the background. Known numbers reproduced mid-run.
- Opus builder-E2 in `../interp_research-inst-e2` (launched 16:17 CST): the Qwen3.5-0.8B edit pipeline.
- Opus builder-E3r in `../interp_research-inst-e3r` (launched 16:47 CST): the reader batch on driver-defined sets (adopted control), verdict R3, fig_e3 panel c.
- API spend $3.10 (key 2, remaining $192.86). GPU: one instance live.

## Next action
1. On E3r's report: open three requests; tag `instruments-freeze-3r`; submit on key 2 (key 1 if lapsed); collect; verdict once; recount; panel c; then the E3 write-up (Results) and a fresh Opus reader of E3's artifacts.
2. On E1's STATUS: pull `results/instruments/e1/1/out/t15/`, `verdict_e1.py` once, failing inputs, recount R1/R2, fig_e1, journal; delete the reaper; a fresh Opus reader.
3. On E2's report: notes, gates, merge, tag `instruments-freeze-2`, launch manifest 1 (rank, collateral, pilot, base/E/D); read the pilot gates; then manifests 2 and 3.
4. E1b (two models) and E4 (conditional on E3 R1 or R2 holding: NEITHER held, so E4 is NOT run; record the reason at closeout) after E2 is launched.

## Open questions
- E3: the detector's silhouette clause has no room on Olmo (fires on 95 to 99 percent of poles); the flag reduces to the ARI clause. The lopsided V (average linkage) is a named successor variant.
- E4's condition failed (E3 R1 not separated, R2 refuted): E4 is not run.
