# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 16:30 CST. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: run 1 (E0: gate failed, R0 cancelled, exploratory reading recorded) / unrun 8 / parked 0.

## Open jobs
- E3 capture DONE (STATUS exit=0, 518 s; bank at `results/e3/1/t15/`; gates pass; samples checked); partition and verdict wait for the amended offline scripts.
- E1 on `i-01621d9517d023799` (g6e.4xlarge, prefix `results/instruments/e1/1`, launched 22:03:42Z, reaper 00:43Z); watch in the background.
- E0b DONE: reader stable (27/30), same-document control adopted (29/30); $0.12.
- Opus builder-E2 in `../interp_research-inst-e2` (launched 16:17 CST).
- E3 offline scripts at amendments 23-27 merged (`4c7b33265`); `driver_partition.py` running on the real bank in the background (started 22:20Z, 5 to 9 min expected); then `verdict_e3.py` once, recount, figure, the reader-stage request builder (driver sets under the adopted control).
- API spend $2.98 (key 2, remaining $192.98). GPU: two instances live.

## Next action
1. As soon as `out/samples/e3.jsonl` / `e1.jsonl` and `out/metrics.json` land: run the scratchpad `instruments/peek.sh <prefix>`; answer the three sample questions in the journal; check the common-sense table (§11); kill the instance if the input is not what the spec says.
2. On E0b's report: three requests opened; tag `instruments-freeze-0b`; submit on key 2; collect; verdict once; recount; journal.
3. On STATUS for E3: pull the bank (`aws s3 sync`), run the amended `driver_partition.py` and `verdict_e3.py` once (after the E3 verdict builder's merge), recount R1/R2, figure, read; then the E3 reader stage (driver sets) under the control E0b adopts.
4. On STATUS for E1: pull the bank, `verdict_e1.py` once, recount R1/R2, figure, read.
5. Delete each reaper after a confirmed termination; `pg audit`.

## Open questions
- E1's sparse regime group will be under 10 pairs (reported without a reading).
