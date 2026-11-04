# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 21:45 CST. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: read 8 (E0 cancelled by its gate; E0b; E1; E3; E3r; E2-pilot; E1b; E4 exploratory) / in flight 1 (E2 manifest 3: P256, R_norm, R_KL) / E2-full's verdict waits for it.

## Open jobs
- E2 manifest 3 on `i-042d8bc52801b0e80` (g6e.2xlarge, prefix `results/instruments/e2/1_m3`, launched 03:09Z, reaper 06:48Z); watch in the background. Six of nine arms banked locally under `results/e2/{1,1_m2}`.
- No agent running. API spend $5.19 (key 2, remaining $190.78). GPU done: E1 0.64 h, E3 0.15 h, E1b 0.43 h, E2 m1 about 4.3 h, m2 about 3.2 h, E4 about 0.3 h; live: E2 m3.

## Next action
1. On manifest 3's STATUS: pull `1_m3`; `verdict_e2.py` once over the three prefixes; failing inputs; the coordinator's recount (`scratchpad instruments/recount_e2.py`); fig_e2; the E2 record in the spec ("After freeze 2: E2 unblinded"); RESULTS E2 and A3/A4; journal; delete the reaper; audit.
2. Launch the E2+E4 reader (brief at the scratchpad `instruments/brief_read_e2.md`; worktree `../interp_research-inst-read3` exists); apply its errata.
3. Closeout: the grid §14 filled one to one; CLAIMS retagged; NEXT.md; README cost line; fig_summary (a small builder task: the four primary rules side by side with their lines); the Olmo method note already carries Addendum 4; mirror push of main; final journal entry; `pg audit` clean.

## Open questions
- E2's accuracy is cap-censored (amendment 13); a 32k vLLM confirmatory is the named successor if R2 holds.
