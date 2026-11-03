# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-03 18:10 CST. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4}: read 7 (E0 cancelled by its gate; E0b; E1; E3; E3r; E2-pilot; E1b) / in flight (E2 m1 generating base/E/D; m2 and m3 launching) / E4: frozen condition failed, exploratory run decided at closeout.

## Open jobs
- E2 manifest 1 on `i-084dca2412e652d53` (reaper 03:34Z): gen base, E, D (300 each) after the pilot; watch in the background.
- E2 manifests 2 and 3: a background launch loop retries every minute until the vCPU quota admits them (E1b ended 23:50Z); their prefixes `results/instruments/e2/1_m2`, `1_m3`.
- No agent running. API spend $5.19 (key 2, remaining $190.78). GPU done: E1 0.64 h, E3 0.15 h, E1b 0.43 h; live: E2.

## Next action
1. On the launch loop's report: record the m2/m3 instance ids in the operations record; arm watches.
2. On E2's three STATUS markers: pull the banks, `verdict_e2.py` once, failing inputs, recount R2 and R3 from `generations/*.jsonl`, fig_e2, record; a fresh Opus reader for E1b and E2 together; RESULTS E2 and A3/A4; errata.
3. Closeout: grid §14 filled; README; NEXT; `studies/reuse/NOTE_high_background.md` Addendum 4; fig_summary; CLAIMS retagged; the E4 decision (exploratory under Ward if the cap allows: expected total so far 1.2 + 8 = about 9.4 GPU-h with E2's three manifests); mirror push.

## Open questions
- Olmo-3's generic term is model-specific (E1b); its cause is open.
