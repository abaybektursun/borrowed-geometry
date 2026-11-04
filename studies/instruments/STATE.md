# STATE — INSTRUMENTS study (coordinator's one page; rewritten at every stage boundary)

Updated 2026-11-04 15:45 CST (21:45Z). OPEN on E6b only. Roster {E0, E0b, E1, E3, E3-reader, E2-pilot, E2-full, E1b, E4} closed and read; follow-ups {E5, E6a, E6c} executed, read by a different model (`results/e5/read/READ_e5.md`, `results/e6/read/READ_e6ac.md`) and corrected (errata E5-a to g, E6-a to g); {E6b} running.

## Open jobs
- E6b (OLMo-2-1124-7B harvest → items → E1b job): `i-06c31116e736487e1`, g6e.xlarge, launched 2026-11-04 20:12Z, budget 360 min, reaper `pg-reap-i-06c31116e736487e1` at 2026-11-05T02:22:55Z, prefix `results/instruments/e6b/1`. Harvest 22.7 percent at 21:25Z at 3,259 tokens per second (GPU-bound); projected harvest end about 00:45Z, STATUS about 01:10Z. Watched by a background `pg watch`.
- API: $5.19 on key 2 (unchanged since E3r). GPU billed: about 12.2 h (original stages) + E5 0.6 + E6c 0.2; E6b running (about 5 h projected).

## Next action (E6b, in order; no human decision needed)
1. On STATUS: `pg audit`; delete the reaper; pull `results/instruments/e6b/1/out/{harvest/metrics.json,items,e1b}` and the harvest `stats/` the verdict needs.
2. `verdict_e6.py --part b` once; its failing inputs; recount N_O2 by hand from the E1b job's npz; `figures_e6.py --part b`.
3. Record "After freeze 6" E6b in the spec; Result 34 and the claims; journal; README cost; an independent read (Opus) before the result closes; errata; push main and tag `instruments-freeze-6`.
4. Then this study is closed. The successors are in `NEXT.md`.

## Open questions
- Handed to the user: the vast lane ceiling (unchanged) and the staged CLAUDE.md rule in `~/.claude/context-staging/`.
- The term's cause on Olmo-3 is narrowed (not construction, not the target layer's norm, channel is other positions) but not named; E6b tests whether it is in the released weights' lineage (OLMo-2) at all.
