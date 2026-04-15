# 2026-04-15T16:16Z — random-caps batch 1 finish approaching (~14 min)

## Step ~45k snapshot

| run | step | train loss | L20 @44k | L30 @44k | L60 @44k | L120 @44k |
|---|---|---|---|---|---|---|
| Rsmall_s42 | 44838 | 0.015 | 0.321 | 0.375 | 0.453 | 0.489 |
| Rmid_s42 | 44748 | 0.220 | 0.309 | 0.363 | 0.434 | 0.473 |
| A5_control_s42 | 35774 | 0.000 | (L20 @34k = 0.010) | 0.156 | 0.343 | 0.444 |

R_* continue slow descent. R_mid L20 dropped 0.321 → 0.309 over 12k steps (−0.012). Still on track for final L20 ≈ 0.29-0.30. No plateau escape.

A5_control converged. L30 stable at 0.15, L60 at 0.34, L120 at 0.44 — matches broken-memory baseline A5 numbers.

## Finish ETA

Rate 5.7 steps/sec per run. Remaining ~5.2k steps → ~15 min. **Batch 1 ETA finish: ~16:30Z.**

## Launch plan when slots free (batch 2)

Prioritize the 3 queued runs that finish earliest so full 8-run set completes sooner:
1. **Rbig_s42** (101M, 8 layers) — heaviest, launch first to front-load its wall time
2. **Rsmall_s1337** — mirror of Rsmall_s42 for variance
3. **Rmid_s1337** — mirror of Rmid_s42 for variance

Batch 3 (after batch 2 finishes, ~19:00Z): Rbig_s1337, A5_control_s1337.

## Primary

Still `088dfc3`. ~9.8 h stale on mem_init_fix. No new work on main since my last commit.

## Next wakeup

600s (10 min) — wakes at ~16:26Z, 4-5 min before finish. Then a tight 270s if still running, or commit + launch batch 2.
