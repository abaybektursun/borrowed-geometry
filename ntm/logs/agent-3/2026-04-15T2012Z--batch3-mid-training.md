# 2026-04-15T20:12Z — batch 3 mid-training

28 min into batch 3 launch (19:44Z). Both runs healthy. GPU 22.8 GB / 96% / under 2-parallel contention.

## Rbig_s1337 — 101M frozen random, seed 1337

| eval step | L10 | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|---|
| 6000 | 0.338 | 0.392 | 0.418 | 0.440 | 0.464 | 0.485 |
| 8000 | 0.295 | 0.371 | 0.405 | 0.431 | 0.449 | 0.475 |

Step 9068, train loss 0.607. Tracking same plateau pattern as Rbig_s42 at equivalent step (Rbig_s42 step 8k showed similar L20 ~0.376). **Seed 1337 not breaking the plateau.** Projected final L20 ≈ 0.30.

## A5_control_s1337 — Gemma L24-29, seed 1337

| eval step | L10 | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|---|
| 4000 | 0.001 | 0.097 | 0.242 | 0.332 | 0.413 | 0.480 |
| 6000 | 0.000 | 0.050 | 0.227 | 0.350 | 0.421 | 0.485 |

Step 7715, train loss 0.599. **L20 already at 0.05 by step 6k**, en route to mastery. Same trajectory as A5_control_s42 (which hit L20=0.078 at step 6k). Will converge L20≈0 by step 16-20k as expected.

## Rate + ETA

Rate ~5.5 steps/sec each under 2-parallel contention. Remaining ~41k steps → ~125 min. **Both finish ETA ~22:15Z.**

## Final report write follows last commit

When both finish, commit 2 final result sets to `exp/random_caps`, then write `logs/agent-3/<UTC>--random-capacity-sweep-report.md` with full 8-run table + crossover analysis + protocol caveats. Push to main.

## Primary

`exp/A5_mem_init_fix` still 088dfc3. ~13.5 h stale.

## Next wakeup

1800s (30 min). Mid-training, both healthy. Rbig_s1337 at step ~19k, A5_control_s1337 at step ~17k by then.
