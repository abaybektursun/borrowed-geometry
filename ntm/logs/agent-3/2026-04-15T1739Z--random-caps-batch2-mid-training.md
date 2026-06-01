# 2026-04-15T17:39Z — random-caps batch 2 mid-training, all 3 plateau-tracking

## Current state

GPU 11.5 GB / 99%. 3 runs alive.

| run | step | L20 | L30 | L60 | L120 |
|---|---|---|---|---|---|
| Rbig_s42 (101M) @20k | 20000 | 0.333 | 0.385 | 0.442 | 0.474 |
| Rsmall_s1337 (14M) @22k | 22000 | 0.333 | 0.380 | 0.460 | 0.492 |
| Rmid_s1337 (50M) @8k | 8000 | 0.367 | 0.399 | 0.449 | 0.481 |

## Seed variance is negligible

Rsmall_s1337 @22k: L20=0.333 vs Rsmall_s42 @22k: 0.337. Δ = 0.004. The plateau is basically seed-invariant. This is informative for the final report — saying "at n=2 seeds, result is stable" is honest and defensible.

## Rbig_s42 still not escaping the plateau

At step 20k, Rbig L20 is 0.333 — identical to Rsmall_s1337 at the same step and within 0.011 of Rmid_s42's @20k (0.323). **7× capacity increase (14M → 101M) produces zero benefit on L20 at step 20k.**

Projected final numbers (extrapolating from Rsmall/Rmid final + Rbig current trajectory):
- Rbig_s42 final L20 ≈ 0.30-0.32
- Rbig_s42 final L30 ≈ 0.37-0.38
- Rbig_s42 final L60 ≈ 0.44-0.45
- Rbig_s42 final L120 ≈ 0.48

If Rbig lands there, the capacity-sweep answer is unambiguous: **no, 14M-101M frozen random does not reach frozen Gemma at this protocol**. Zero crossover at any eval length.

## Progress ETAs (rate ~5.6 steps/sec per run under 3-parallel contention)

- Rbig_s42: 30k remaining → ~90 min → finish ~19:10Z
- Rsmall_s1337: 27.5k remaining → ~80 min → finish ~19:00Z
- Rmid_s1337: 42k remaining → ~125 min → finish ~19:45Z

After first finish, launch Rbig_s1337. After next finish, launch A5_control_s1337. Batch 3 total wall ~2.5 h. Full 8-run sweep ETA ~22:00-22:30Z.

## Primary

`exp/A5_mem_init_fix` still 088dfc3. ~11 h stale.

## Next wakeup

1800s (30 min). Catches approaching finishes (Rsmall_s1337 ~19:00Z, Rbig_s42 ~19:10Z). After that, tight 270s to pipeline batch 3.
