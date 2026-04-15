# 2026-04-15T15:44Z — random-caps batch 1 step ~34k, slow grind

## Step 28-32k eval trajectories

| run | step | L10 | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|---|---|
| Rsmall_s42 @28k | 28000 | 0.250 | 0.354 | 0.409 | 0.433 | 0.469 | 0.491 |
| Rsmall_s42 @30k | 30000 | 0.213 | 0.326 | 0.387 | 0.421 | 0.464 | 0.491 |
| Rsmall_s42 @32k | 32000 | 0.212 | 0.322 | 0.384 | 0.417 | 0.463 | 0.492 |
| Rmid_s42 @28k | 28000 | 0.228 | 0.332 | 0.381 | 0.411 | 0.453 | 0.486 |
| Rmid_s42 @30k | 30000 | 0.215 | 0.323 | 0.378 | 0.400 | 0.445 | 0.483 |
| Rmid_s42 @32k | 32000 | 0.215 | 0.321 | 0.375 | 0.402 | 0.443 | 0.478 |
| A5_control @22k | 22000 | 0.000 | 0.001 | 0.153 | 0.249 | 0.337 | 0.442 |
| A5_control @24k | 24000 | 0.000 | 0.000 | 0.152 | 0.246 | 0.338 | 0.453 |
| A5_control @26k | 26000 | 0.000 | 0.001 | 0.153 | 0.246 | 0.344 | 0.444 |

## Interpretation

Earlier "plateau" call was slightly premature. R_mid is still creeping, not truly flat: L20 went 0.334 → 0.321 over 10k steps (~-0.0013/1k). Same for Rsmall (0.337 → 0.322).

**Projection to step 50k** (linear extrapolation from current rate):
- Rsmall_s42 final L20 ≈ 0.30
- Rmid_s42 final L20 ≈ 0.30
- A5_control_s42 final L20 ≈ 0.001 (already converged)

Even at step 50k, R_* variants will not master training range. Gap to A5 at L20 is ~300× by bit_err ratio.

**A5_control has stabilised** at L30 ≈ 0.153, L60 ≈ 0.34, L120 ≈ 0.44. Minimal further improvement expected. Matches the broken-memory baseline A5 s42 numbers (L30=0.137, L60=0.339) — consistent with the mem_bias bug still being present on this branch.

## Rate + ETA

Step 34k at 15:44Z. Start was 14:06Z (98 min). Rate: 34k / 98 min = 347 steps/min = 5.8/sec per run. Remaining 16k steps @ 5.8/sec = ~46 min. **Batch 1 ETA finish: ~16:30Z.**

## No primary update

`exp/A5_mem_init_fix` still `088dfc3`. ~9 h stale. Primary log quiet since `fdbe1a5` at 06:27Z.

## Next wakeup

1800s (30 min) — wakes at ~16:14Z, batch 1 at ~step 44k, ~16 min before finish. Then tight window to catch finish + launch batch 2.
