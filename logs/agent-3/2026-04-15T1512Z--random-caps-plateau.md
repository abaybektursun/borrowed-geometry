# 2026-04-15T15:12Z — random-caps batch 1 step ~22.8k, R_* plateaued

## Step 18k-22k eval trajectories

| run | step | loss | L10 | L20 | L30 | L60 | L120 |
|---|---|---|---|---|---|---|---|
| Rsmall_s42 @18k | 18000 | — | 0.253 | 0.346 | 0.390 | 0.449 | 0.484 |
| Rsmall_s42 @20k | 20000 | — | 0.247 | 0.342 | 0.390 | 0.451 | 0.484 |
| Rsmall_s42 @22k | 22000 | 0.418 | 0.232 | 0.337 | 0.392 | 0.455 | 0.488 |
| Rmid_s42 @18k | 18000 | — | 0.238 | 0.337 | 0.385 | 0.443 | 0.475 |
| Rmid_s42 @20k | 20000 | — | 0.233 | 0.336 | 0.386 | 0.452 | 0.486 |
| Rmid_s42 @22k | 22000 | 0.043 | 0.230 | 0.334 | 0.387 | 0.454 | 0.488 |
| A5_control @14k | 14000 | — | 0.000 | 0.027 | 0.189 | 0.358 | 0.454 |
| A5_control @16k | 16000 | — | 0.000 | 0.001 | 0.175 | 0.354 | 0.455 |
| A5_control @18k | 18000 | **0.0** | 0.000 | **0.001** | 0.155 | 0.346 | 0.448 |

## Clear picture emerging

**A5_control** has converged. L20=0.001 (mastered training range), L30 dropping 0.189 → 0.155, still improving.

**R_mid** has plateaued. L20 flat at 0.334-0.337 for 4k+ steps. L10 flat at 0.23. Train loss 0.04 (fits short sequences) but eval across any length is ~random-plus-smidge.

**R_small** is still trending L20 down but very slowly (0.346 → 0.337 over 4k, rate ~2.5% per 4k steps). At this rate final L20 ≈ 0.29 — still not mastering training range.

## Projected finals (assuming trajectory holds)

| run | projected final L20 | projected final L30 | projected final L120 |
|---|---|---|---|
| Rsmall_s42 | ~0.25-0.30 | ~0.38-0.40 | ~0.48 |
| Rmid_s42 | ~0.33-0.34 (plateau) | ~0.39 (plateau) | ~0.49 (plateau) |
| A5_control_s42 | 0.000 | ~0.12-0.14 | ~0.44 |

## Answer to user's question forming

"Does random-init at matched capacity reach frozen-Gemma performance?"

**At the given protocol: no, not even close at any eval length.** The frozen random backbone's combination of
(a) no language-modelling prior and
(b) no input-manifold alignment (stats_matcher off per spec)

causes both R_small and R_mid to fail to master even the training range. A5_control reaches L20=0.001 by step 18k while R_mid plateaus at L20=0.334. That's a 330× factor gap on the trainable-learnable metric.

R_big (101M, 8 layers) still pending launch — last capacity point. Based on the R_small → R_mid flatline, R_big is unlikely to escape the plateau, but it will confirm whether capacity is the binding constraint or protocol is.

## Caveat for the report

This result is **conditional on stats_matcher=false for R_* variants**. The user's spec didn't explicitly require stats_matcher off; I inferred it because R_* have no reference manifold calibrated for them. A follow-up protocol-matched sweep would add a trainable affine pre-conditioner and retest. Calling this out explicitly in the formal report.

## Pipelining plan unchanged

- Batch 1 ETA finish: ~16:37Z (50k at current rate)
- Launch Rbig_s42 + Rsmall_s1337 + Rmid_s1337 when slots free
- Batch 3: Rbig_s1337 + A5_control_s1337

Total ETA ~20:50Z.

## Primary mem_init_fix

Still `088dfc3`. ~8.5 h stale.

## Next wakeup

1800s (30 min) — check step ~33k, confirm plateau status, primary updates. No finish imminent.
