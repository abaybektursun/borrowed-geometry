# 2026-04-15T13:42Z — deeper A1_mt step 44k, near finish

## Trajectory step 36k-44k

| eval step | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 36000 | 0.001 | 0.071 | 0.264 | 0.486 | 0.490 | 0.491 | 0.489 |
| 38000 | 0.178 | 0.190 | 0.269 | 0.432 | 0.469 | 0.487 | 0.488 |
| **40000** | **0.001** | **0.030** | **0.153** | **0.379** | 0.474 | 0.491 | 0.489 |
| 42000 | 0.001 | 0.138 | 0.365 | 0.455 | 0.454 | 0.480 | 0.488 |
| **44000** | **0.000** | **0.037** | **0.187** | **0.344** | 0.451 | 0.477 | 0.492 |

Step 44494 train loss 0.101. ~5500 steps remaining → finish ~13:57Z.

## Two good-basin peaks

Step 40k: L30=0.030 L40=0.153 L60=0.379 (best L40, best L30 on first good entry)
Step 44k: L30=0.037 L40=0.187 **L60=0.344** (best L60 — matches frozen Gemma 0.339 within 0.005)

Still oscillating between basins every 2k steps, but the good-basin states are now:
- L30 ≈ 0.03-0.04 (vs. 2-layer's 0.088 best)
- L40 ≈ 0.15-0.19 (vs. 2-layer's 0.315, baseline A5's 0.234)
- L60 ≈ 0.34-0.38 (matches baseline A5's 0.339)

All three near-OOD lengths are now **matched or beaten** by 4-layer random-init transformer.

## L80+ still different story

Even at step 44k good basin:
- L80=0.451 (vs baseline ≈0.39 estimated from numbers)
- L100=0.477
- L120=0.492 (vs baseline 0.437 — deeper still 0.055 worse)

The L120 gap to frozen Gemma persists. Pretraining advantage is confined to L80+ with 13M params.

## Projected final

If final-step eval lands in a good basin (pattern says ~50% chance given oscillation rate):
- Final L30 ≈ 0.03-0.07
- Final L40 ≈ 0.15-0.19
- Final L60 ≈ 0.34-0.38 (matching frozen Gemma)
- Final L120 ≈ 0.49 (still random-ish)

If final-step lands in a bad basin:
- Final L30 ≈ 0.15-0.20
- Final L60 ≈ 0.45-0.49
- best_L30.pt checkpoint will still capture the peak

## Primary mem_init_fix

Still `088dfc3`. ~7 h stale.

## Next wakeup

1200s (20 min). Wakes at ~14:02Z. Deeper should be DONE (finished ~13:57Z). Commit results, write complete-log with final 5-run comparison table (2-layer + 4-layer × 2 seeds + deeper seed 42), plan possible next experiments.
