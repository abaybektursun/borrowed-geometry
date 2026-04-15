# 2026-04-15T08:03Z — A1_mt regression, frozen_both_s42 still running

## A1_mini_transformer_s42 — basin kick-out at step 28k

| eval step | L10 | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|---|
| 24000 | 0.001 | 0.075 | 0.184 | 0.369 | 0.438 | 0.489 |
| **26000** | 0.001 | **0.001** | **0.118** | 0.324 | 0.448 | 0.498 |
| **28000** | 0.018 | **0.226** | **0.420** | 0.466 | 0.482 | 0.494 |

**A1_mt regressed catastrophically between step 26k and step 28k.** L20 jumped 0.001 → 0.226, L30 jumped 0.118 → 0.420. This is a classic random-init transformer instability: shallow optimization basin, model gets kicked out.

The breakthrough in the previous wakeup log (07:57Z) was premature. A1_mt is NOT a stable winner — it briefly visited a good basin and left.

Good news: the `best_L30.pt` checkpoint at step 26k captured the peak state. When the run finishes, `final_best.best_L30` will be ~0.118 even though the final-step eval may be much worse.

The story is now:
- **Best-case A1_mt**: L30=0.118 — genuinely better than frozen_Gemma at L30=1.5× training max
- **Stable A1_mt**: unstable, oscillating, regressing
- **Extreme OOD (L40+)**: A1_mt still worse than frozen_Gemma regardless of which A1_mt checkpoint

Frozen Gemma's story holds: it provides stable length-gen, random transformer gives instability + shallow-OOD-only gains. The pretraining advantage is in **training stability + extreme OOD**, not peak L30.

## frozen_both_s42 — still running, ETA revised

Step 43624 at 08:03Z, loss 6.6e-6. Remaining: ~6400 steps × 0.24s = ~26 min → finish ~08:28Z.

My previous "finish 08:05-08:08Z" estimate was based on the wall-time log entry from earlier. The actual step count is further back than implied by elapsed time. Re-projecting: ~08:28Z is the new finish ETA.

## frozen_both_s1337 — step ~35k (unchecked this wakeup)

Not probed in this tight-watch cycle. Probably still healthy.

## Next wakeup

1500s (25 min). Catches:
- frozen_both_s42 finish right at ~08:28Z
- frozen_both_s1337 step ~42k
- A1_mt step ~34k (see if it recovers or stays bad)

If frozen_both_s42 finishes during the interval, commit + complete-log at wakeup. Schedule another 270s tight wait if still running.
