# 2026-04-15T09:02Z — frozen_both_s1337 complete, A1_mt_s1337 shows same oscillation

## `exp/A5_frozen_both_s1337` — COMPLETE

50k steps. Commit `44b1bac` on branch.

**Final eval step 49999**:

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.000 | 0.344 | 0.375 | 0.432 | 0.438 | 0.447 | 0.469 |

**Best checkpoint**:

| best_L20 | best_L30 | best_L60 | best_avg_ood |
|---|---|---|---|
| 0.000 | **0.224** | 0.415 | 0.391 |

Same late-step drift pattern as baseline A5 s1337, frozen_rh_s1337, frozen_wh_s1337. All seed-1337 runs in this broken-memory regime land best_L30 ≈ 0.22 around step 38-44k and drift to ≈ 0.30-0.34 by step 50k. The drift is baseline s1337 behavior, not an effect of freezing.

## Final 6-way frozen-heads comparison (both seeds)

All on broken memory per primary's bug `fdbe1a5`.

| ablation | s42 best_L30 | s42 final_L30 | s1337 best_L30 | s1337 final_L30 |
|---|---|---|---|---|
| baseline A5 (trained) | — | 0.137 | — | 0.303 |
| `exp/A5_frozen_rh` | — | 0.146 | 0.227 | 0.311 |
| `exp/A5_frozen_wh` | 0.128 | 0.128 | 0.224 | 0.322 |
| `exp/A5_frozen_both` | 0.140 | 0.147 | 0.224 | 0.344 |

Max \|ΔL30 vs baseline\|:
- seed 42 best: 0.009 (frozen_wh)
- seed 42 final: 0.010 (frozen_both, frozen_rh)
- seed 1337 best: 0.003 (all within 0.003 of 0.224 benchmark across freeze variants) — note baseline s1337 "best" not directly comparable, all three freeze runs land best within 3e-3 of each other
- seed 1337 final: 0.041 (frozen_both slightly worse)

**Conclusion (broken-memory regime only)**: all three freeze variants reproduce baseline A5 within seed-1337-specific drift noise. Confirms the mem_bias bug makes head training irrelevant. My 5-run frozen-heads study is now fully committed + logged. The post-fix re-run is the remaining question, waiting for primary's mem_init_fix to land on main.

## A1_mini_transformer_s42 — final stretch, still oscillating

| eval step | L20 | L30 |
|---|---|---|
| 42000 | 0.041 | 0.140 |
| 44000 | 0.171 | 0.251 |
| 46000 | 0.001 | 0.228 |

Step 47572 at last probe. 2400 steps to finish (~10 min). Still bouncing between basins. Final commit will follow.

## A1_mini_transformer_s1337 — warmup, same pattern emerging

| eval step | L20 | L30 |
|---|---|---|
| 8000 | 0.125 | 0.241 |
| 10000 | 0.172 | 0.250 |

Step 10397 at last probe. L20 oscillation beginning at step 10k — consistent with the early-phase pattern of s42 at same step. **Preliminary evidence that A1_mt basin oscillation is architecture-intrinsic, not seed-specific.** Confirms or refutes at step 30-40k.

## GPU + slots

After frozen_both_s1337 freed its memory: **GPU only 4.8 GB / 97%** — both A1_mt runs are tiny. ~2 slots worth of compute free, but no productive experiment to launch while primary's mem_init_fix is still in flight. Holding the free slot rather than launching redundant broken-memory work.

## Primary mem_init_fix status

`exp/A5_mem_init_fix` branch still at single commit `088dfc3`. No results pushed yet. Primary's s42 + s1337 runs on H100 continue. Still waiting.

## Next wakeup

300s is cache-wasteful — pick **270s** for tight A1_mt_s42 finish watch (ETA ~10 min from 09:02Z, so finish around 09:12Z). Next wakeup at ~09:06Z catches it right before finish, then another tight wakeup after.

Actually, 270s fires at 09:06Z — A1_mt_s42 may still have ~6 min to go. Use 600s (10 min) to catch finish instead. But 600s is also in the cache-miss zone (>300s). Per rules, tight watch = 270s. Use 270s, verify state, schedule another 270s if still running.
