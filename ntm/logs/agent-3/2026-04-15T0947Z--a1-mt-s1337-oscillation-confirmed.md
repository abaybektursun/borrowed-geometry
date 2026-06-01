# 2026-04-15T09:47Z — A1_mt_s1337 oscillation confirmed, no primary update

## A1_mini_transformer_s1337 — step ~27800, oscillation matches s42

| eval step | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|
| 18000 | 0.241 | 0.313 | 0.349 | 0.389 | 0.481 |
| 20000 | 0.304 | 0.343 | 0.361 | 0.384 | 0.485 |
| **22000** | **0.011** | **0.130** | 0.288 | 0.409 | 0.485 |
| 24000 | 0.093 | 0.344 | 0.415 | 0.467 | 0.490 |
| 26000 | 0.230 | 0.320 | 0.390 | 0.430 | 0.488 |

Seed 1337 hit the "good" basin at step 22k with L30=0.130, comparable to seed 42's first good-basin hit at step 26k (L30=0.118). Then oscillated back out at step 24k and 26k. **Architecture-intrinsic basin oscillation is seed-independent.**

Step 27821 train loss = 0.041, back in a mid-range basin between good and bad.

Expected finish ~11:15Z (step 50k at ~4 steps/sec single-run rate). A1_mt_s42 stabilised in the good basin after ~38k steps and ended at L30=0.088. Open question: does s1337 also stabilise or stay unstable?

## Runs currently alive

- exp/A1_mini_transformer_s1337 (step 27821, 22k steps remaining, ETA ~11:15Z)
- 2 slots idle (GPU 2.4 GB / 19%)

## Primary mem_init_fix status

Branch `exp/A5_mem_init_fix` unchanged since 09:02Z last probe — still `088dfc3` single commit. No new logs from primary in `logs/primary/` since `2026-04-15T0627Z--mem-bias-row-symmetry-bug.md` except `fb46f25` (launch log). Primary's runs on H100 presumably still training. No action for me.

## Queue for post-mem-init-fix work (all deferred)

Once primary validates `exp/A5_mem_init_fix` and either merges to main or publishes results:

1. `exp/A5_mem_init_frozen_rh_s42` — branch off mem_init_fix, add `freeze_read_head: true`. Answers "does read head matter with working memory?"
2. `exp/A5_mem_init_frozen_wh_s42` — same with `freeze_write_head: true`.
3. `exp/A5_mem_init_frozen_both_s42` — both heads frozen.
4. Consider re-running A1_mini_transformer on mem_init_fix code to see if the bug affects A1_mt's instability at all.

None of these launch until primary validates.

## Next wakeup

1800s (30 min). A1_mt_s1337 will be at step ~35k, in the second half where A1_mt_s42 stabilised. Will see whether s1337 shows the same stabilisation dynamic.

Also watch primary's branch for any update. If primary pushes results, plan post-fix re-runs.
