# 2026-04-15T07:57Z — A1_mini_transformer breakthrough, frozen_both_s42 near finish

## A1_mini_transformer_s42 — converged and LEADING

| eval step | L10 | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|---|
| 6000  | 0.057 | 0.148 | 0.214 | 0.288 | 0.427 | 0.479 |
| 8000  | 0.010 | 0.184 | 0.264 | 0.349 | 0.423 | 0.488 |
| 14000 | 0.089 | 0.253 | 0.253 | 0.300 | 0.410 | 0.489 |
| 16000 | 0.054 | 0.152 | 0.191 | 0.309 | 0.377 | 0.478 |
| 18000 | 0.015 | 0.091 | 0.293 | 0.383 | 0.450 | 0.492 |
| 24000 | 0.001 | 0.075 | 0.184 | 0.369 | 0.438 | 0.489 |
| **26000** | **0.001** | **0.001** | **0.118** | 0.324 | 0.448 | 0.498 |

**A1_mt converged on training range at step 26k** (L20 = 0.001, L10 = 0.001). And L30 = 0.118.

Compare to:
- Baseline A5 s42 final: L30=0.137 (broken memory)
- frozen_both_s42 step 40k: L30=0.15 (broken memory)
- **A1_mt_s42 step 26k: L30=0.118** (broken memory)

**A1_mini_transformer is OUTPERFORMING frozen Gemma at L30**, at ~half the training budget, with random-init backbone and broken NTM memory.

## What this means

This is a surprise result and weakens the central pretraining claim at least on copy task. Possible interpretations:

1. **Copy length 1-20 → OOD 30 does not need pretrained geometry.** A randomly-initialized 2-layer causal transformer encoder (d_model=512, ~7M trainable params) learns the task better than a frozen Gemma 31B slice with a trainable FiLM adapter.

2. **The frozen Gemma path is bottlenecked by the tiny adapter.** A5's ~6M trainable params are in a narrow FiLM bottleneck (dim 512) squeezed through a 5376-dim backbone. A1_mt's 7M are spread across the entire attention + FFN of its small transformer. Different capacity allocation.

3. **L30 is not the right metric.** At L40 / L60 / L120, A1_mt is WORSE than frozen_both_s42:
   - L40: A1_mt=0.324, frozen_both_s42=0.239 (A5 much better)
   - L60: A1_mt=0.448, frozen_both_s42=0.368 (A5 much better)
   - L120: A1_mt=0.498, frozen_both_s42=0.440 (A5 much better)
   
   **A5 generalizes FURTHER, A1_mt only works at short OOD lengths.** At L30 A1_mt wins, at L40+ A5 wins. So the pretraining story is "pretraining → better extreme-length generalization", not "pretraining → better length-gen at all OOD lengths".

4. L30 is only 1.5× the training max of 20. L120 is 6×. At 6× OOD, A5 clearly wins (Δ=0.058). At 1.5× OOD A1_mt wins (Δ=0.032). The pretraining advantage is non-uniform and grows with OOD distance.

This is a **more nuanced and more defensible** claim than the original "frozen Gemma beats everything". The interesting finding is that the advantage is length-specific.

Still preliminary — A1_mt has 24k more steps to run. Will its L30 drop further? Will L40+ improve? Or will it plateau here?

## frozen_both_s42 — step 42000, near-finish

| eval step | L20 | L30 | L60 | L120 |
|---|---|---|---|---|
| 38000 | 0.000 | 0.147 | 0.365 | 0.438 |
| 40000 | 0.000 | 0.150 | 0.368 | 0.440 |

Stable. Finish ~08:05-08:08Z (8-10 more minutes). Last entry is `wall step 42000` — instrument wall-time log, normal.

## frozen_both_s1337 — step 35090

| eval step | L20 | L30 | L120 |
|---|---|---|---|
| 32000 | 0.001 | 0.291 | 0.475 |
| 34000 | 0.000 | 0.303 | 0.473 |

Matches baseline A5 s1337 (0.303 final). Same late-step drift pattern. ETA finish ~09:10Z.

## Primary-agent mem_init_fix branch

`exp/A5_mem_init_fix` has one commit `088dfc3`: `mem_bias = randn(N,M)*0.05 — breaks row-symmetric NTM fixed point`. Sigma=0.05, not 0.01 — primary chose a slightly larger init. No results yet on that branch.

## Next wakeup

**Tight 270s** — frozen_both_s42 finish imminent (~8-10 min from 07:57Z = ~08:05-08:07Z). Need to commit results on branch and write complete-log promptly. Also check A1_mt step 28-32k to see if L30 continues dropping.

## Post-mem_init_fix plan (when ready)

Primary's mem_init_fix will rerun baseline A5 on fixed memory. If baseline L30 drops (say from 0.137 to 0.08), THEN I should re-run:
1. frozen_both on mem_init_fix — does vestigial-heads conclusion hold with working memory?
2. A1_mini_transformer on mem_init_fix — does A1_mt still beat A5 at L30? Does L40+ gap close or widen?

These experiments are more important now given the A1_mt breakthrough.
