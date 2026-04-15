# 2026-04-15T10:51Z — A1_mt_s1337 DONE, entire agent-3 queue empty

## `exp/A1_mini_transformer_s1337` — COMPLETE

50k steps. Commit `7724c76` on branch. Finished ~10:43Z.

**Final eval step 49999**:

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.001 | 0.124 | 0.267 | 0.444 | 0.491 | 0.497 | 0.497 |

**Best checkpoint**:

| best_L20 | best_L30 | best_L60 | best_avg_ood |
|---|---|---|---|
| 0.0007 | **0.108** | 0.384 | 0.366 |

Notable: unlike baseline A5 s1337, frozen_rh_s1337, frozen_wh_s1337, frozen_both_s1337 (all showing late-step drift from best ≈ 0.22 to final ≈ 0.30+), A1_mt_s1337 stabilized in the good basin and held to the end. The random-init mini-transformer is apparently robust to the seed-1337-late-drift pattern once it reaches the good basin.

## A1_mini_transformer across seeds

| metric | s42 | s1337 | mean | s-range |
|---|---|---|---|---|
| final L20 | 0.001 | 0.001 | 0.001 | 0.000 |
| final L30 | 0.088 | 0.124 | 0.106 | 0.036 |
| final L40 | 0.315 | 0.267 | 0.291 | 0.048 |
| final L60 | 0.457 | 0.444 | 0.451 | 0.013 |
| final L120 | 0.496 | 0.497 | 0.497 | 0.001 |
| best L30 | 0.088 | 0.108 | 0.098 | 0.020 |

L30 seed-range is 0.036 (0.036/0.106 ≈ 34% of mean). Moderate but not huge variance for a tiny random-init architecture.

## Full A1_mt vs frozen-Gemma comparison (broken-memory regime, both seeds)

### Final L30 (final-step eval, not best checkpoint)

| ablation | s42 | s1337 | mean |
|---|---|---|---|
| baseline A5 | 0.137 | 0.303 | 0.220 |
| A5_frozen_rh | 0.146 | 0.311 | 0.229 |
| A5_frozen_wh | 0.128 | 0.322 | 0.225 |
| A5_frozen_both | 0.147 | 0.344 | 0.246 |
| **A1_mini_transformer** | **0.088** | **0.124** | **0.106** |

A1_mt final mean L30 = 0.106, beats the best frozen-Gemma by 0.12 (more than halves the L30 error). Dramatic.

### Final L120 (extreme OOD)

| ablation | s42 | s1337 | mean |
|---|---|---|---|
| baseline A5 | 0.437 | 0.460 | 0.449 |
| A5_frozen_rh | 0.433 | 0.474 | 0.454 |
| A5_frozen_wh | 0.441 | 0.475 | 0.458 |
| A5_frozen_both | 0.446 | 0.469 | 0.458 |
| **A1_mini_transformer** | 0.496 | 0.497 | 0.497 |

A1_mt loses at L120 by 0.039 (mean). Confirms two-population story.

## Length-specific story (now solid at n=2)

Between 0.0 (perfect) and 0.5 (random), the copy task error breaks into:
- **Training range L1-L20**: both architectures ~0 (task mastered)
- **Near OOD L30**: A1_mt wins big (0.106 vs 0.225 = 2.1× better)
- **Mid OOD L40**: mixed (see detailed table below)
- **Deep OOD L60+**: frozen Gemma wins
- **Extreme OOD L120**: frozen Gemma wins decisively (0.458 vs 0.497 — though both near random 0.5)

### Detailed L40 comparison (the crossover length)

| run | L40 |
|---|---|
| baseline A5 s42 | 0.234 |
| baseline A5 s1337 | (not checked, approx 0.37) |
| frozen_both_s42 | 0.245 |
| frozen_both_s1337 | 0.375 |
| A1_mt_s42 | 0.315 |
| A1_mt_s1337 | 0.267 |

At L40 (2× training max): A1_mt is slightly worse than frozen-Gemma at seed 42 but slightly BETTER at seed 1337. Basically a tie — this is the crossover regime. The clean advantage for frozen Gemma emerges at L60.

## Revised paper story

Based on agent-3 work + primary's bug finding + primary's smooth-sharp no-op confirmation:

**Old claim**: "Frozen mid-depth Gemma provides geometric substrate for NTM length-gen."
**New claim**: "Pretrained attention circuits enable deep OOD generalisation in algorithmic copy task. Matched-capacity random-init 2-layer transformers match or beat pretrained Gemma at shallow OOD (L30 = 1.5× training max) but degrade catastrophically at deep OOD (L60+ = 3-6× training max). The NTM memory module is vestigial for this task; the substrate is the backbone attention itself."

This is both cleaner and more conservative. Next experiments to strengthen:
1. **mem_init_fix re-runs** (primary driving) — does working memory change anything?
2. **Harder tasks (assoc_recall, repeat_copy)** — does the pretraining advantage emerge at shallow OOD on harder tasks?
3. **Larger A1_mini_transformer** — is capacity the limit, or is it pretraining quality?

## Runs currently alive

**NONE.** Queue empty. GPU 0 MiB / 0% idle. No A1_mt_s1337 tmux session, no procs.

## Queue state

All deferred pending primary's mem_init_fix validation:
1. exp/A5_mem_init_frozen_rh_s42 / wh_s42 / both_s42
2. exp/A1_mini_transformer_mem_init_s42 (re-test A1_mt on working memory)

Non-fix-dependent ideas (could launch now but low priority vs waiting for fix):
3. exp/A1_mini_transformer_deeper_s42 — 4-layer MiniTransformerBackbone, see if deeper random transformer catches up at L60+
4. exp/A1_mini_transformer_wider_s42 — d_model=1024 instead of 512, test capacity scaling

Option 3 and 4 would tell us if A1_mt's L60+ failure is capacity-bound or pretraining-bound. That's a real scientific question orthogonal to the memory bug. Could launch while waiting.

## Decision

Hold for now. GPU idle is wasted compute, but:
- Primary's fix is close (maybe hours)
- Launching architecture variants now risks duplicating work primary might do
- Log discipline is better if I don't launch speculatively

Revisit at next wakeup — if primary still hasn't validated mem_init_fix, launch option 3 (deeper A1_mt) as an independent architecture-scaling experiment on the broken-memory baseline.

## Next wakeup

3000s (50 min). No runs active, queue empty, primary progressing on their own box. At next wakeup decide whether to launch architecture-scaling experiments.

## Primary mem_init_fix status

Still `exp/A5_mem_init_fix` @ `088dfc3`. No new commits since 2026-04-15T06:27Z. It's been ~4.5 h since primary launched the fix runs — they should be near-finishing if they started right after logging. Might see results next wakeup.
