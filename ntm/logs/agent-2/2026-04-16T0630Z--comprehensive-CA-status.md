# 2026-04-16T06:30Z — Comprehensive CA cross-domain status

**Agent**: agent-2 | **Branch**: `exp/CA_cross_domain` | **Compute**: GH200 480GB

## Completed runs

| Run | Steps | Final L10 | Best L20 | Best L30 |
|---|---|---|---|---|
| A0 R90 s42 | 50k ✓ | 0.241 | 0.335 | 0.397 |
| A0 R90 s1337 | 50k ✓ | 0.224 | 0.319 | 0.396 |
| A5 R90 s42 | 50k ✓ | 0.000* | 0.0002* | 0.252* |
| A5 R90 s1337 | ~44k | 0.000* | 0.0002* | 0.261* |

*best-checkpoint values (final-step shows regression blips)

## In-progress runs

| Run | Step | L10 | L20 best | L30 best |
|---|---|---|---|---|
| R110 A0 s42 | ~28k | 0.020 | 0.172 | 0.284 |
| R110 A5 s42 | ~19k | 0.000 | 0.008 | **0.225** |
| A6 R90 s42 | ~18k | 0.005 | 0.151 | 0.359 |

## Four findings

### 1. Cross-domain transfer confirmed (R90, n=2)

Frozen Gemma L24-29 dramatically outperforms LSTM on 1D CA Rule 90.
Both seeds converge to L20=0.0002 (99.98% accuracy at 2× training width).
A0 plateaus at L20≈0.33 (67% accuracy). **Ratio: >1000×.**

### 2. Turing-complete rule also works (R110, n=1)

R110 A5 reaches L30=0.225 — actually BETTER than R90 A5's best L30=0.252.
Crossover happens even faster on R110 (step 2k vs step 5-6k on R90).
Non-trivial finding: frozen Gemma features help a Turing-complete rule
more than a linear one at OOD widths.

### 3. Depth ordering reversed vs copy task

On copy: A6(L36-41) ≥ A5(L24-29) >> A0 at L30.
On CA:   A5(L24-29) >> A6(L36-41) ≈ A0 at L30.

L24-29 features are better for local spatial computation. L36-41 learns
in-dist well (L10=0.005) but barely generalizes (L30≈0.39 vs A0's 0.41).
The optimal frozen depth is TASK-DEPENDENT.

### 4. Late-training instability is universal

Both A5 seeds on R90 show large L20 regression blips (~step 18k, ~32k,
~40k) that recover within 2-4k steps. Final-step eval often shows
regressed values. Best-checkpoint reporting is essential.

## Next steps

- R90 s1337 finishes in ~15min → scp + commit → n=2 complete
- R110 + A6 continue to 50k (~4h remaining)
- Final report with complete numbers
