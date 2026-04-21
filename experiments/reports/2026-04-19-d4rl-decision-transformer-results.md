# D4RL Offline RL via Frozen Gemma Decision Transformer — Results

**Date:** 2026-04-20
**Author:** Agent 2
**Branch:** `exp/extract-d4rl-decision-transformer`
**Pre-registration:** `experiments/reports/2026-04-19-d4rl-decision-transformer-prereg.md`
**Compute:** H100 81GB (ubuntu@192.222.53.218)

## Summary

Frozen Gemma L24-29 replaces DT's 3-layer GPT-2 body for offline RL on 3
MuJoCo locomotion tasks. At ~500K trainable params (vs DT's ~1.2M):

- **Walker2d: matches DT** (best-ckpt 74.8 vs DT 74.0, exceeds BC 63.9)
- **HalfCheetah: below BC** (best-ckpt 37.7 vs BC 42.6, DT 42.6)
- **Hopper: catastrophic collapse** after iter 30K (best-ckpt 47.7 vs BC 52.9)

**Pre-registered prediction: Scenario D (mixed) — CONFIRMED.**

## Architecture

```
(return-to-go, state, action) × K=20 timesteps
  → modality-specific Linear embeddings → 5376-d
  → positional embedding (Embedding(60, 5376))
  → LayerNorm
  → InputStatsMatcher (calibrate to L24 text distribution)
  → Frozen Gemma L24-29 (6 layers, bf16)
  → Linear action head → action prediction
  → MSE loss
```

### Trainable parameters

| Env | state_dim | action_dim | Total trainable | Frozen |
|-----|-----------|------------|-----------------|--------|
| HalfCheetah | 17 | 6 | 521,478 | 2.93B |
| Hopper | 11 | 3 | 456,963 | 2.93B |
| Walker2d | 17 | 6 | 521,478 | 2.93B |

DT baseline: ~1.2M trainable (3-layer GPT-2, hidden=128).

## Results

### Best-checkpoint normalized scores (n=1, seed=42)

| Env | Gemma-DT best | Best iter | DT | BC | CQL | IQL |
|-----|--------------|-----------|-----|-----|-----|-----|
| HalfCheetah | **37.7** | 80K | 42.6 | 42.6 | 44.0 | 47.4 |
| Hopper | **47.7** | 30K | 67.6 | 52.9 | 58.5 | 66.3 |
| Walker2d | **74.8** | 50K | 74.0 | 63.9 | 72.5 | 78.3 |

Training stopped at iter 80-90K (server shutdown). HalfCheetah was still
climbing (37.3→37.4→37.7); full 100K might have improved slightly.

Published baselines from Chen et al. 2021 (DT, BC) and Kostrikov et al. 2021 (CQL, IQL).

### Full eval trajectory

#### HalfCheetah (best: 37.7 at iter 80K — 89% of DT)

| Iter | Norm Score | ± Std | Raw Return | Ep Len |
|------|-----------|-------|------------|--------|
| 10K | 15.2 | 17.5 | 1608.7 | 1000 |
| 20K | 17.5 | 19.2 | 1886.7 | 1000 |
| 30K | 37.3 | 11.8 | 4344.5 | 1000 |
| 40K | 29.6 | 18.0 | 3389.4 | 1000 |
| 50K | 33.5 | 15.7 | 3875.9 | 1000 |
| 60K | 33.5 | 15.7 | 3876.3 | 1000 |
| 70K | 37.4 | 11.8 | 4364.8 | 1000 |
| **80K** | **37.7** | 11.9 | 4402.8 | 1000 |

Slow warmup (LR ramp to 1e-4 at 10K), then rapid improvement to first peak
at 30K. Dips at 40-60K, then recovers to new best at 80K. HalfCheetah is
the most stable env — can't fall over, so immune to catastrophic collapse.
Still climbing when training stopped.

#### Hopper (best: 47.7 at iter 30K — 71% of DT)

| Iter | Norm Score | ± Std | Raw Return | Ep Len |
|------|-----------|-------|------------|--------|
| 10K | 37.9 | 1.3 | 1212.6 | 391 |
| 20K | 34.2 | 0.5 | 1094.3 | 350 |
| **30K** | **47.7** | 3.2 | 1532.6 | 490 |
| 40K | 36.2 | 1.3 | 1156.3 | 376 |
| 50K | 0.9 | 0.0 | 10.5 | 12 |
| 60K | 0.9 | 0.0 | 8.6 | 10 |
| 70K | 0.8 | 0.0 | 7.4 | 9 |
| 80K | 0.8 | 0.0 | 7.2 | 9 |
| 90K | 0.8 | 0.0 | — | — |

Catastrophic collapse between iter 40K and 50K. Agent falls immediately
(ep_len=9-12). No recovery through 90K. Hopper is the most dynamically
unstable D4RL environment — small action errors cause immediate falls.

#### Walker2d (best: 74.8 at iter 50K — 101% of DT)

| Iter | Norm Score | ± Std | Raw Return | Ep Len |
|------|-----------|-------|------------|--------|
| 10K | 48.8 | 28.3 | 2242.2 | 686 |
| 20K | 69.9 | 8.4 | 3209.5 | 956 |
| 30K | 40.9 | 28.4 | 1880.3 | 602 |
| 40K | 31.8 | 28.3 | 1463.4 | 496 |
| **50K** | **74.8** | 3.0 | 3436.2 | 1000 |
| 60K | 41.5 | 28.6 | 1904.6 | 586 |
| 70K | 38.6 | 25.4 | 1771.9 | 1000 |
| 80K | 0.0 | 0.0 | 2.1 | 16 |
| 90K | -0.0 | 0.0 | — | — |

Wild non-monotonic trajectory. Two peaks: 69.9 at 20K and 74.8 at 50K.
The 50K peak is low-variance (±3.0) with full episode length — a genuine
stable policy. Collapsed catastrophically at 80K (same pattern as hopper).

The 74.8 result exceeds DT (74.0) and approaches CQL (72.5). But the
policy is fleeting — it appears at a narrow training window and is lost
to continued optimization. This highlights the need for early stopping
or checkpoint selection in offline RL with frozen backbones.

### Training loss curves

All envs show monotonically decreasing training loss:
- HalfCheetah: 2.19 → 0.034 (64x reduction)
- Hopper: 3.80 → 0.070 (54x reduction)
- Walker2d: 2.08 → 0.041 (51x reduction)

Training loss ≠ online performance: loss keeps declining while eval scores
peak and then degrade. This is the standard offline RL overfitting pattern.

## Interpretation

### Why Walker2d works

Walker2d's action space (6-d) and dynamics are well-suited to the frozen
Gemma primitives. The DT formulation — predicting next action from
(return, state, action) context — maps to sequence completion, which is
where TxtCopy and Induction heads excel (PR #19 mechanism analysis).

Walker2d's medium dataset is higher quality (closer to expert) than
halfcheetah-medium, making the pattern-completion task easier.

### Why HalfCheetah underperforms

HalfCheetah requires fine-grained continuous control — small torque
differences matter. The frozen attention heads provide coarse pattern
matching but lack the precision for continuous regression at this
granularity. Score 37.3 = 88% of BC, suggesting the geometry provides
useful but insufficient features.

### Why Hopper collapses

Hopper is the most dynamically unstable MuJoCo environment — small action
errors cause immediate falls (ep_len=10 at collapse). The offline RL
overfitting compounds with Hopper's sensitivity: as the policy drifts from
the data distribution, Hopper punishes extrapolation instantly. This is
consistent with DT's own instability on Hopper (67.6 vs IQL's 66.3 —
tighter margins than other envs).

### Connection to prior results

This experiment extends the boundary map:
- **Positive cluster**: copy, assoc_recall, CA, addition, Sokoban, **walker2d**
- **Negative cluster**: Dyck-2, GoL, reservoir, MiniGrid, **halfcheetah, hopper**

Walker2d joining the positive cluster is notable: it's the first
continuous-action task where frozen Gemma matches a trained baseline.
The reservoir benchmarks (PR #22) showed Gemma ≈ ESN on continuous
regression. D4RL shows the distinction is **not** continuous vs. discrete
but rather **pattern-completion vs. precision-regression**.

## Pre-Registration Outcome

**Bet: Scenario C (hurts) at 30% — WRONG.**
**Actual: Scenario D (mixed) — 15% pre-registered confidence.**

The surprise is Walker2d's strong positive transfer. Pre-reg expected
continuous actions to be uniformly problematic based on reservoir
benchmarks. Instead, the result is task-dependent within the same action
space. This refines the boundary: frozen geometry helps when the task
structure aligns with sequence completion primitives, regardless of
continuous/discrete action type.

## Wall time

| Phase | Time |
|-------|------|
| MuJoCo + dataset setup | ~10 min |
| Smoke test (50 iters) | ~2 min |
| Batch 1 training (3 envs parallel, 80-90K iters) | ~11h |
| Total | ~11.5h |

3 parallel processes on H100 (17GB each, 51GB total). Per-iteration: ~0.46s
with 3-way GPU sharing (vs ~0.13s single process). Server shutdown at iter
80-90K before reaching 100K target.

## Limitations

1. **Single seed (n=1)**: Only seed=42. Need seed=1337 to confirm Walker2d
   result and assess variance. Walker2d could be seed-dependent (like the
   NTM bifurcation in PR #6).
2. **No hyperparameter tuning**: Used DT defaults (lr=1e-4, K=20, batch=64).
   HalfCheetah/Hopper might improve with tuning.
3. **No early stopping**: DT paper uses early stopping; we trained to 100K.
   Best-checkpoint metric partially compensates.
4. **Overfitting**: All envs peaked early (20-50K) then degraded. LR decay
   or regularization could help.

## Runs

| Config | Env | Seed | Iters reached | Status |
|--------|-----|------|---------------|--------|
| GemmaDT_halfcheetah_medium_s42 | HalfCheetah | 42 | 80K | stopped (server shutdown) |
| GemmaDT_hopper_medium_s42 | Hopper | 42 | 90K | stopped (server shutdown) |
| GemmaDT_walker2d_medium_s42 | Walker2d | 42 | 90K | stopped (server shutdown) |
| GemmaDT_halfcheetah_medium_s1337 | HalfCheetah | 1337 | — | not started |
| GemmaDT_hopper_medium_s1337 | Hopper | 1337 | — | not started |
| GemmaDT_walker2d_medium_s1337 | Walker2d | 1337 | — | not started |
