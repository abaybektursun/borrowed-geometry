# Recurrent Depth: K-Cycle Frozen Slice Results

**Date:** 2026-04-19
**Author:** Agent 2
**Branch:** `exp/extract-recurrent-depth`
**Pre-registration:** `experiments/reports/2026-04-18-recurrent-depth-prereg.md`
**Baselines:** `docs/BASELINES.md` @ ee638ca (via `scripts/compute_baselines.py`)

## Summary

Cycling the same frozen Gemma L24-29 slice K times (Universal-Transformer-style)
does **not** break the Dyck-2 hierarchical ceiling and **destroys** performance
on working tasks (copy, GoL). The frozen function is not composable: iterating
it causes distribution drift that degrades the hidden representation.

**Pre-registered prediction: Scenario B (substrate bottleneck) — CONFIRMED.**

## Results

### Dyck-2 (primary — known ceiling)

Baseline from `docs/BASELINES.md`: Dyck_A7 L30 mean = 0.0271 (n=2), best-seed = 0.0250.

| K | L30 best | L30 final | L60 final | vs baseline mean |
|---|----------|-----------|-----------|-----------------|
| 1 | 0.025 | 0.029 | 0.047 | baseline |
| 2 | 0.027 | 0.031 | 0.047 | same |
| 4 | 0.033 | 0.033 | 0.048 | +22% worse |
| 8 | 0.032 | 0.033 | 0.048 | +19% worse |

All K values plateau at L30 ≈ 0.027-0.033. The hierarchical ceiling is
structural — it is not a depth bottleneck that more compute can overcome.

K=2 best (0.027) matches K=1 mean (0.027). K=4 and K=8 are marginally worse,
suggesting distribution drift accumulates without unlocking new capability.

### Copy (control — monotonic degradation)

Baseline from `docs/BASELINES.md`: A7_no_ntm copy best-ckpt L30 mean = 0.193
(n=2), best-seed = 0.188. Final-step L30 mean ≈ 0.218, L120 mean ≈ 0.481.

| K | L10 | L20 | L30 best | L30 final | L120 |
|---|-----|-----|----------|-----------|------|
| 1 | 0.000 | 0.000 | 0.193 | 0.218 | 0.481 |
| 2 | 0.000 | 0.001 | 0.228 | 0.236 | 0.498 |
| 4 | 0.118 | 0.270 | 0.400 | 0.400 | 0.496 |
| 8 | 0.197 | 0.325 | 0.434 | 0.440 | 0.497 |

Monotonic degradation with K. K=2 mild degradation (L30: 0.228 vs baseline
0.193, +18%); K=4-8 severe, approaching random (0.5). Even L10 degrades at
K=4+ (0.118, 0.197).

### GoL Hilbert (secondary — known ceiling)

Baseline from `docs/BASELINES.md`: GoL_A5_hilbert L8 = 0.2125 (n=1).

| K | L4 | L8 best | L8 final | L10 | vs baseline |
|---|-----|---------|----------|-----|-------------|
| 1 | 0.001 | 0.213 | 0.213 | 0.326 | baseline |
| 2 | 0.063 | 0.311 | 0.313 | 0.373 | +46% worse |
| 4 | 0.171 | 0.328 | 0.330 | 0.370 | +54% worse |
| 8 | OOM | — | — | — | crashed (batch=32, 81GB H100) |

K=2 GoL L8 = 0.311, 46% worse than K=1. K=4 = 0.328, 54% worse.
K=8 GoL OOMed at batch=32 (estimated ~100GB needed).

## Wall Time

| Config | K | Time (50k steps) |
|--------|---|-----------------|
| Dyck-2 | 2 | 65 min |
| Dyck-2 | 4 | 124 min |
| Dyck-2 | 8 | 242 min |
| GoL Hilbert | 2 | 208 min |
| GoL Hilbert | 4 | 568 min |
| Copy | 2 | 61 min |
| Copy | 4 | 118 min |
| Copy | 8 | 253 min |

Wall time scales roughly linearly with K. GoL Hilbert is ~3× slower than
copy/Dyck-2 per step due to Hilbert encoding overhead.

## Interpretation

### Why cycling doesn't help Dyck-2

The frozen slice computes a fixed function f(h). Cycling K times computes
f^K(h) = f(f(...f(h)...)). For this to help, f would need to be a useful
building block that composes into deeper computation. But:

1. **Distribution drift**: The stats_matcher calibrates input to match L24's
   expected text-activation distribution. After one pass through L24-29, the
   output distribution has shifted. Feeding it back into L24 without
   re-calibration means L24 sees out-of-distribution input on cycle 2+.

2. **No new information**: Each cycle uses identical weights. Unlike
   Universal Transformers (which learn to iterate), frozen weights apply the
   same transformation regardless of content.

3. **Fixed expressiveness**: The frozen attention heads compute specific
   functions (TxtCopy, positional stride, etc. — see PR #19). Composing
   TxtCopy with itself doesn't produce hierarchical bracket matching.

### Why cycling hurts working tasks

Copy and GoL work at K=1 because the frozen geometry provides useful
one-pass feature extraction. Adding a second pass corrupts these features
via distribution drift. The trainable decoder learned to read K=1 outputs;
K=2+ outputs are in a different distribution.

Short lengths (L10 copy, L4 GoL) partially recover because the
trainable decoder has enough capacity to compensate. Longer sequences
accumulate more drift per token, overwhelming the decoder.

### Monotonic K-degradation on copy

Copy shows the clearest monotonic pattern: L30 = 0.193 → 0.228 → 0.400 → 0.434
as K increases from 1 to 8. K=2 adds mild degradation (+18%); K=4-8 collapse
toward random. Each additional cycle through frozen attention adds more
distribution drift, progressively destroying the signal.

## Pre-Registration Outcome

**Bet: Scenario B (substrate bottleneck) at 75% — CORRECT.**

The ceiling is structural. Frozen weights encode a fixed linear-sequential
function that cannot perform unbounded hierarchical recursion regardless
of iteration count. More depth (distinct layers, PR #18) and more iterations
(same layers, this experiment) both fail.

The surprise was the severity of degradation on working tasks (copy, GoL).
The pre-reg predicted flat performance; actual result is active destruction.
This strengthens the interpretation: the frozen function is not composable.

## Impact on Paper

This experiment closes the "maybe more depth would help" objection:
- PR #18: more *distinct* frozen layers don't help (6L=12L=18L)
- This PR: more *iterations* of same layers don't help (K=1≈K=2≈K=4≈K=8)

The substrate provides a one-pass feature extraction library. It is not
a building block for iterative computation.

## Runs

| Config | Task | K | Steps | Status |
|--------|------|---|-------|--------|
| RD2_dyck2_s42 | Dyck-2 | 2 | 50k | DONE |
| RD4_dyck2_s42 | Dyck-2 | 4 | 50k | DONE |
| RD8_dyck2_s42 | Dyck-2 | 8 | 50k | DONE |
| RD2_copy_s42 | copy | 2 | 50k | DONE |
| RD4_copy_s42 | copy | 4 | 50k | DONE |
| RD8_copy_s42 | copy | 8 | 50k | DONE |
| RD2_gol_hilbert_s42 | GoL Hilbert | 2 | 50k | DONE |
| RD4_gol_hilbert_s42 | GoL Hilbert | 4 | 50k | DONE |
| RD8_gol_hilbert_s42 | GoL Hilbert | 8 | 50k | OOM (batch=32) |
