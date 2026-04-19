# LIMe (Layer-Integrated Memory) — Results

**Date:** 2026-04-19
**Branch:** `exp/extract-lime`
**Pre-registration:** `experiments/reports/2026-04-19-lime-prereg.md`
**Compute:** H100 (ubuntu@192.222.53.218), ~9.75 hours total

## Question

Does cross-attention over frozen Gemma L24-29 K/V buffers break the
Dyck-2 structural ceiling (0.031 L30)? Is the ceiling an extraction
artifact or a genuine substrate limitation?

## Architecture

LIMeRouter: hooks into each frozen layer's k_proj/v_proj, captures
post-projection K/V tensors, projects to common dimension, applies
learned per-head layer routing (8 query heads × 6 layers = 48 router
weights), cross-attends with trainable queries. Linear decoder on output.

- K/V shapes: L24-28 (sliding) [B, 16, T, 256], L29 (global) [B, 4, T, 512]
- Trainable params: 2,922,808 (dominated by Q/out projections from 5376-dim)
- Router: softmax over 6 layers per query head

## Results

### Best-checkpoint bit error per task

| Task | Seed | L10 | L20 | L30 | L40 | L60 |
|------|------|-----|------|------|------|------|
| **copy** | 42 | 0.000 | 0.000 | 0.217 | 0.301 | 0.391 |
| **AR** | 42 | L4=0.001 | L8=0.008 | L16=0.231 | L20=0.340 | L30=0.381 |
| **addition** | 42 | 0.000 | 0.058 | 0.289 | 0.389 | 0.450 |
| **CA R90** | 42 | 0.204 | 0.327 | 0.385 | 0.420 | 0.459 |
| **Dyck-2** | **42** | 0.003 | 0.016 | **0.034** | 0.042 | 0.046 |
| **Dyck-2** | **1337** | 0.000 | 0.010 | **0.030** | 0.041 | 0.046 |
| **GoL Hilbert** | 42 | L4=0.066 | L6=0.287 | L8=0.322 | — | — |

### Dyck-2 ceiling comparison (PRIMARY result)

| Method | Best L30 | Params | Notes |
|--------|----------|--------|-------|
| A7 (residual stream) | 0.031 | 113K | Known ceiling |
| HR per-head routing (PR #29) | 0.029 | 113K | Marginal |
| **LIMe s42** | **0.034** | 2.9M | Worse than A7 |
| **LIMe s1337** | **0.030** | 2.9M | Matches A7 |
| LIMe mean | **0.032** | 2.9M | = A7 ceiling |
| Scale Interface (PR #21) | ~0.031 | 60M | No improvement |
| Depth scaling 18L (PR #18) | ~0.031 | 113K | No improvement |

**Verdict: Dyck-2 ceiling is SUBSTRATE, not extraction.** LIMe with
K/V cross-attention, 2.9M params, and explicit layer routing cannot
break the 0.031 barrier. Mean across 2 seeds = 0.032.

### GoL Hilbert comparison

| Method | Best L8 | Notes |
|--------|---------|-------|
| A7 | 0.129 | Known ceiling |
| HR per-head routing | 0.303 | Much worse |
| **LIMe** | **0.322** | Much worse |

GoL remains outside the boundary. Both alternative extraction methods
(HR, LIMe) are significantly worse than A7 on GoL.

### Comparison with A7 and HR on working tasks

| Task | LIMe L30 | HR L30 | A7 L30 | Winner |
|------|----------|--------|--------|--------|
| copy | 0.217 | 0.230 | ~0.000 | A7 |
| addition | 0.289 | 0.367 | ~0.37 | LIMe |
| CA R90 | 0.385 | 0.378 | ~0.01 | A7 |

LIMe slightly better than HR on addition (0.289 vs 0.367) but both
much worse than A7 on copy and CA. The residual stream extraction
(A7) remains the best approach for working tasks.

## Learned router weights

### Per-task average layer preference

| Task | L24 | L25 | L26 | L27 | L28 | L29 | Top | Entropy |
|------|-----|-----|-----|-----|-----|-----|-----|---------|
| copy | **0.182** | 0.170 | 0.162 | 0.151 | **0.180** | 0.155 | L24+L28 | 1.773 |
| AR | 0.143 | 0.145 | 0.160 | 0.191 | **0.241** | 0.121 | **L28** | 1.741 |
| addition | 0.143 | 0.142 | 0.157 | 0.179 | **0.192** | 0.187 | L28+L29 | 1.775 |
| CA R90 | 0.152 | 0.157 | 0.158 | 0.172 | **0.201** | 0.160 | **L28** | 1.772 |
| Dyck-2 s42 | 0.154 | 0.148 | 0.149 | 0.169 | 0.188 | **0.191** | **L29** | 1.782 |
| Dyck-2 s1337 | 0.145 | 0.150 | 0.154 | 0.171 | 0.187 | **0.193** | **L29** | 1.782 |
| GoL | **0.181** | 0.165 | 0.169 | 0.170 | 0.179 | 0.136 | L24+L28 | 1.785 |

### Key patterns

1. **L28 is universally important.** It appears in the top-2 for 6/7 tasks.
   Only Dyck-2 prefers L29 over L28.

2. **Dyck-2 uniquely prefers L29 (global attention).** Both seeds show
   L29 > L28 > L27. This is the ONLY task where the global-attention
   layer dominates. But this preference doesn't help — the ceiling holds.

3. **GoL and copy share the L24+L28 U-shape.** Both favor the shallowest
   and second-deepest layers, suppressing L29.

4. **AR has the sharpest routing.** L28 at 24.1%, L29 suppressed to 12.1%.
   Most concentrated router across all tasks.

5. **Router entropy is near-maximum for all tasks** (1.77-1.79 vs max 1.79).
   LIMe routing is much weaker than HR per-head routing (which had entropy
   2.35-4.57). Having only 6 layers to choose from vs 192 heads limits
   differentiation.

### Comparison with HR per-head routing (PR #29) layer preferences

| Task | LIMe top layer | HR top layer | Match? |
|------|---------------|-------------|--------|
| copy | L24+L28 | L28-29 | Partial (L28) |
| AR | L28 | L26 | **No** |
| addition | L28+L29 | L27+L29 | Partial (L29) |
| CA R90 | L28 | L27+L29 | Partial |
| Dyck-2 | L29 | L27+L28 | **No** |
| GoL | L24+L28 | uniform | Partial |

Different extraction methods find different optimal layers. K/V projections
(LIMe) and post-attention head outputs (HR) carry different signals, leading
to different routing preferences. AR is the starkest example: LIMe routes
to L28, HR routes to L26.

## Prediction scorecard

| # | Prediction | Result |
|---|-----------|--------|
| A | LIMe breaks Dyck-2 to <0.015 | **Wrong** — 0.032 mean |
| B | LIMe ≈ A7 on Dyck-2 (~0.031) | **Correct** — 0.032 ≈ 0.031 |
| C | LIMe gives 1.5-2x improvement | **Wrong** — no improvement |

**Outcome: Scenario B confirmed with 70% confidence bet.** The Dyck-2
ceiling is a genuine substrate limitation, not an extraction artifact.

## Interpretation

1. **The Dyck-2 ceiling is substrate-genuine.** Five independent approaches
   now converge on the same ~0.031 L30 ceiling:
   - A7 residual stream (0.031)
   - Depth scaling 6L/12L/18L (all ~0.031)
   - Scale Interface 60M adapter (0.031)
   - HR per-head routing (0.029)
   - LIMe K/V cross-attention (0.032 mean)
   The "extraction artifact" hypothesis (from Gemini deep research) is
   ruled out. Frozen Gemma L24-29 does not compute bracket-depth state
   in any accessible form.

2. **K/V projections are less useful than residual stream.** LIMe is
   worse than A7 on copy (0.217 vs 0.000) and CA (0.385 vs ~0.01).
   The K/V projections capture input-side features before attention
   computation; the residual stream captures post-attention output.
   The attention computation itself is where task-relevant features
   emerge, and that's what A7 reads.

3. **L28 is the most generally useful layer for K/V.** It dominates
   across 6/7 tasks. This contrasts with the mechanism analysis (PR #19)
   which highlighted L27 as the task-routing layer. Different extraction
   points (K/V vs head output vs ablation) reveal different aspects of
   the same computation.

4. **Router entropy is weak.** With only 6 layers to route across,
   the router can't achieve the sharp sparsity that HR's 192-head gate
   showed (CA entropy 2.35). The limited routing resolution may explain
   why LIMe can't differentiate tasks as well.

## Compute

| Condition | Wall time |
|-----------|-----------|
| LIMe_copy | ~69 min |
| LIMe_ar | ~52 min |
| LIMe_add | ~71 min |
| LIMe_ca_r90 | ~72 min |
| LIMe_dyck2 s42 | ~75 min |
| LIMe_dyck2 s1337 | ~74 min |
| LIMe_gol_hilbert | ~175 min |
| **Total** | **~9.75 hours** |

Note: GoL was slower due to GPU contention on H100.
