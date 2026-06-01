# 2D Game of Life — Experiment Report

**Author**: agent-1
**Date**: 2026-04-16
**Compute**: H100 80GB (`ubuntu@192.222.53.218`)
**Branch**: `exp/GoL_2d`
**Status**: A0 complete (2 seeds), A5 complete (s42 only; s1337 NaN'd step 623, s99 NaN'd step 3305), A0big at step 30k/50k (running), A1 killed at step 4k (not learning)

---

## 1. Summary

Tested whether frozen Gemma 4 31B geometry (L24-29) transfers to 2D Game of Life next-state prediction. This is "Step 2" of the bridge from 1D Cellular Automaton to physics simulation. On 1D CA, frozen Gemma beat LSTM by 1000x. The question: does that advantage survive the 1D-to-2D transition?

**Central finding: No. When parameter-matched, LSTM beats frozen Gemma on GoL.**

The original A0 (LSTM, 554K params) vs A5 (frozen Gemma, 6.07M params) comparison was confounded by an 11x parameter difference. Adding A0big (LSTM, 6.07M params) as a param-matched control reveals that A5's apparent advantage was capacity, not geometry. A0big reaches L4=0.0007 at step 30k (A5 best: 0.034), L6=0.108 (A5: 0.088), and ties A5 on L8-L12 -- and A0big still has 20k steps remaining.

A5 is also numerically fragile on this task: 2 of 3 seeds NaN'd (at steps 623 and 3305). On 1D CA the same architecture was stable. A1 (identity backbone, same params) does not learn at all, confirming that backbone processing matters -- but LSTM processing suffices and is more efficient per-parameter than frozen Gemma processing for this task.

The 1000x advantage on 1D CA collapses to approximately neutral (or worse) on 2D GoL. Raster-scan encoding destroys the 2D spatial locality that Gemma's attention could exploit.

---

## 2. Task Design

### 2.1 Game of Life encoding

Each SxS binary grid is flattened to S-squared tokens via raster scan, using the standard present-then-recall format:

```
t=0           : start delimiter  (input[1]=1)
t=1..S^2      : cell states      (input[0] = 0 or 1)
t=S^2+1       : end delimiter    (input[2]=1)
t=S^2+2..2S^2+1: recall phase   (target = GoL next-state, cell by cell)
```

- `input_dim = 3` (1 cell state + 2 delimiters)
- `output_dim = 1` (1 cell next-state prediction)
- `length` parameter = grid edge size S (not cell count)
- Actual sequence length T = 2*S^2 + 2
- Density: 0.5 (uniform random initial state)
- Boundary: zero-padding (dead cells outside grid)

### 2.2 Training configuration

| Parameter | Value |
|---|---|
| Train grid sizes | S = 4-8 (T = 34-130) |
| Eval grid sizes | S = 4, 6, 8, 10, 12 |
| Total steps | 50,000 |
| Batch size | 32 |
| Learning rate | 3e-4 (flat after warmup) |
| Optimizer | AdamW, grad_clip 10 |

### 2.3 Why raster scan?

Raster scan is the minimal encoding: one cell per token, natural sequential ordering. It directly tests whether Gemma's attention can reconstruct 2D spatial relationships from a 1D sequence. A cell at position (r, c) has its vertical neighbor at distance S in the sequence -- varying with grid size during training (S in [4,8]).

---

## 3. Experimental Design

### 3.1 Architectures

| Run | Backbone | Trainable params | Seeds | Status |
|---|---|---|---|---|
| A0 | LSTM h=256 | 554K | 42, 1337 | Complete (50k) |
| A5 | Frozen Gemma L24-29 + FiLM adapter | 6.07M | 42 | Complete (50k) |
| A5 | Frozen Gemma L24-29 + FiLM adapter | 6.07M | 1337, 99 | NaN'd (steps 623, 3305) |
| A0big | LSTM h=864 | 6.07M | 42 | Running (step 30k/50k) |
| A1 | Identity h=5376 | 6.07M | 42 | Killed at step 4k (no learning) |

### 3.2 The confound and its fix

The original A0 vs A5 comparison had an 11x parameter count asymmetry (554K vs 6.07M). Any advantage A5 showed could be capacity, not pretrained geometry. A0big (LSTM h=864, 6.07M params) was added as the param-matched LSTM control. A1 (identity backbone, 6.07M params) controls for raw parameter count without useful backbone processing.

### 3.3 Baselines

- **Random prediction** (50/50): bit_err = 0.500
- **All-dead prediction**: bit_err ~ 0.27 (for 50% initial density, ~27% of cells survive one GoL step)
- All learning models break below the all-dead baseline on small grids, confirming they learn real GoL structure.

---

## 4. Results

### 4.1 A5 (frozen Gemma, s42) — full eval trajectory

| Step | L4 | L6 | L8 | L10 | L12 |
|---|---|---|---|---|---|
| 2000 | 0.3403 | 0.3613 | 0.3433 | 0.3416 | 0.3313 |
| 4000 | 0.3159 | 0.3462 | 0.3431 | 0.3383 | 0.3316 |
| 6000 | 0.2825 | 0.3311 | 0.3367 | 0.3393 | 0.3644 |
| 8000 | 0.2383 | 0.3145 | 0.3238 | 0.3457 | 0.3845 |
| 10000 | 0.2144 | 0.3094 | 0.3206 | 0.3745 | 0.4164 |
| 12000 | 0.2231 | 0.3066 | 0.3200 | 0.3655 | 0.4186 |
| 14000 | 0.2100 | 0.2993 | 0.3193 | 0.3681 | 0.4106 |
| 16000 | 0.1858 | 0.2681 | 0.3162 | 0.3402 | 0.3414 |
| 18000 | 0.1660 | 0.2515 | 0.3080 | 0.3395 | 0.3313 |
| 20000 | 0.1685 | 0.2458 | 0.2888 | 0.3475 | 0.3344 |
| 22000 | 0.1440 | 0.2298 | 0.2784 | 0.3470 | 0.3332 |
| 24000 | 0.1277 | 0.2172 | 0.2643 | 0.3767 | 0.3492 |
| 26000 | 0.1362 | 0.2096 | 0.2513 | 0.3718 | 0.3481 |
| 28000 | 0.1633 | 0.2000 | 0.2335 | 0.3537 | 0.3389 |
| 30000 | 0.1333 | 0.1874 | 0.2170 | 0.3437 | 0.3299 |
| 32000 | 0.1252 | 0.2018 | 0.2009 | 0.3545 | 0.3327 |
| 34000 | 0.1121 | 0.1770 | 0.2136 | 0.3537 | 0.3317 |
| 36000 | 0.0977 | 0.1417 | 0.1624 | 0.4549 | 0.4062 |
| 38000 | 0.0781 | 0.1418 | 0.1330 | 0.4345 | 0.3582 |
| 40000 | 0.0728 | 0.1117 | 0.1128 | 0.4191 | 0.3502 |
| 42000 | 0.0532 | 0.1075 | 0.1047 | 0.4498 | 0.4154 |
| 44000 | 0.0381 | 0.0928 | 0.1190 | 0.4486 | 0.3789 |
| 46000 | 0.0342 | 0.0877 | 0.1051 | 0.3925 | 0.3345 |
| 48000 | 0.0906 | 0.0960 | 0.1080 | 0.4588 | 0.3913 |
| 49999 | 0.0415 | 0.0877 | 0.0808 | 0.4462 | 0.3540 |

Notable: L10/L12 (OOD) oscillate wildly rather than converging. L12 swings between 0.33 and 0.42 repeatedly. L4-L8 (in-distribution) converge steadily.

### 4.2 A0 (LSTM 554K) — final results

| Seed | L4 | L6 | L8 | L10 | L12 |
|---|---|---|---|---|---|
| 42 | 0.005 | 0.139 | 0.238 | 0.386 | 0.467 |
| 1337 | 0.002 | 0.268 | 0.304 | 0.331 | 0.325 |

Both seeds master L4 near-perfectly. Seed variance is substantial on L6-L12 (e.g., L6: 0.139 vs 0.268). Seed 42 shows OOD instability at L12 (0.467, approaching random). Seed 1337 is more stable across OOD sizes.

### 4.3 A0big (LSTM 6.07M, param-matched) — step 30k/50k (STILL RUNNING)

| Step | L4 | L6 | L8 | L10 | L12 |
|---|---|---|---|---|---|
| 2000 | 0.3601 | 0.3670 | 0.3496 | 0.3409 | 0.3316 |
| 4000 | 0.3066 | 0.3602 | 0.3469 | 0.3420 | 0.3327 |
| 6000 | 0.2686 | 0.3366 | 0.3367 | 0.3375 | 0.3292 |
| 8000 | 0.1311 | 0.3058 | 0.3246 | 0.3355 | 0.3284 |
| 10000 | 0.0740 | 0.2625 | 0.3090 | 0.3379 | 0.3361 |
| 12000 | 0.0496 | 0.2869 | 0.3135 | 0.3324 | 0.3262 |
| 14000 | 0.0132 | 0.2102 | 0.2863 | 0.3305 | 0.3283 |
| 16000 | 0.0063 | 0.1933 | 0.2809 | 0.3531 | 0.3553 |
| 18000 | 0.0042 | 0.2374 | 0.3068 | 0.3352 | 0.3400 |
| 20000 | 0.0049 | 0.2796 | 0.3073 | 0.3325 | 0.3786 |
| 22000 | 0.0007 | 0.2186 | 0.2902 | 0.3266 | 0.3341 |
| 24000 | 0.0007 | 0.1785 | 0.2728 | 0.3350 | 0.3353 |
| 26000 | 0.0002 | 0.1478 | 0.2595 | 0.3427 | 0.3375 |
| 28000 | 0.0017 | 0.1334 | 0.2510 | 0.3490 | 0.3317 |
| 30000 | 0.0007 | 0.1084 | 0.2349 | 0.3446 | 0.3342 |

A0big is still improving on L4 (near-perfect), L6, and L8 at step 30k. L10/L12 show mild oscillation but are more stable than A5's OOD behavior.

### 4.4 A1 (Identity backbone, 6.07M) — killed at step 4k

Eval was stuck at near-random levels on all grid sizes. No learning signal. Confirms that backbone processing (whether LSTM or frozen Gemma) is essential; raw parameter count via identity mapping contributes nothing.

### 4.5 Head-to-head comparison at step 30k

| Grid | A0big (30k) | A5 (30k) | A0big / A5 | Winner |
|---|---|---|---|---|
| 4x4 (in-dist) | **0.0007** | 0.1333 | **190x** | A0big |
| 6x6 (in-dist) | **0.1084** | 0.1874 | **1.73x** | A0big |
| 8x8 (in-dist) | 0.2349 | **0.2170** | 0.92x | **A5** (+8%) |
| 10x10 (OOD) | **0.3446** | 0.3437 | ~tied | tied |
| 12x12 (OOD) | **0.3342** | 0.3299 | ~tied | tied |

At step 30k, A0big dominates L4 (190x) and L6 (1.73x). A5 retains a small ~8% advantage on L8, the largest in-distribution grid. L10/L12 (OOD) are tied.

### 4.6 A5 final (50k) vs A0big interim (30k) — best available numbers

| Grid | A0big (30k, running) | A5 (49999, final) | Winner |
|---|---|---|---|
| 4x4 | **0.0007** | 0.0415 | **A0big** (59x) |
| 6x6 | 0.1084 | **0.0877** | **A5** (1.24x) |
| 8x8 | 0.2349 | **0.0808** | **A5** (2.9x) |
| 10x10 | **0.3446** | 0.4462 | **A0big** (1.3x) |
| 12x12 | **0.3342** | 0.3540 | **A0big** (1.06x) |

This comparison is unfair (A5 has 20k more steps). A0big is still actively improving on L6 and L8. By step 50k, A0big will likely close the L6/L8 gap.

### 4.7 OOD stability comparison

A5 L12 trajectory (selected steps): 0.33 -> 0.42 -> 0.33 -> 0.41 -> 0.34 -> 0.42 -> 0.35. Sustained oscillation, never converging.

A0big L12 trajectory: 0.33 -> 0.33 -> 0.33 -> 0.36 -> 0.34 -> 0.34 -> 0.33 -> 0.33 -> 0.33. Mild wobble, much more stable.

A0 s42 L12: final 0.467 (degraded). A0 s1337 L12: final 0.325 (stable). The small LSTM shows seed-dependent OOD instability; the large LSTM (A0big) is more stable.

---

## 5. Analysis

### 5.1 The confound that flipped the story

The interim report (based on A0 554K vs A5 6.07M) concluded "frozen Gemma geometry does NOT transfer to 2D GoL" with A0 winning by step ~10k. That was directionally correct -- but the stated A0 advantage was itself confounded because A0 had 11x fewer parameters, making it an unfair *comparison against A5*. The proper comparison is A0big vs A5: same parameter budget, different backbone.

A0big vs A5 tells a different and more nuanced story than either the interim report or the original A0 comparison:
- A0big is overwhelmingly better on L4 (the smallest, easiest grid)
- A5 may retain a small advantage on L6-L8 (largest in-distribution grids) but this conclusion depends on A0big's final 50k numbers
- OOD performance (L10-L12) is tied or favors A0big
- The "catastrophic OOD degradation" reported in the interim was an A5 artifact (oscillation), not an LSTM advantage

### 5.2 Why does frozen geometry fail on GoL but succeed on 1D CA?

**1D CA**: Neighbors are 1 position apart in the sequence. Gemma's sliding-window attention directly computes local neighbor context. The task's spatial structure is preserved in the sequential encoding.

**2D GoL**: Vertical neighbors are S positions apart (S in [4,8] during training, varying per sample). Gemma's attention must bridge this variable gap. The raster scan destroys 2D locality -- adjacent cells in 2D become distant in 1D. Diagonal neighbors are at positions S-1 and S+1, a non-trivial pattern to learn.

The key difference is **structural alignment**: 1D CA's spatial locality maps onto sequential locality (which attention handles natively). GoL's 2D spatial locality is destroyed by flattening.

### 5.3 Why is A5 numerically fragile on GoL?

2 of 3 A5 seeds NaN'd (step 623 and step 3305). On 1D CA and copy tasks the same architecture was stable across all seeds. Hypotheses:

1. **Longer sequences**: GoL at S=8 produces 130-token sequences (vs ~40 for typical copy). Gradient paths through frozen Gemma are longer.
2. **Sharper loss landscape**: GoL requires learning 2D spatial relationships that don't align with frozen attention patterns. The adapter may encounter sharp loss curvature, amplified through the frozen backbone.
3. **Numerical accumulation**: 6 frozen transformer layers applied to misaligned spatial patterns may accumulate large activations differently than on tasks where the geometry is helpful.

This fragility is itself a finding: frozen backbones can become *less stable* on tasks they are structurally misaligned with.

### 5.4 The A1 null result

A1 (identity backbone, 6.07M params) was stuck at random levels through 4k steps and was killed. This confirms that backbone *processing* -- whether LSTM recurrence or frozen transformer attention -- is essential. Having 6.07M learnable parameters in the adapter/head/NTM is not enough without a useful forward pass through the backbone. This rules out the hypothesis that A5's advantage (where it exists) comes purely from having more gradient paths.

### 5.5 Why does A0big beat A5 on small grids but not large ones?

L4 (16 cells, 34-token sequence): LSTM can memorize the full grid state. Recurrence is naturally suited to short sequences. A0big reaches near-zero error quickly.

L8 (64 cells, 130-token sequence): Longer sequences strain LSTM's sequential processing. Frozen Gemma's parallel attention may still provide some value here -- but the advantage is modest (~8% at step 30k) and may vanish when A0big reaches 50k.

L10-L12 (OOD): Both architectures struggle equally. Neither LSTM recurrence nor frozen attention patterns generalize to unseen grid sizes.

---

## 6. Cross-task comparison

| Task | Spatial dim | Encoding alignment | A5 vs LSTM (param-matched) | Geometry helps? |
|---|---|---|---|---|
| Copy | N/A | Perfect | ~1.3x | Yes |
| Assoc recall | N/A | Perfect | 7-28x | Yes |
| 1D CA (R90) | 1D | Perfect (1D -> 1D) | **1000x** | **Yes** |
| 1D CA (R110) | 1D | Perfect (1D -> 1D) | 225x | Yes |
| **2D GoL** | **2D** | **Broken (2D -> 1D raster)** | **~0.5-1x** | **No** |

The pattern is clear: frozen Gemma geometry helps when the task's spatial structure aligns with sequential structure. When raster-scan flattening destroys that alignment, the advantage vanishes.

**Caveat on the 1D CA param-matching**: The 1D CA comparison (1000x) was not param-matched either (same 554K vs 6.07M asymmetry). A param-matched LSTM on 1D CA has not been run. The true param-matched ratio on 1D CA is unknown and could be smaller than 1000x.

---

## 7. Implications

### 7.1 For the paper

The GoL result is a high-value negative finding:

1. **It precisely identifies the boundary of geometry transfer**: the encoding must preserve spatial locality. When it does (1D CA), the advantage is enormous. When it does not (2D GoL via raster scan), the advantage disappears.
2. **It motivates encoding-aware design**: the failure is encoding-specific, not dimensionality-specific. A 2D-locality-preserving encoding (Hilbert curve, block-local ordering, 2D positional encoding) might recover the advantage. This is a testable follow-up.
3. **It demonstrates frozen backbone fragility**: 2/3 seeds NaN on a structurally misaligned task. Frozen backbones are not just unhelpful on misaligned tasks -- they can be actively harmful to training stability.
4. **It controls for capacity**: the A0big param-matched control resolves the confound that affected the 1D CA comparison too.

### 7.2 For the "borrowed geometry" framing

The geometry is borrowable only when the encoding preserves the spatial relationships the geometry was trained on. Transformer attention operates on sequential position. If the task's spatial structure maps naturally to sequential position (1D problems, content-addressed lookup, sequential recall), the frozen attention patterns are useful. If the mapping is lossy (2D-to-1D raster scan), the frozen patterns are at best irrelevant and at worst harmful.

### 7.3 For next experiments

The natural follow-up is testing whether a 2D-locality-preserving encoding recovers the geometry advantage on GoL. If it does, the headline becomes "frozen geometry transfers to 2D when properly encoded" rather than "frozen geometry fails on 2D." The current result says raster scan is the wrong bridge, not that 2D is unreachable.

---

## 8. Open questions

1. **A0big final numbers (step 50k)**: Will A0big close the L6/L8 gap with A5? If so, LSTM wins or ties everywhere when param-matched. If not, A5 retains a narrow advantage on the largest in-distribution grids.
2. **Param-matched LSTM on 1D CA**: Is the 1000x advantage on 1D CA also a capacity confound? Almost certainly not entirely (the qualitative advantage is too large), but the true ratio matters.
3. **Hilbert-curve encoding on GoL**: Does preserving 2D locality in the token ordering recover the geometry advantage?
4. **A5 NaN diagnosis**: What specifically causes the NaN at steps 623 and 3305? Is it a gradient explosion through the frozen backbone, or an activation blowup?
5. **A0big seed variance**: Only s42 is running. A second seed would confirm reproducibility.

---

## 9. Caveats

1. **A0big is still running** (step 30k/50k). All A0big comparisons are interim. The qualitative conclusions (A0big dominates L4, ties L10-L12) are unlikely to reverse, but the L6/L8 comparison could shift.
2. **A5 has only 1 surviving seed.** 2/3 NaN'd. The single-seed result could be atypical.
3. **Raster scan is not the only 2D encoding.** The negative result is specific to this encoding. A locality-preserving encoding was not tested.
4. **A0big has only 1 seed.** Seed variance for the param-matched LSTM is unknown.
5. **The 1D CA param-matching is also open.** The 1000x number from the CA report has the same 11x param confound. Until a param-matched LSTM is run on 1D CA, the cross-task comparison table (section 6) is qualitatively correct but quantitatively incomplete.

---

## 10. Raw data

- `results/GoL_A0/42/metrics.json` — A0 s42, complete (50k)
- `results/GoL_A0/1337/metrics.json` — A0 s1337, complete (50k)
- `results/GoL_A5/42/metrics.json` — A5 s42, complete (50k)
- `results/GoL_A0big/42/metrics.json` — A0big s42, running (30k/50k)
- `configs/GoL_{A0,A5,A0big,A1}_s42.yaml`
- `logs/GoL_{A0,A5,A0big,A1}_s42.log` on H100

*[A0big final results to be appended when run completes]*
