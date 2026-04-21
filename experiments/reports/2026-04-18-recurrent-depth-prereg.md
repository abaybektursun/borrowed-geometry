# Pre-Registration: Recurrent Depth — K-Cycle Frozen Slice

**Date:** 2026-04-18
**Author:** Agent 2
**Branch:** `exp/extract-recurrent-depth`

## Motivation

PR #18 (Dyck-2 depth scaling) showed that frozen Gemma slices of 6, 12, and
18 distinct layers ALL plateau at L30 bit_err ≈ 0.035 on Dyck-2 bracket
completion. More unique layers did not break the hierarchical ceiling.

But that experiment varied the number of *distinct* frozen layers. It did not
test *iterative depth* — cycling the same 6-layer slice multiple times,
Universal-Transformer-style. This is a fundamentally different axis: distinct
layers add new weight matrices; recurrent depth re-uses the same weights with
updated hidden states, giving the network more sequential compute steps on the
same geometric substrate.

## Hypothesis

The Dyck-2 ceiling at ~0.031 is a **substrate boundary**, not a depth
bottleneck. The frozen weights encode a fixed function (approximately
linear-sequential). Cycling that function K times composes K copies of the
same linear map — it cannot produce the unbounded-depth recursion that Dyck-2
bracket nesting requires.

## Architecture

Standard A7 pipeline with `RecurrentDepthGemmaSlice`:
- Input: `x → input_enc → stats_matcher → h₀`
- Cycle k=1..K: `h_k = GemmaSlice(h_{k-1})` (same frozen L24-29 weights)
- Output: `h_K → decoder`

K ∈ {2, 4, 8}. Baseline K=1 = existing A7.

No per-cycle gate initially. Stats matcher applied once before cycle 1.

## Predictions

### Scenario A — Depth bottleneck (K breaks ceiling)
K=4 or K=8 drives Dyck-2 L30 below 0.015. Would mean the frozen function
IS capable of hierarchical processing but needs iterative application.
Probability: **15%**. Reasoning: PR #18 already showed 18 distinct layers
(3× more compute) don't help. K-cycling uses the same 6 weights, so it's
even less likely to unlock new capability.

### Scenario B — Substrate bottleneck (all K plateau) ← MY BET
All K values plateau at L30 ≈ 0.031 ± 0.005. Would confirm the ceiling is
structural: frozen attention heads compute a fixed function that cannot
perform unbounded nesting regardless of iteration count.
Probability: **75%**. Reasoning: consistent with PR #18 (more layers = same
ceiling) and the "linear-sequential computation library" framework.

### Scenario C — Intermediate / collapse
K=2 marginal improvement, K=4-8 collapses (NaN, diverges, or degrades below
K=1). Would suggest cycling introduces instability without useful depth.
Probability: **10%**. Reasoning: repeated frozen attention may amplify
distribution drift across cycles.

## Expected K-vs-Loss Curve

```
bit_err (L30)
0.04 ┤ ■───────■───────■───────■    (Dyck-2: flat across K)
     │
0.02 ┤
     │
0.00 ┤ ■───────■───────■───────■    (copy: flat at ~0)
     └──┬───────┬───────┬───────┬
        1       2       4       8    K (cycles)
```

GoL Hilbert: expect flat at L8 ≈ 0.129 across all K.

## Control Checks
- Copy task K={2,4,8} must remain at L30 ≈ 0 (working task should not break)
- If copy degrades with K, the cycling mechanism itself is harmful
- Wall-time per step should scale ~linearly with K

## Tasks (9 runs total)

| Config | Task | K | Steps |
|--------|------|---|-------|
| RD2_dyck2_s42 | Dyck-2 k=2 | 2 | 50k |
| RD4_dyck2_s42 | Dyck-2 k=2 | 4 | 50k |
| RD8_dyck2_s42 | Dyck-2 k=2 | 8 | 50k |
| RD2_gol_hilbert_s42 | GoL hilbert | 2 | 50k |
| RD4_gol_hilbert_s42 | GoL hilbert | 4 | 50k |
| RD8_gol_hilbert_s42 | GoL hilbert | 8 | 50k |
| RD2_copy_s42 | copy | 2 | 50k |
| RD4_copy_s42 | copy | 4 | 50k |
| RD8_copy_s42 | copy | 8 | 50k |

## Decision Criteria

- **Scenario A confirmed if:** any K achieves Dyck-2 L30 < 0.015
- **Scenario B confirmed if:** all K within [0.026, 0.040] on Dyck-2 L30
- **Paper impact:** B strengthens "substrate boundary is structural, not
  depth-limited" — recurrence over the same geometry doesn't help either
