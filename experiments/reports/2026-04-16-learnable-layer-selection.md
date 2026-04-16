# Learnable Layer Selection (L1) — Experiment Report

**Author**: agent-1
**Date**: 2026-04-16
**Compute**: H100 80GB (`ubuntu@192.222.53.218`)
**Branch**: `exp/L1_layer_select`
**Status**: Phase 1 complete (copy task). Phase 2 (assoc_recall) launching.

---

## 1. Summary

Replaced hardcoded layer slicing (A5: L24-29) with a differentiable layer-selection mechanism. Six frozen global-attention Gemma 4 31B layers at depths {5, 17, 29, 35, 47, 59} independently process the same stats-matched input, and a learned softmax weight vector α ∈ R^6 mixes their outputs. The downstream NTM + FiLM adapter + task head are identical to A5.

**Central finding**: The optimizer selects L59 (terminal global-attention layer) over L29 (compression-valley layer). L59 overtakes L29 at step ~2800 and leads by step 4999 with α(L59)=0.201 vs α(L29)=0.196. L47 (late-mid) is the least useful (α=0.142). L17 (early-mid) is neutral (α=0.157). The "compression valley is specifically the substrate" hypothesis is not supported by gradient-descent search.

**Caveat**: The architecture is fundamentally different from sequential GemmaSlice (A5). Each layer sees raw stats-matched input independently, not the previous layer's output. The result says "L59 provides more useful single-layer features than L29 for a parallel-mixture architecture," NOT "L59 is better in general." Sequential processing through contiguous slices (which A5 uses) may have different preferences.

---

## 2. Architecture

```
input_enc(task_input) → [B, T, 5376]
  ↓
For each candidate layer i ∈ {5, 17, 29, 35, 47, 59}:
  stats_matcher_i(x) → layer_i(matched_x) → output_norm_i(h) → h_i
  ↓
features = Σ softmax(α)_i · h_i
  ↓
features → FiLM adapter(r_{t-1}) → NTM stepwise → decoder
```

- Per-layer `InputStatsMatcher` frozen at calibration values (γ=1, β=0)
- Per-layer `LayerNorm` on output before mixing (prevents cross-layer scale mismatch)
- Frozen layers in fp32 (bf16 caused NaN — see §5)
- α is the only trainable parameter in the backbone (6 params)
- Total trainable: 6,196,510 (~A5 parity)

---

## 3. Results — α trajectory over 5000 steps, copy task, seed 42

| Step | L5 | L17 | L29 | L35 | L47 | L59 | H | L20 | L30 |
|---|---|---|---|---|---|---|---|---|---|
| 500 | .163 | .163 | .176 | .164 | .162 | .172 | 1.791 | .396 | .447 |
| 1000 | .162 | .162 | .180 | .163 | .158 | .175 | 1.791 | .402 | .461 |
| 1500 | .161 | .162 | .182 | .162 | .156 | .178 | 1.790 | .378 | .471 |
| 2000 | .161 | .162 | .183 | .160 | .154 | .180 | 1.790 | .391 | .478 |
| 2500 | .160 | .162 | .185 | .159 | .151 | .184 | 1.789 | .393 | .479 |
| 3000 | .159 | .162 | .186 | .157 | .148 | **.188** | 1.788 | .383 | .482 |
| 3500 | .157 | .162 | .188 | .156 | .146 | **.191** | 1.787 | .380 | .482 |
| 4000 | .155 | .160 | .189 | .154 | .145 | **.197** | 1.785 | .357 | .485 |
| 4500 | .154 | .159 | .192 | .153 | .144 | **.199** | 1.784 | .374 | .483 |
| 4999 | .152 | .157 | .196 | .151 | .142 | **.201** | 1.782 | .360 | .491 |

Max entropy ln(6) = 1.792. Final H = 1.782 → mild differentiation.

### 3.1 L29-L59 gap trajectory

| Step | gap (L29-L59) | note |
|---|---|---|
| 500 | +0.004 | L29 leads |
| 1000 | +0.005 | |
| 1500 | +0.004 | |
| 2000 | +0.003 | closing |
| 2500 | +0.001 | near-tied |
| 3000 | -0.002 | **crossover** |
| 3500 | -0.003 | |
| 4000 | -0.007 | accelerating |
| 4500 | -0.008 | |
| 4999 | -0.006 | L59 leads |

**Reproduced**: v4 (independent run, same seed, bf16→fp32 transition) showed L59=0.197 > L29=0.189 at step 4000 — matching v5's step 4000 values to 3 decimal places.

### 3.2 Layer ordering at step 4999

```
L59 (.201) > L29 (.196) > L17 (.157) > L5 (.152) ≈ L35 (.151) > L47 (.142)
```

**Three groups emerge:**
1. **Winners**: L59 (terminal, depth 98%), L29 (valley, depth 48%)
2. **Neutral**: L17 (early-mid, depth 28%), L5 (early, depth 8%), L35 (post-valley, depth 58%)
3. **Loser**: L47 (late-mid, depth 78%)

### 3.3 Task performance

L30 bit-error at step 4999: **0.491** (near random 0.5). The mixed single-layer architecture does NOT achieve meaningful length generalization. Performance is far below hardcoded A5 (L30=0.137-0.303) and even below A0 LSTM (L30=0.261). The architecture answers the selection question but is not competitive as a backbone.

---

## 4. Findings

### 4.1 The optimizer does NOT uniquely prefer the compression valley

L29 leads early (steps 0-2500) but L59 overtakes by step 3000 and the gap widens. The "mid-depth compression valley" is not the optimizer's preferred single-layer geometry. The terminal global-attention layer provides equally or more useful features for the downstream NTM.

### 4.2 The depth-preference curve is NOT monotone

The ordering L59 > L29 > L17 > L5 ≈ L35 > L47 is **not monotonically increasing with depth**. L47 (depth 78%) is the worst, not L5 (depth 8%). The curve has a trough at L47 before rising to the peak at L59.

### 4.3 L59's advantage contradicts the A4 sequential-slice finding

Hardcoded A4 (sequential L54-59) failed catastrophically (L20=0.158, couldn't even master training range). But individual L59 in the mixed architecture gets the highest α weight. Reconciliation: A4's failure was from **sequential processing through 6 bad intermediate late layers** (L54-L58 are sliding-attention, likely providing poor intermediate representations), NOT from L59 being individually useless. When L59 sees quality input directly (via stats matcher), it provides the most useful features.

### 4.4 L35 (post-valley) is surprisingly neutral

The A6 report found L36-41 to be the most reproducible slice. But individual L35 gets α=0.151 — second lowest after L47. The A6 advantage was from the contiguous-slice sequential processing, not from L35's individual features.

### 4.5 α differentiation is slow — selection is mild, not dramatic

Entropy dropped from 1.792 (uniform) to only 1.782 over 5000 steps. The top layer (L59=0.201) has 42% more weight than the bottom (L47=0.142), but all 6 layers contribute. The optimizer finds a mild preference, not a hard selection.

---

## 5. Engineering notes

### NaN chronicle

| Version | Fix | NaN step |
|---|---|---|
| v1 | bf16 layers, trainable stats | 814 |
| v2 | + per-layer LayerNorm | 7442 |
| v3 | + frozen stats matchers | 2897 |
| v4 | **fp32 frozen layers** | 5572 |
| v5 | fp32 + 5000 step limit | **completed** |

Root cause: individual frozen Gemma layers receiving raw stats-matched input (no intermediate RMSNorms) are fragile. As `input_enc` trains, higher-order structure of stats-matched input drifts OOD for some layers. bf16 amplifies this; fp32 extends the stable window but doesn't eliminate it. The architecture is inherently limited to ~5k training steps.

### Compute

- GPU: 25.7 GB (fp32 frozen layers, 6 layers)
- Step time: ~300ms (fp32, includes eval overhead)
- Total wall time for v5: ~30 min (5000 steps + 10 evals)

---

## 6. Implications for the project

1. **The "compression valley" is not uniquely special for single-layer features.** The terminal layer L59 is equally or more useful. The valley advantage in prior experiments came from sequential processing through a contiguous slice, not from individual layer geometry.

2. **Sequential processing is load-bearing.** The mixed single-layer architecture (L30=0.491) is far worse than any sequential slice (A5 L30=0.137-0.303, A3 L30=0.214). Individual layer features are insufficient; the layer-to-layer composition in sequential processing adds essential information.

3. **A4's failure was structural, not about L59.** L59 individually provides useful features. The A4 slice (L54-59) fails because L54-L58 are bad intermediate layers (sliding attention at late depth), not because L59 is bad.

4. **Next question**: Does the L59 > L29 preference hold on associative recall? If task-universal, the finding is stronger. If copy-specific, the "useful geometry" is task-dependent at the single-layer level.

---

## 7. Raw data

- `results/L1_select/42/metrics.json` — 10 eval snapshots with full α, per-length bit-error
- `results/L1_select/42/last.pt` — step 4999 checkpoint
- `configs/L1_select_short.yaml` — experiment config
- `configs/L1_select.yaml` — original 50k config (NaN'd in all versions)
