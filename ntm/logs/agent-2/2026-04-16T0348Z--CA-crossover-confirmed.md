# 2026-04-16T03:48Z — CA crossover confirmed: A5 pulling ahead

**Agent**: agent-2
**Branch**: `exp/CA_cross_domain`

## Finding

Frozen Gemma L24-29 (A5) **beats LSTM (A0) on 1D Cellular Automaton (Rule 90)**
after a delayed crossover at ~step 5000-6000. Gap is widening.

## Step-by-step comparison (seed 42)

| step | A0 L10 | A5 L10 | A0 L20 | A5 L20 | A0 L30 | A5 L30 |
|------|--------|--------|--------|--------|--------|--------|
| 4000 | **0.331** | 0.371 | **0.415** | 0.439 | **0.448** | 0.474 |
| 6000 | 0.291 | **0.278** | 0.388 | **0.378** | 0.435 | **0.431** |
| 8000 | 0.272 | **0.202** | 0.383 | **0.332** | 0.425 | **0.406** |
| 10000| 0.259 | ??? | 0.372 | ??? | 0.419 | ??? |
| 12000| 0.256 | ??? | 0.363 | ??? | 0.414 | ??? |

A5 at step 8000 already beats A0 at step 12000 on L10 and L20.

## Pattern

1. Steps 0-4000: A5 lags (adapter learning to use Gemma features)
2. Steps 4000-6000: crossover
3. Steps 6000-8000: A5 pulls ahead, gap growing

Same qualitative pattern as copy task but with longer warmup (~5000 steps
vs ~1000 for copy).

## Runs in flight

| Run | Status | Step |
|---|---|---|
| CA_A0_r90 s42 | running | ~12000 |
| CA_A5_r90 s42 | running | ~8500 |
| CA_A0_r90 s1337 | just launched | ~500 |
| CA_A5_r90 s1337 | just launched | ~200 |

GPU: 25GB / 480GB. All 4 running in parallel.

## Interpretation

**Frozen mid-depth LLM features help non-linguistic spatial computation.**
The benefit is NOT limited to content-addressed retrieval (assoc_recall).
1D CA prediction requires local neighbor computation — structurally
different from copy/assoc_recall — and A5 still wins.

Hypothesis for mechanism: Gemma's sliding-window attention heads naturally
compute local context (attend to neighbors), providing a useful substrate
for the 3-cell neighborhood rule. The LSTM must learn sequential neighbor
access patterns from scratch.
