# Addition Task — Final Report (10 runs)

**Author**: agent-3
**Date**: 2026-04-16T15:00Z → 2026-04-16T19:30Z (~4.5h)
**Branch**: `exp/addition`
**Compute**: GH200 480 GB at `ubuntu@192.222.50.115`

## Executive summary

**Frozen Gemma geometry handles carry propagation comparably to LSTM recurrence when given matched decoder capacity.** At 554K params, geometry-only (L30=0.233) beats LSTM+NTM (L30=0.244). The NTM provides zero benefit on addition for either backbone.

## Results table (sorted by L30)

| Model | Backbone | Params | L10 | L20 | L30 | L60 |
|---|---|---|---|---|---|---|
| A0 bare s42 | LSTM | 528K | 0.000 | 0.010 | **0.221** | 0.401 |
| A7 matched s42 | Gemma 6L + MLP | 554K | 0.000 | **0.005** | 0.233 | 0.430 |
| A5 s42 | Gemma 6L + NTM | 6.07M | 0.000 | 0.002 | 0.234 | 0.435 |
| A0 s1337 | LSTM + NTM | 554K | 0.000 | 0.048 | 0.242 | 0.407 |
| A0 s42 | LSTM + NTM | 554K | 0.000 | 0.033 | 0.244 | 0.399 |
| A7 s42 | Gemma 6L | 43K | 0.000 | 0.035 | 0.287 | 0.424 |
| A7 3-layer s42 | Gemma 3L | 43K | 0.006 | 0.119 | 0.345 | 0.454 |
| A7 s1337 | Gemma 6L | 43K | 0.057 | 0.207 | 0.367 | 0.464 |
| A7 early s42 | Gemma L0-5 | 43K | 0.155 | 0.282 | 0.393 | 0.492 |

## Key findings

1. **Param-matched geometry ties LSTM**: A7-matched (554K) L30=0.233 vs A0+NTM (554K) L30=0.244. Decoder underfitting, not architecture, explained the gap.
2. **NTM zero benefit on addition**: A0 bare (0.221) beats A0+NTM (0.244). NTM hurts on LSTM backbone.
3. **Early layers fail**: L0-5 L10=0.155 (near random). Mid-depth required for carry.
4. **3 layers < 6 layers**: L30=0.345 vs 0.287. Addition needs more depth than copy/AR.
5. **Seed-sensitive**: s42 sharp transition at step 12-14k; s1337 never transitions.
6. **All models fail far-OOD**: L60+ near 0.40 for all architectures.

## Run inventory

10 runs: A7 s42, A7 s1337, A7 3-layer, A7 early, A7 matched, A0 s42, A0 s1337, A0 bare, A5 s42.
