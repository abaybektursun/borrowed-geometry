# Depth control summary (post A3 v2 + A4 v2 on GH200)

All three slices trained 50k on the same hyperparameters, using
per-layer-matched stats calibration (908 tokens of English prose).

| Run | Layers | Stats | Step | L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **A5/42** (primary) | **L24-29 valley** | L24 (287 tok) | 49999 | 0.000 | 0.000 | **0.137** | 0.234 | 0.339 | 0.390 | 0.415 | 0.437 |
| **A3/42 v2** (fork) | **L0-5 early** | L0 (908 tok) | 49999 | 0.000 | 0.0001 | **0.234** | 0.358 | 0.395 | 0.454 | 0.456 | 0.466 |
| **A4/42 v2** (fork) | **L54-59 late** | L54 (908 tok) | 49999 | 0.000 | 0.000 | **0.372** | 0.412 | 0.438 | 0.462 | 0.470 | 0.475 |

**Ratios on L30** (lower is better): valley 1.00× (baseline), early 1.71×, late 2.71×.

**Key interpretation**:

1. **Valley > early > late on every OOD length.** Strict monotonic ordering.
2. **All three fit training range perfectly** (L20 ≈ 0 for all) — so the ordering is purely about length generalization, not basic fitting.
3. **A4 with wrong (L24) stats had completely failed** (final L10 = 0.285) — A4 v2 with correct L54 stats converges in-dist but still fails OOD. The depth effect is not just a calibration artifact.
4. **A3 with wrong (L24) stats performed similarly** to A3 v2 with correct L0 stats (partial GH200 data from step 40k showed L30 ≈ 0.21). Early layers are more forgiving of stats mismatch than late layers — consistent with early layers having wider natural distributions.

**Still needed**:
- Seed 1337 variance for A3 and A4 (launched on GH200; fork responsibility).
- Finer depth sweep: A5 at L22-27, L26-31, or single-slice positions between the valley and the boundaries.
- Extended eval length (L160, L200, L300) to establish how far generalization extends.
- Instrumentation data (per-layer attention entropy, NTM addressing diagnostics) from a full 50k instrumented A5 run.
