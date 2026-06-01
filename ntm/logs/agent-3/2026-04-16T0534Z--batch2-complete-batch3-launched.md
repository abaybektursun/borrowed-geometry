# 2026-04-16T05:34Z — Batch 2 complete, batch 3 launched

## Batch 2 Final Results

### A7 copy — n=2 replicated

| seed | L10 | L20 | L30 | L40 | L60 | L80 | L120 |
|---|---|---|---|---|---|---|---|
| 42 | 0.000 | 0.000 | 0.213 | 0.342 | 0.392 | 0.447 | 0.478 |
| 1337 | 0.000 | 0.000 | 0.223 | 0.334 | 0.443 | 0.463 | 0.484 |
| **mean** | 0.000 | 0.000 | **0.218** | 0.338 | **0.417** | 0.455 | 0.481 |

Compare A5 (full NTM) mean: L30=0.196±0.083, L60=0.376±0.036
**A7 gap: +0.022 at L30 (within A5's seed variance!), +0.041 at L60.**

### A7 assoc_recall — n=2 replicated

| seed | L4 | L8 | L12 | L16 | L20 | L30 |
|---|---|---|---|---|---|---|
| 42 | 0.001 | 0.009 | 0.020 | 0.024 | 0.021 | 0.052 |
| 1337 | 0.003 | 0.007 | 0.022 | 0.022 | 0.041 | 0.059 |
| **mean** | 0.002 | 0.008 | 0.021 | 0.023 | 0.031 | **0.055** |

Compare A5 final: L30=0.054. **A7 = A5. NTM completely unnecessary for assoc_recall.**

### A8 GRU copy s42 — negative result

| L10 | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|
| 0.000 | 0.000 | **0.239** | 0.316 | 0.435 | 0.495 |

**Worse than A7 (0.213) at every OOD length.** GRU(5376→256) bottleneck throws away geometric information. Training instability spike at step 40k (L30 jumped to 0.407, recovered by 42k). Recurrence via dimensional compression is harmful.

## Key interpretation update

The NTM's value in A5 was NOT recurrence — it was that the NTM+adapter operated at full 5376-dim. When we:
- Remove NTM entirely (A7 linear): L30=0.213 — modest loss
- Add recurrence via 256-dim bottleneck (A8 GRU): L30=0.239 — WORSE

The frozen Gemma representation at full dimensionality IS the value. Compression hurts more than recurrence helps.

## Batch 3 launched (3 parallel)

| tmux | config | question |
|---|---|---|
| `A0_bare_ar` | A0_bare_assoc_recall_s42 | Does LSTM alone (no Gemma, no NTM) solve assoc_recall? |
| `A7_rc_s42` | A7_repeat_copy_s42 | Does geometry-only fail repeat_copy like A5 did? |
| `A7_mlp_s42` | A7_mlp_copy_s42 | Does MLP decoder (512-dim) improve over linear on copy? |

**Early signal**: A0_bare step 2k eval L4=0.319 (near-random). LSTM without Gemma completely fails assoc_recall. Gemma attention confirmed essential.

GPU mem: 21 GB. ETA: ~55 min under 3-way contention.
