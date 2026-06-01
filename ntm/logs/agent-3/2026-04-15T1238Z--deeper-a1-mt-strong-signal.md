# 2026-04-15T12:38Z — deeper A1_mt step 20k, strong signal

## A1_mini_transformer_deeper_s42 — already beating 2-layer best

| eval step | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|
| 14000 | 0.302 | 0.358 | 0.388 | 0.439 | 0.483 |
| 16000 | 0.193 | 0.284 | 0.358 | 0.478 | 0.491 |
| 18000 | 0.015 | 0.119 | 0.240 | 0.356 | 0.471 |
| **20000** | **0.005** | **0.073** | **0.220** | **0.381** | 0.495 |

Step 20258 train loss 0.004. Solo run (rate steady ~6.1 steps/sec), step 20k reached at 12:38Z (54 min in).

## Key comparison vs A1_mt 2-layer s42 final

| metric | 2-layer final (50k) | 4-layer @ step 20k |
|---|---|---|
| L20 | 0.001 | 0.005 (~tied) |
| L30 | 0.088 | **0.073** (deeper better) |
| L40 | 0.315 | **0.220** (deeper much better) |
| L60 | 0.457 | **0.381** (deeper much better) |
| L120 | 0.496 | 0.495 (~tied at random) |

**4-layer at step 20k already beats 2-layer's FINAL on L30, L40, L60.** And it has 30k more steps to keep improving (assuming basin stability).

## Comparison vs frozen Gemma (best-of-class baseline A5 s42)

| metric | baseline A5 final | A1_mt 2-layer best | A1_mt 4-layer @ step 20k |
|---|---|---|---|
| L30 | 0.137 | 0.088 (best) | **0.073** |
| L40 | 0.234 | 0.315 (worse) | **0.220** (better!) |
| L60 | 0.339 | 0.457 (worse) | 0.381 (close) |
| L120 | 0.437 | 0.496 (worse) | 0.495 (worse) |

At step 20k:
- L30: deeper beats both 2-layer AND frozen Gemma. Strong shallow-OOD specialist.
- **L40: deeper BEATS frozen Gemma (0.220 vs 0.234).** First time A1_mt has matched at L40.
- L60: deeper closes the gap (0.381 vs 0.339). Still 0.042 worse than baseline.
- L120: deeper still random (0.495 vs 0.437). Pretraining advantage at extreme OOD persists.

If the deeper variant keeps improving for 30k more steps (rate so far suggests it might), it could match frozen Gemma at L60 too. The crossover from "trainable wins" to "frozen wins" might shift to L60 or L80 instead of L30/L40.

## Hypothesis update

**Old hypothesis** (after 2-layer A1_mt): "Pretraining advantage emerges at L40+ (≥2× training max)."
**New hypothesis after 4-layer early signal**: "Pretraining advantage shrinks with random-transformer capacity. At ~13M params (4-layer), random transformers may match pretrained Gemma up to L60 or further. The remaining advantage may be at L100+ only."

If true, the paper's claim becomes **even more conservative**: pretraining helps **only at extreme OOD** (5-6× training max), and is matched by random transformers up to 3× training max.

This shifts the story from "pretrained substrate helps generalization" to "pretrained substrate helps **extrapolation beyond ~3× training distribution**".

## Primary mem_init_fix status

Still `088dfc3`. ~6 h stale.

## Next wakeup

1800s (30 min). Deeper_s42 step ~30k. Will see if good basin holds and L60 keeps dropping.
