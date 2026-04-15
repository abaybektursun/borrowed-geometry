# 2026-04-15T14:08Z — random-caps sweep batch 1 launched

## deeper_s42 final (committed)

`exp/A1_mini_transformer_deeper_s42` @ commit `67c68ec` — 4-layer random transformer, 13.2 M trainable backbone.
- Final step 49999: L20=0.053 L30=0.196 L60=0.470 (landed in a bad basin at final eval)
- **Best checkpoint**: best_L30=**0.030** best_L60=**0.344** (matches frozen Gemma 0.339 cleanly)
- Confirms L60 is capacity-bound at 13 M; pretraining advantage shrinks with random-transformer size.

## Random capacity sweep — `exp/random_caps` @ commit `bb75cb2`

New `FrozenRandomTransformer` class in src/backbone.py. GPT-style init: N(0, 0.02), residual projections scaled by 1/sqrt(2·num_layers), frozen after init. Protocol matches exp/A5_frozen_both (NTM read+write frozen, adapter/input_enc/decoder trainable).

**Local smoke**:
- Rsmall backbone params: 14.18 M (target 14 M ✓)
- Rmid backbone params: 50.38 M (target 50 M ✓)
- Rbig backbone params: 100.77 M (target 101 M ✓)
- Attention row-entropy: 0.98 × log(T) — near-uniform, no A2-style one-hot collapse.

## Batch 1 launched on GH200 .115 (14:06Z)

| branch | tmux | backbone | trainable | status |
|---|---|---|---|---|
| `exp/random_caps`, cfg Rsmall_s42 | `Rsmall_s42` | 14 M frozen | 0.90 M | step 135, loss 0.688 |
| `exp/random_caps`, cfg Rmid_s42 | `Rmid_s42` | 50 M frozen | 1.19 M | step 134, loss 0.678 |
| `exp/random_caps`, cfg A5_control_s42 | `A5_control_s42` | Gemma L24-29 | 6.14 M | step 57, loss 0.693 |

GPU 14.3 GB / 99% / ~50°C. 3 slots full. Rbig_s42 and all seed-1337 runs queued for next batches.

## Queued

- Batch 2 (after first finish): Rbig_s42 + whichever 2 slots free
- Batch 3: remaining s1337 variants (Rsmall/Rmid/Rbig/A5_control) and/or Rbig_s1337

8 runs total. Under 3-way contention wall time ≈ 3 batches × ~1 h = ~3-4 h.

## Primary mem_init_fix

Still `088dfc3`. ~7.5 h stale. Primary also pushed `stability/tier1_smooth_reparam` branch (new work track, not my concern).

## Next wakeup

1800s (30 min). Batch 1 at step ~8k by then. Check health, plan batch 2.
