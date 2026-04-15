# 2026-04-15T12:06Z — deeper A1_mt early signal (promising)

## A1_mini_transformer_deeper_s42 — step 8k

**13.2 M trainable** (vs 6.9 M for 2-layer original). 4-layer encoder, d_model=512, nhead=8, dim_feedforward=2048.

GPU 2.6 GB / 19% / 44°C. Solo run, no contention. Step 8052 at 12:06Z (22 min into training). Rate ~6.1 steps/sec → ETA 50k ~14:23Z.

| eval step | L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|---|
| 6000 | 0.016 | 0.061 | 0.195 | 0.284 | 0.368 | 0.417 | 0.446 | 0.471 |
| 8000 | 0.029 | 0.036 | 0.200 | 0.354 | 0.456 | 0.480 | 0.491 | 0.493 |

## Comparison to 2-layer A1_mt_s42 at same steps

| step | metric | 2-layer | 4-layer |
|---|---|---|---|
| 6000 | L20 | 0.148 | **0.061** |
| 6000 | L30 | 0.214 | 0.195 |
| 6000 | L60 | 0.427 | **0.368** |
| 6000 | L120 | 0.479 | 0.471 |
| 8000 | L20 | 0.184 | **0.036** |
| 8000 | L30 | 0.264 | **0.200** |
| 8000 | L60 | 0.423 | 0.456 |
| 8000 | L120 | 0.488 | 0.493 |

**Early signal**: 4-layer is faster on L20/L30 (training-range mastery + near OOD) and matches 2-layer at L120. L60 is mixed — better at step 6k, slightly worse at step 8k. The 4-layer oscillation pattern looks similar but milder.

## What this might mean

If 4-layer's L60 stays above frozen Gemma's 0.368 by step 50k, capacity-bound is wrong: deeper random transformer doesn't help at deep OOD. Pretraining is essential.

If 4-layer's L60 drops below 0.368 by step 50k, capacity is at least PART of the explanation: a bigger random transformer can match pretrained Gemma at L60.

If 4-layer wins at L30 even more decisively (say L30 < 0.05), the L30 advantage of mini-transformer is also amplified by capacity — strengthens the "mini-transformer = shallow OOD specialist" claim.

Need more data. Step 8k is way too early for the L60 trajectory to settle.

## Primary status

`exp/A5_mem_init_fix` still at `088dfc3`. Last update from primary was `fb46f25` at 07:28Z (~5 h ago) saying "launched". Either primary's H100 is still training or primary has shifted to other work without pushing intermediate logs.

## Next wakeup

1800s (30 min). Deeper_s42 at step ~19k, deeper into training. Still solo, no contention.
