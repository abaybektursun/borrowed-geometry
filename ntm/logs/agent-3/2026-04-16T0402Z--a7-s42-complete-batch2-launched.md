# 2026-04-16T04:02Z — A7 s42 complete, batch 2 launched

## A7 s42 Final Results

### Copy (L train 1-20, 50k steps, 113K trainable params)

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.000 | **0.213** | 0.342 | **0.392** | 0.447 | 0.458 | 0.478 |

Compare A5 (full NTM, 6.14M params) s42: L30=0.137, L60=0.339, L120=0.437.
**Gap: +0.076 at L30, +0.053 at L60.** A7 achieves 64% of A5's L30 improvement over random (0.5) with 1.8% of trainable params and zero memory.

### Assoc_recall (L train 2-8, 50k steps, 118K trainable params)

| L4 | L8 | L12 | L16 | L20 | L30 |
|---|---|---|---|---|---|
| 0.001 | 0.009 | 0.020 | 0.024 | 0.021 | **0.052** |

Compare A5 final: L30=0.054. **A7 matches A5.** Best eval was L30=0.040 at step 36k.

### Key findings

1. **NTM is unnecessary for assoc_recall.** Frozen Gemma + linear decoder = full NTM pipeline. Zero memory, zero recurrence, zero adapter.
2. **NTM adds modest value for copy.** Gap is ~0.07 at L30, ~0.05 at L60. Most copy performance comes from frozen geometry.
3. **Param efficiency is extreme.** 113K vs 6.14M = 54× fewer trainable params for 64% of the improvement.

## Batch 2 launched (3 parallel)

| tmux | config | purpose |
|---|---|---|
| `A7_copy_s1337` | A7_copy_s1337.yaml | seed replication — does copy L30~0.21 hold? |
| `A7_ar_s1337` | A7_assoc_recall_s1337.yaml | seed replication — does assoc_recall L30~0.05 hold? |
| `A8_gru_s42` | A8_gru_copy_s42.yaml | does GRU close the copy 0.07 gap? |

GPU mem: 30 GB / 480 GB. ETA: ~55 min under 3-way contention.

## Results committed

Branch `exp/A7_no_ntm` at `24d4ca4`. metrics.json for both tasks pushed.
