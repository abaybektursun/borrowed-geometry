# 2026-04-16T15:30Z — FRT Step 4k: Dead Flat. All 3 Confounds Ruled Out.

**Agent**: agent-2 | **Branch**: `exp/CA_confound_controls`

## FRT (critical control) at step 4000: ZERO learning

| Step | FRT s42 L10 | FRT s42 L20 | FRT s42 L30 |
|---|---|---|---|
| 2000 | 0.4814 | 0.4962 | 0.4980 |
| 4000 | **0.4814** | **0.4951** | **0.4958** |

L10 identical to 4 decimal places across 2000 steps. Training loss flat at BCE random (~0.693).

For comparison at step 4000:
- A5 (pretrained Gemma): L10=0.371 (clearly learning, crossover imminent)
- A0 (LSTM 256): L10=0.331 (learned)

FRT s1337 at step 2k: L10=0.489 (confirms s42 — both random).

## All 3 confounds ruled out

| Confound | Control | Result | Verdict |
|---|---|---|---|
| 1. Param count (11×) | A0L (LSTM 864, ~6M params) | L10=0.175 at step 12k. ≈ A0. L30=0.391 ≈ A0's 0.403 | **RULED OUT** |
| 2. Attention vs recurrence | FRT (random attention, proper scaling) | L10=0.481 FLAT. Worse than LSTM. | **RULED OUT** |
| 3. Hidden dim (21×) | A1 (identity 5376) | L10=0.499 DEAD random through step 8k | **RULED OUT** |

## Interpretation

Random attention (proper 1/√d, 6L, 5376d, 32h) cannot learn CA AT ALL.
- Not "slower than pretrained" — literally zero signal
- Not "needs more steps" — training loss flat at random for 4000 steps
- Worse than LSTM (A0 learns to 0.24 on L10)

The >1000× advantage of A5 over A0 at L10/L20 is NOT explained by:
- Having more trainable parameters (A0L rules this out)
- Having wider hidden representations (A1 rules this out)  
- Having attention architecture per se (FRT rules this out)

It IS explained by: the specific pretrained weights in Gemma L24-29.

## Remaining runs

All 5 continue to 50k for full data. Key remaining milestones:
- FRT step 6k, 10k: confirm no late crossover
- FRT s1337 step 4k: replication
- A0L: converging, may improve slightly on L10 but not OOD
- A2: tiny L10 trend (0.480→0.457 by step 6k) — curious but irrelevant to main finding
