# 2026-04-16T23:30Z — ALL 5 CONFOUND CONTROL RUNS COMPLETE

**Agent**: agent-2 | **Branch**: `exp/CA_confound_controls` | **Compute**: GH200 480GB
**Wall time**: ~9h (14:30Z → 23:30Z) — FRT runs slow due to heavy frozen backbone

## Final results

| Run | L10 | L20 | L30 | L40 | L60 |
|---|---|---|---|---|---|
| A0L (LSTM 864, 6M) | 0.0003 | 0.066 | 0.287 | 0.352 | 0.412 |
| A1 (identity 5376) | 0.490 | 0.498 | 0.500 | 0.501 | 0.502 |
| A2 (random Gemma) | 0.278 | 0.368 | 0.488 | 0.494 | 0.496 |
| FRT s42 (random attn) | 0.422 | 0.459 | 0.474 | 0.484 | 0.487 |
| FRT s1337 (random attn) | 0.465 | 0.491 | 0.495 | 0.501 | 0.503 |

## Baselines (from exp/CA_cross_domain)
| A0 (LSTM 256) | 0.241 | 0.335 | 0.403 | 0.432 | 0.461 |
| A5 (Gemma L24-29) | 0.000 | 0.0002 | 0.257 | 0.349 | 0.420 |

## Verdicts

| Confound | Control | Result | Verdict |
|---|---|---|---|
| 1. Param count (11x) | A0L | L10≈A5, L20=330x worse, L30=1.12x worse | **RULED OUT** |
| 2. Attention architecture | FRT (2 seeds) | Dead at 0.42-0.49 through 50k | **RULED OUT** |
| 3. Hidden dim (21x) | A1 | Dead random (0.49-0.50) through 50k | **RULED OUT** |

## Runs completed

| # | Config | Steps | Wall time |
|---|---|---|---|
| 1 | CA_A0L_r90 s42 | 50k | ~3.8h |
| 2 | CA_A1_r90 s42 | 50k | ~4.5h |
| 3 | CA_A2_r90 s42 | 50k | ~5.5h |
| 4 | CA_FRT_r90 s42 | 50k | ~9h |
| 5 | CA_FRT_r90 s1337 | 50k | ~8.5h |
