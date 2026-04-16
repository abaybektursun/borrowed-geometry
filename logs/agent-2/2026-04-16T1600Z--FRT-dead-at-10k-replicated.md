# 2026-04-16T16:00Z — FRT Dead at Step 10k, Replicated Both Seeds

**Agent**: agent-2 | **Branch**: `exp/CA_confound_controls`

## FRT (FrozenRandomTransformer) — 10k steps, zero learning, both seeds

| Step | FRT s42 L10 | FRT s1337 L10 | A5 L10 (reference) |
|---|---|---|---|
| 2000 | 0.481 | 0.489 | ~0.40 |
| 4000 | 0.481 | 0.493 | 0.371 |
| 6000 | 0.484 | 0.496 | 0.278 |
| 8000 | 0.481 | 0.476 | 0.202 |
| 10000 | **0.479** | **0.472** | **0.088** |

FRT flatlined at ~0.48 while A5 converged to 0.088 at the same step. Ratio: 5.4×.

## Full confound control summary at step 10k+

| Control | Hidden dim | ~Trainable | Latest eval | vs A0 (0.241) | vs A5 (0.000) | Verdict |
|---|---|---|---|---|---|---|
| FRT (random attn, proper scaling) | 5376 | ~6.1M | L10=0.479 | 2× worse | dead | **Confound 2 RULED OUT** |
| A2 (random Gemma, scaling=1.0) | 5376 | ~6.1M | L10=0.374 | 1.6× worse (but learning) | dead | Pathological but not dead |
| A1 (identity) | 5376 | ~6.1M | L10=0.497 | 2× worse | dead | **Confound 3 RULED OUT** |
| A0L (LSTM 864) | 864 | ~6.0M | L10=0.001 | 241× better | matches | **Confound 1 RULED OUT** |
| A0 (LSTM 256) baseline | 256 | 558K | L10=0.241 | — | >>1000× worse | baseline |
| A5 (pretrained Gemma) | 5376 | ~6.1M | L10=0.000 | >>1000× better | — | primary result |

## Key finding: attention architecture ≠ pretraining

FRT proves that causal self-attention with proper 1/√d scaling, 6 layers, 5376 dim, 32 heads:
- Cannot learn CA Rule 90 AT ALL (loss flat at BCE random for 10k steps)
- Is WORSE than the simplest LSTM (A0: 0.241 at L10)
- The "attention can natively do positional lookup" argument doesn't hold — random attention weights can't form useful positional patterns even with proper scaling

## Secondary finding: A2 > FRT despite pathological attention

A2 (Gemma architecture with random weights, scaling=1.0, near-one-hot attention): slowly learning (0.374 at step 18k)
FRT (standard transformer, proper attention scaling): completely dead (0.479 at step 10k)

This suggests Gemma's non-attention components (RoPE, GeGLU MLP, RMSNorm, residual structure) provide more useful signal than standard transformer attention with proper scaling. The MLP pathway through frozen random Gemma layers transmits more spatial information than FRT's attention does.

## A0L nuance (confound 1):

A0L (6M LSTM) at step 32k: L10=0.001, L20=0.108, L30=0.303
- L10: matches A5 (both near zero) — param count explains in-dist mastery
- L20: 0.108 vs A5's 0.0002 — 540× gap. Pretrained advantage massive on near-OOD.
- L30: 0.303 vs A5's 0.257 — 1.2× gap. Approaches A5 on far-OOD.

Paper must use A0L (not A0) as the fair LSTM baseline. The "pretrained geometry advantage" is specifically about LENGTH GENERALIZATION, not in-dist performance.
