# Pre-registration: Matched-capacity trained transformer baseline on CA Rule 90

**Date**: 2026-04-24
**Branch**: `exp/ca-trained-transformer-baseline`
**Baseline source**: `docs/BASELINES.md` at commit `f257032`
**Closes**: §12 limit 3 of `paper/DRAFT.md` (on the CA R90 task specifically)

## Motivation

§12 limit 3: "We do not have a matched-compute from-scratch trained transformer on CA R90, copy, AR, addition, Dyck-2, GoL, or Walker2d. ... Consequence: the parameter-efficiency claim narrows to 'beats parameter-matched LSTMs; unknown vs matched-compute from-scratch trained transformer.'"

Existing CA R90 controls:

| Arch      | Trainable | L20    | L30    | Notes |
|-----------|-----------|--------|--------|-------|
| A0  (LSTM 256, n=2)    | 0.56M | 0.312  | 0.389  | |
| A0L (LSTM 864, n=1)    | 6.1M  | 0.066  | 0.287  | param-matched |
| A5 (frozen Gemma L24-29, n=2) | 6.1M  | 0.0001 | 0.257  | our model |
| FRT (frozen random transformer, n=2) | 6.1M  | 0.472  | 0.484  | architecture-alone control (frozen) |
| A1 (identity, n=1)     | 6.1M  | 0.496  | 0.496  | no-learning |
| A2 (random Gemma slice, n=1) | 6.1M | 0.362 | 0.481 | scaling=1.0 confound |

FRT addresses the "is the transformer architecture itself enough?" question — it is not, when frozen. What is missing is the *trained* matched-capacity transformer: does from-scratch training close the 451× L20 gap to A5?

## Experiment design

**Backbone**: `MiniTransformerBackbone` (src/backbone.py).
- `d_model = 512`
- `num_layers = 2`
- `nhead = 8`
- `dim_feedforward = 2048`
- `norm_first = True` (pre-LN), GELU, causal mask, correct 1/sqrt(d_k) scaling.

**Wrapper**: same `Model` as A0/A0L.
- `input_enc: Linear(10, 512)` (CA task I/O dims).
- No stats_matcher (not a frozen-Gemma path).
- No FiLM adapter (A0 convention).
- NTM on, `N=128`, `M=20` (same as A0, A0L, A5).
- Linear decoder `Linear(M, 8)`.

**Verified trainable param count**: 6,364,440 (= 6.36M). Within 4% of A0L 6.1M.

**Training**: identical protocol to A0/A0L/A5 CA runs — AdamW, lr=3e-4, weight_decay=0.01, warmup 500, grad-clip 10, batch 32, total_steps 50000, train lengths 3-20.

**Seeds**: 42 and 1337. (A0L has n=1; A5 has n=2; 2 seeds for MT gives us directly-comparable n=2.)

**Tasks**: CA Rule 90 (primary), CA Rule 110 (secondary, seed 42 only).

## Hypotheses (pre-registered)

H1 — If text-pretraining is doing the work (paper's central claim), the trained MT, even at matched capacity, should *not* match A5 on near-OOD L20, where A5 wins 451×. **Prediction**: MT L20 > 0.02 (A5 is 0.0001; any value > 0.02 preserves the narrow-band claim).

H2 — Trained MT should beat FRT (frozen) and A1 (identity) by wide margins: both get stuck at ~0.49 training loss. **Prediction**: MT L30 < 0.40.

H3 — Trained MT vs A0L is genuinely unknown. Three outcomes flip different sub-claims:
- MT ≈ A0L ≈ A5 at near-OOD → trained transformers alone close the gap; pretraining is *not* load-bearing on this task. (Major negative result for the paper.)
- MT between A0L and A5 → partial architectural contribution, partial pretraining contribution. Paper claim weakens.
- MT ≈ A0L (or worse) → pretraining *is* load-bearing even controlling for architecture + capacity. Paper claim strengthens.

**Pass bar**: headline result reports MT L10/L20/L30 alongside A0L and A5 under identical protocol. No cherry-picking; best-checkpoint as per baseline discipline.

## Risks / null-result planning

- If MT diverges at lr=3e-4 (as A5 does at lr=1e-3): retry at lr=1e-4. Log both.
- If CA R110 MT diverges (R110 is chaotic, partial learning expected): report the R90 result; R110 is optional secondary.

## Out-of-scope

- Copy, AR, addition, Dyck-2, GoL — §12 limit 3 also calls for these. This PR closes the CA R90 sub-case only. Extension straightforward (same backbone, different task config); can ship separately.
- Matched-*wall-time* (vs. matched-params) — this experiment matches params. Wall-time comparison is a separate axis.

## Files

- `configs/CA_MT_r90_s42.yaml`
- `configs/CA_MT_r90_s1337.yaml`
- `configs/CA_MT_r110_s42.yaml`
- Results: `results/CA_MT_r90/{42,1337}/metrics.json`, `results/CA_MT_r110/42/metrics.json`.
