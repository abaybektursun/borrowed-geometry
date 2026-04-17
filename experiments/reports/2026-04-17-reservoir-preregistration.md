# Reservoir Computing Benchmarks: Pre-Registration

**Author**: agent-2
**Date**: 2026-04-17 (written before any runs)
**Branch**: `exp/reservoir-benchmarks`

---

## 1. Motivation

Every task tested so far is binary I/O. Reservoir computing benchmarks are
continuous-valued, standard, and test a specific cross-disciplinary prediction:
pretrained networks near the edge of chaos should outperform random reservoirs
of matched size.

## 2. Tasks

| Task | Type | Memory depth | Standard? |
|------|------|-------------|-----------|
| NARMA-10 | Nonlinear autoregressive, 10-step | 10 | Yes (Jaeger 2001) |
| Mackey-Glass τ=17 | Chaotic delay DDE | 17 | Yes (Mackey & Glass 1977) |
| Lorenz z-coord | Chaotic attractor, next-step | ~100 (Lyapunov time) | Yes |

## 3. Architectures

| Condition | Backbone | Frozen params | Trainable params | Key question |
|-----------|----------|--------------|-----------------|-------------|
| Gemma-reservoir | Frozen Gemma L24-29 | ~3B | ~27K | Does pretrained geometry help on continuous tasks? |
| ESN-baseline | Random reservoir N=5376, ρ=0.95 | ~29M (sparse) | ~27K | Standard reservoir baseline, matched hidden dim |
| LSTM-baseline | LSTM hidden=256, from scratch | 0 | ~270K | Trainable recurrence baseline |

DINOv2 dropped (already established it fails on sequential tasks).

## 4. Training protocol

- Loss: MSE (not BCE)
- Optimizer: AdamW, lr=3e-4, warmup=500, weight_decay=0.01
- Train length: 200 (fixed)
- Eval lengths: [200, 500, 1000, 2000]
- Eval metric: NRMSE = sqrt(MSE) / std(target)
- Steps: 50k each
- Seed: 42

## 5. Pre-registered predictions

### NARMA-10
- **Prediction A (optimistic)**: Gemma NRMSE < ESN NRMSE by >20%.
  Rationale: Gemma attention can directly model the 10-step dependency
  structure through its positional attention patterns.
- **Prediction B (null)**: Gemma NRMSE ≈ ESN NRMSE (within 20%).
  Rationale: both are high-dimensional feature extractors of similar size;
  linear readout quality depends more on reservoir dimensionality than
  on specific weight structure.
- **Prediction C (negative)**: Gemma NRMSE > ESN NRMSE by >20%.
  Rationale: ESN is designed for temporal dynamics (recurrent state);
  Gemma processes the full sequence with attention, which may not
  extract the right temporal features for continuous prediction.

**My bet: Prediction A.** The 10-step NARMA dependency is within
the attention window, and pretrained weights should provide richer
feature extraction than random weights.

### Mackey-Glass τ=17
- **Prediction**: Gemma competitive with ESN (within 30%).
  Rationale: chaotic next-step prediction requires capturing
  the delay structure, which attention can model.

**My bet: Prediction B** (roughly tied). Mackey-Glass has simpler
dynamics than NARMA but longer delay.

### Lorenz z-coordinate
- **Prediction**: Less certain. Lorenz has continuous attractor
  structure that may benefit from pretrained geometry (which has
  learned manifold structure from language) or may not (chaotic
  dynamics are very different from language).

**My bet: Prediction B** (roughly tied). The z-coordinate has
complex nonlinear dynamics but the next-step prediction is
relatively smooth.

### LSTM baseline
- **Prediction**: LSTM will be competitive on short sequences
  (L=200) but may degrade at longer eval lengths (L=2000) due
  to gradient issues. Both Gemma and ESN should handle longer
  sequences better.

## 6. Decision criteria

| Outcome | Implication |
|---------|-------------|
| Gemma beats ESN on ≥2/3 tasks by >20% | "Borrowed geometry extends to continuous reservoir computing" — strong positive, new paper section |
| Gemma ≈ ESN on all tasks (within 20%) | Substrate is a generic high-dim reservoir, not specifically advantaged — neutral |
| ESN beats Gemma on ≥2/3 tasks by >20% | "Borrowed geometry does not transfer to continuous dynamics" — honest negative, bounds the claim |
| LSTM beats both Gemma and ESN | Trainable recurrence is fundamentally different from reservoir approach — architectural insight |

All outcomes are publishable.
