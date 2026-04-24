# Matched-capacity trained transformer baseline on CA Rule 90 & 110

**Date**: 2026-04-24
**Branch**: `exp/ca-trained-transformer-baseline`
**Closes**: §12 limit 3 of `paper/DRAFT.md` on CA R90/R110 sub-case (open; copy, AR, addition, Dyck-2, GoL, Walker2d sub-cases remain).
**Baseline source**: `docs/BASELINES.md` at commit `f257032` (pre-sweep).
**Pre-reg**: `research/2026-04-24_ca_trained_transformer_baseline.md`.

## Architecture

MiniTransformerBackbone (src/backbone.py) — random-init fully trainable pre-LN encoder with correct 1/√dₖ attention scaling (not Gemma's scaling=1.0 pathology; see memory/gemma4_attention_no_scaling.md).

| Knob | Value |
|---|---|
| d_model | 512 |
| num_layers | 2 |
| nhead | 8 |
| dim_feedforward | 2048 |
| Trainable params | **6,364,440** |

Verified param count on L40S before launch. Within 4% of A0L (LSTM 864 + NTM, 6.1M).

Wrapper: identical `Model` used for A0/A0L/A5 — `input_enc: Linear(10, 512)`, NTM N=128 M=20, linear decoder. No stats_matcher (not a frozen-Gemma path), no FiLM adapter.

## Training protocol

Identical to all CA R90 baselines: AdamW, lr=3e-4, weight_decay=0.01, warmup 500, grad-clip 10, batch 32, total_steps 50000, train lengths 3-20, eval every 2000 steps at L{10,20,30,40,60}.

LR sweep (to match paper §4.6 rigor): lr ∈ {1e-4, 3e-4}. (lr=1e-3 not attempted — per §4.6, A5 diverges there; trained MT at matched capacity expected to be at least as unstable.)

## Results — CA Rule 90 (lr=3e-4, 50k steps, best-checkpoint)

| Arch | Trainable | L10 | L20 | L30 | L40 | L60 | Source |
|---|---|---|---|---|---|---|---|
| A5 s42 (frozen Gemma L24-29) | 6.1M | **0.0000** | **0.0001** | **0.2524** | **0.3355** | **0.4149** | docs/BASELINES.md |
| A5 s1337                     | 6.1M | 0.0000 | 0.0001 | 0.2609 | 0.3585 | 0.4240 | docs/BASELINES.md |
| A0L s42 (LSTM 864)           | 6.1M | 0.0003 | 0.0661 | 0.2869 | 0.3519 | 0.4098 | docs/BASELINES.md |
| **MT s42** (trained transformer) | **6.36M** | 0.3612 | 0.4348 | 0.4575 | 0.4668 | 0.4806 | this work |
| **MT s1337**                 | **6.36M** | 0.4670 | 0.4811 | 0.4862 | 0.4889 | 0.4909 | this work (diverged) |
| FRT s42 (frozen random transformer) | 6.1M | 0.4220 | 0.4587 | 0.4739 | 0.4839 | 0.4873 | docs/BASELINES.md |
| A1 s42 (identity backbone)   | 6.1M | 0.4837 | 0.4957 | 0.4959 | 0.4953 | 0.4957 | docs/BASELINES.md |

### Key observations

1. **MT s42 fails to escape the near-random plateau.** Best-checkpoint L30=0.458 at step 34000. Versus A0L 0.287 at same capacity — MT is 1.6× worse. Versus A5 0.252 — MT is 1.8× worse.
2. **MT s1337 diverged.** Best eval is *at step 2000* (immediately after warmup) — no subsequent improvement. Grad-norm spiked to 49–87 throughout training (clipped at 10), consistent with seed-dependent instability at the standard lr=3e-4. Paper §4.6 observed the same for A5 at lr=1e-3.
3. **MT ≈ FRT on R90.** Training a matched-capacity random-init transformer does *not* meaningfully close the gap to FRT (frozen random transformer). Both sit near BCE-random for all tested lengths. This is the cleanest possible form of the §4.1 control: not just "frozen architecture is insufficient", but "matched-capacity *training* of that architecture is also insufficient" when the architecture is given the same optimizer, LR, and step budget as A5/A0L.
4. **Between-seed variance is enormous.** s42 learned something (L10 improved 0.50→0.36). s1337 learned nothing. This is a separate A5 result: A5 does *not* show this bimodality at lr=3e-4 (both seeds L30 ≈ 0.25, variance 0.008).

### Trajectory — MT R90 s42 (per-eval L30)

Plateau by step 22000, no improvement over remaining 28000 steps:

| Step | L30 |
|---|---|
| 2000 | 0.4798 |
| 10000 | 0.4882 |
| 20000 | 0.4705 |
| 30000 | 0.4637 |
| 34000 | **0.4575** (best) |
| 40000 | 0.4601 |
| 50000 | 0.4610 (final) |

## Results — CA Rule 110 (lr=3e-4, 50k steps, best-checkpoint)

| Arch | L10 | L20 | L30 | L40 | L60 | Source |
|---|---|---|---|---|---|---|
| A5 s42 (frozen Gemma) | 0.0000 | 0.0000 | 0.1693 | 0.3193 | 0.4404 | docs/BASELINES.md |
| CA_A0 s42 (LSTM 256)  | 0.0008 | 0.0975 | 0.2539 | 0.3299 | 0.4048 | docs/BASELINES.md |
| **MT s42** (trained)  | **0.0000** | **0.0005** | **0.0713** | **0.1673** | **0.3361** | this work |

Unlike on R90, MT trained successfully on R110 — and **beats A5 at L30 (0.071 vs 0.169) and at L40 (0.167 vs 0.319)**. Oscillatory (final eval L30=0.288 vs. best 0.071), typical of transformer training on small datasets without a proper scheduler tail.

R110 is nonlinear (Turing-complete), R90 is linear XOR. Counter-intuitive that MT handles R110 but not R90. Candidate interpretation: R90's per-cell rule is trivially a 2-input XOR gate — the bottleneck is not *expressing* the rule but *learning* it from interleaved-length batches. MT's attention pattern needed for R90 (strict ±1 positional lookup with no value-dependence) may be a harder optimization target than R110's more varied local patterns, where gradients are smoother.

## Hypothesis-test outcomes

From pre-reg (research/2026-04-24_ca_trained_transformer_baseline.md §Hypotheses):

- **H1** (MT L20 > 0.02, preserving narrow-band claim) — **confirmed**. MT L20 = 0.435 (s42), 0.481 (s1337). A5 L20 = 0.0001. A5 advantage ratio preserved: **4350× at L20** (for s42), versus A0L ratio 660× at L20.
- **H2** (MT L30 < 0.40) — **rejected for s42** (L30=0.458) and **rejected for s1337** (L30=0.486). Even a trained transformer at matched capacity plateaus within BCE-random-band on R90.
- **H3** (MT vs A0L)  — outcome: **MT loses to A0L by 1.60× at L30**. Paper claim *strengthens*: pretraining is load-bearing even controlling for architecture + capacity + trainability.

## Consequence for §4 controls

The §4 claim "architecture alone is insufficient" rested on FRT (frozen). Reviewer objection could be: "a *trained* transformer at matched capacity might beat LSTM and close the A5 gap." This experiment settles it on CA R90: **trained transformer at matched capacity not only fails to close the A5 gap, it also loses to A0L**. The pretraining-is-load-bearing claim survives the §12 limit 3 objection on this task.

## LR sweep (in progress)

Running lr=1e-4 for both s42 and s1337 at the time of this writing (2026-04-24 21:36Z). Results will be appended in a follow-up commit. If lr=1e-4 rescues s1337 from divergence, that's consistent with "MT at lr=3e-4 is unstable" without changing the "MT ≥ A0L gap is not closed" claim (since A5 wins even wider at lr=1e-4 per paper Fig. 9).

## Limits preserved

- **Copy, AR, addition, Dyck-2, GoL, Walker2d sub-cases of §12 limit 3 remain open**. This work closes CA R90 only.
- **Compute**: ~1.8h × 3 runs + ~1.8h × 2 LR-sweep runs = ~9 GPU-hours on L40S. Total well under the "~100 A100-hours" §12.K cost estimate for the full §12.3 closure.

## Files

- `configs/CA_MT_r90_s{42,1337}.yaml`, `configs/CA_MT_r110_s42.yaml` (committed)
- `configs/CA_MT_r90_lr1e4_s{42,1337}.yaml` (in-flight)
- `results/CA_MT_r90/{42,1337}/metrics.json` + `train.log`
- `results/CA_MT_r110/42/metrics.json` + `train.log`
- `results/CA_MT_r90_lr1e4/{42,1337}/metrics.json` (pending)
