# Matched-capacity trained transformer baseline on CA Rule 90 & 110

**Date**: 2026-04-24
**Branch**: `exp/ca-trained-transformer-baseline`
**Closes**: §12 limit 3 of `paper/DRAFT.md` on CA R90/R110 sub-case (open; copy, AR, addition, Dyck-2, GoL, Walker2d sub-cases remain).
**Baseline source**: `docs/BASELINES.md` at commit `f257032`.
**Pre-reg**: `research/2026-04-24_ca_trained_transformer_baseline.md`.

## TL;DR

At each architecture's best LR (paper §4.6 convention), matched-capacity trained transformer (MT, 6.36M, 2 seeds) does **NOT** uniformly lose to A5.

| Length | A5 (3e-4, n=2) | A0L (3e-4) | MT (1e-4, n=2) | A5 vs MT |
|--------|-----|-----|-----|-----|
| L10 | 0.0000 | 0.0003 | 0.0030 | A5 wins |
| **L20** | **0.0001** | 0.0661 | **0.0217** | **A5 wins 217×** |
| L30 | 0.2566 | 0.2869 | **0.1638** | MT wins 1.57× |
| L40 | 0.3470 | 0.3519 | 0.2826 | MT wins 1.23× |
| L60 | 0.4194 | 0.4098 | 0.4329 | tied |

**Narrow-band (L20) advantage of A5 survives and *strengthens*** — the headline paper claim ("A5 beats A0L by 451× at L20") extends to "A5 beats trained matched-capacity transformer by 217× at L20".

**Mid-band (L30) claim flips** — MT at its own best LR beats both A5 and A0L at L30 on this task. The paper's §4.3 table line "A0L L30 = 0.287 vs A5 L30 = 0.252" still holds, but adding MT L30 = 0.164 changes the framing: A5's L30 advantage vs A0L is not an advantage vs all same-capacity alternatives.

**Far-band (L60) is a saturated tie** — all architectures hit the BCE-random band. Paper's Fig. 2 already shows this collapse at L40+.

## Architecture

MiniTransformerBackbone — random-init fully-trainable pre-LN encoder, GELU, zero dropout, causal mask, standard 1/√dₖ attention scaling (explicitly not Gemma's scaling=1.0 pathology).

| Knob | Value |
|---|---|
| d_model | 512 |
| num_layers | 2 |
| nhead | 8 |
| dim_feedforward | 2048 |
| Trainable params | **6,364,440** (4% over A0L's 6.1M) |

Wrapper: identical `Model` used for A0/A0L/A5 — input_enc Linear(10,512), NTM N=128 M=20, linear decoder. No stats_matcher (not a frozen-Gemma path). No FiLM adapter (A0/A0L convention).

## Training protocol

Identical to all CA R90 baselines: AdamW, weight_decay=0.01, warmup 500, grad-clip 10, batch 32, total_steps 50000, train lengths 3-20, eval every 2000 steps at L{10,20,30,40,60}.

LR sweep (paper §4.6 rigor): lr ∈ {1e-4, 3e-4}. lr=1e-3 not run — paper §4.6 reports A5 diverges there; MT at matched capacity would be at least as unstable at lr=1e-3.

## Results — CA Rule 90 at lr=3e-4 (canonical / paper-default)

| Arch | Trainable | L10 | L20 | L30 | L40 | L60 | Source |
|---|---|---|---|---|---|---|---|
| A5 s42 (frozen Gemma L24-29) | 6.1M | 0.0000 | 0.0001 | 0.2524 | 0.3355 | 0.4149 | docs/BASELINES.md |
| A5 s1337                     | 6.1M | 0.0000 | 0.0001 | 0.2609 | 0.3585 | 0.4240 | docs/BASELINES.md |
| A0L s42 (LSTM 864)           | 6.1M | 0.0003 | 0.0661 | 0.2869 | 0.3519 | 0.4098 | docs/BASELINES.md |
| **MT s42** (trained trnsf)   | 6.36M | 0.3612 | 0.4348 | 0.4575 | 0.4668 | 0.4806 | this work |
| **MT s1337**                 | 6.36M | 0.4670 | 0.4811 | 0.4862 | 0.4889 | 0.4909 | this work |
| FRT s42 (frozen random)      | 6.1M | 0.4220 | 0.4587 | 0.4739 | 0.4839 | 0.4873 | docs/BASELINES.md |
| A1 s42 (identity)            | 6.1M | 0.4837 | 0.4957 | 0.4959 | 0.4953 | 0.4957 | docs/BASELINES.md |

**At the paper-default lr=3e-4**, MT fails: s42 stuck at plateau (L30=0.458, step 34k best), s1337 diverged outright (grad-norm 49-87, clipped at 10, loss never left BCE-random). Consistent with §4.6 observation that lr=3e-4 is near the stability boundary for this model family.

## Results — CA Rule 90 at lr=1e-4 (MT best LR)

| Arch | L10 | L20 | L30 | L40 | L60 |
|---|---|---|---|---|---|
| **MT s42** (best-ckpt) | 0.0015 | 0.0204 | **0.1297** | 0.2463 | 0.4442 |
| **MT s1337** (best-ckpt) | 0.0044 | 0.0230 | 0.1979 | 0.3189 | 0.4217 |
| **MT mean (n=2)**      | 0.0030 | 0.0217 | 0.1638 | 0.2826 | 0.4329 |

At lr=1e-4, MT on R90 works. Best-checkpoint L30 = 0.130 (s42), 0.198 (s1337). Training is oscillatory — final-step evals on s42 (step 50k: L30=0.404) are much worse than best-checkpoint (step 46k: L30=0.130). Seed variance also large (s42 L30=0.130 vs s1337 L30=0.198 at best-ckpt).

Paper's §4.6 best-checkpoint protocol (`scripts/compute_baselines.py`) extracts the minimum per-length-error across all eval steps — the same protocol used for A5 and A0L. MT on R90 is genuinely unstable without an LR scheduler tail; A5 is not (A5's last eval is near-best).

## Results — CA Rule 110 at lr=3e-4

| Arch | L10 | L20 | L30 | L40 | L60 | Source |
|---|---|---|---|---|---|---|
| A5 s42 (frozen Gemma) | 0.0000 | 0.0000 | 0.1693 | 0.3193 | 0.4404 | docs/BASELINES.md |
| CA_A0 s42 (LSTM 256)  | 0.0008 | 0.0975 | 0.2539 | 0.3299 | 0.4048 | docs/BASELINES.md |
| **MT s42** (trained)  | 0.0000 | 0.0005 | **0.0713** | 0.1673 | 0.3361 | this work |

On R110, even at lr=3e-4, MT converged. Best-checkpoint L30 = 0.071, beating A5 (0.169) by 2.37× and CA_A0 (0.254) by 3.57× at L30. Final-step L30 = 0.288, so also oscillatory here.

R110 is nonlinear (Turing-complete), R90 is linear (XOR). Counter-intuitive that MT handles R110 at default LR but not R90. Candidate interpretation: the R90 rule is expressible as a position-only attention pattern (strict ±1 lookup, no value-dependence), which is a sharp optimization target and may sit in a flat region of the loss landscape at standard LR. R110's more varied local patterns give smoother gradients. We do not develop this hypothesis further.

## Hypothesis-test outcomes

From pre-reg (research/2026-04-24_ca_trained_transformer_baseline.md §Hypotheses):

- **H1** (MT L20 > 0.02, preserving narrow-band claim) — **confirmed at all tested LRs and seeds**. MT best L20 is 0.020 (s42 lr=1e-4) — A5 wins by 217×.
- **H2** (MT L30 < 0.40) — **rejected at lr=3e-4** (both seeds > 0.45), **confirmed at lr=1e-4** (both seeds < 0.20).
- **H3** (MT vs A0L on L30) — result depends on LR: at lr=3e-4 MT loses to A0L by 1.60×; at lr=1e-4 MT beats A0L by 1.75× (mean-seed). At best-per-arch LR, **MT beats A0L**.

## Consequence for paper claims

### Claim: narrow-band length-OOD advantage (§7, Fig. 2)
**Strengthened.** Original claim: A5 beats A0L 451× at L20. Revised: A5 also beats matched-capacity trained transformer 217× at L20. The narrow-band advantage is not an LSTM-specific artifact; it holds against the strongest same-capacity trainable transformer control we have run on this task.

### Claim: parameter-efficiency at L30 (§4.3, §12 limit 3)
**Narrowed further.** Original framing: "A5 L30 advantage is not a capacity artifact (beats matched-capacity LSTM A0L)". §12 limit 3 reviewer-anticipated objection: "a matched-capacity trained transformer might close the gap." **This experiment answers: yes, at L30 specifically, a matched-capacity trained transformer closes and exceeds the gap on CA R90.** The narrow-band (L20) claim is the surviving paper-level claim for CA R90.

### Claim: architecture alone is insufficient (§4.1 FRT)
**Strengthened at canonical lr=3e-4.** At the paper's default LR, even a fully trainable matched-capacity transformer fails to learn CA R90 (s1337 diverges, s42 stuck at plateau near FRT). Both training *and* pretraining ARE needed for CA R90 learning at lr=3e-4. At lr=1e-4, training alone suffices, but pretraining still wins L20.

## Recommended paper update (Appendix K / §12 limit 3)

Current text (§12 limit 3): *"the parameter-efficiency claim narrows to 'beats parameter-matched LSTMs; unknown vs matched-compute from-scratch trained transformer.'"*

Recommended revision: *"on CA R90 specifically, a matched-capacity trained transformer (MT, 6.36M, lr=1e-4, n=2) beats A0L by 1.75× at L30 but loses to A5 by 217× at L20. The narrow-band (L20) advantage is therefore not a capacity artifact; the L30 advantage is. Full sweep on copy, AR, addition, Dyck-2, GoL, Walker2d remains open."*

This is a cleaner paper position — the narrow-band claim becomes the precise, defensible statement.

## Limits / follow-ups

- **Scope**: CA R90 + R110 only. Copy, AR, addition, Dyck-2, GoL, Walker2d sub-cases of §12.3 remain open.
- **Compute**: ~1.8h × 3 initial + ~1.8h × 2 LR sweep ≈ 9 L40S GPU-hours. Well under §12.K ~100 A100-hours budget.
- **MT scheduler**: no cosine LR decay or early-stop; final-step evals differ substantially from best-ckpt. A longer schedule or an LR decay tail might stabilize final evals; out of scope for this PR.
- **Third seed**: only 2 seeds (42, 1337). Paper's A5 is also n=2, A0L is n=1. Fairly matched. Not run.

## Files

- `configs/CA_MT_r90_s{42,1337}.yaml`, `configs/CA_MT_r110_s42.yaml`
- `configs/CA_MT_r90_lr1e4_s{42,1337}.yaml`
- `results/CA_MT_r90/{42,1337}/metrics.json` + `train.log`
- `results/CA_MT_r110/42/metrics.json` + `train.log`
- `results/CA_MT_r90_lr1e4/{42,1337}/metrics.json` + `train.log`
