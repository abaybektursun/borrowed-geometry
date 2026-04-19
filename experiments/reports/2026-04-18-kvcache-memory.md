# KV-Cache as Differentiable Memory — Results

**Author**: agent-3
**Date**: 2026-04-18 (corrected 2026-04-19)
**Branch**: `exp/extract-kvcache-memory`
**Compute**: GH200 480 GB at `ubuntu@192.222.50.71`

## Executive summary

**The NTM is replaceable by cross-attention against frozen Gemma K/V
projections — same results, 4× fewer trainable params, fully parallel
forward.** KVM matches A5 on copy and Dyck-2, shows a promising AR
improvement (pending seed replication), and loses on addition.

This is an architecture simplification result, not a boundary result.
The Dyck-2 plateau is intact.

## Pre-registered predictions — scorecard

| # | Prediction | Result | Correct? |
|---|-----------|--------|----------|
| 1 | AR: KVM ≈ A5 ≈ A7 (~0.05) | KVM V2=0.037, beats A5 (0.049) | **Partially** (better than predicted, n=1) |
| 2 | Copy: KVM ≈ A7 (~0.15) | KVM V2=0.129, matches A5 s42 (0.130) | **Yes** |
| 3 | Addition: KVM between A5 and A7 | KVM V2=0.249, worse than A5 (0.208) | **No** (negative result) |
| 4 | Dyck-2: KVM ≈ plateau | KVM V1=0.024, matches A5 (0.024) | **Yes** |

## Results

### Best-checkpoint L30 comparison (baselines from metrics.json)

| Task | KVM V1 s42 | KVM V2 s42 | A5 best-ckpt | A7 best-ckpt | A0 best-ckpt |
|------|-----------|-----------|-------------|-------------|-------------|
| assoc_recall | 0.038 | **0.037** | 0.049 (s42) | 0.040 (s42) | 0.392 (s42) |
| copy | 0.131 | **0.129** | 0.130 (s42) | 0.188 (s1337) | 0.249 (s42) |
| addition | 0.258 | 0.249 | **0.208** (s42) | 0.232 (matched) | **0.193** (mean) |
| dyck | 0.024 | 0.025 | 0.024 (s42) | 0.025 (s1337) | **0.004** (s42) |

Notes:
- A5 AR: s42=0.049, s1337=0.052
- A7 AR: s42=0.040, s1337=0.057 (large seed variance)
- A0 = LSTM+NTM. Dominates Dyck-2. Fails AR.
- Addition baselines: A0 mean=0.195, A5=0.208, A7_matched=0.232, A7=0.287

### Task-by-task assessment

**Associative recall — real improvement, n=1, pending replication**

KVM V2 (0.037) beats A5 mean (0.051) by 27% and A7 best seed (0.040) by 8%.
But A7 showed 0.040→0.057 seed spread. KVM could collapse on seed 1337.
Seed 1337 runs launched — will update when complete.

**Copy — ties A5**

KVM V2 (0.129) matches A5 s42 (0.130) exactly. Both beat A7 mean (0.193).
Architecture-neutral: frozen geometry handles copy regardless of interface.

**Addition — KVM loses**

KVM V2 (0.249) is worse than A0 (0.195), A5 (0.208), and A7_matched (0.232).
Only beats vanilla A7 (0.287). Sequential carry propagation is not served by
cross-attention memory. The NTM's recurrent write mechanism, while vestigial
for other tasks, may provide a minimal carry buffer here.

**Dyck-2 — matches plateau, does NOT break it**

KVM V1 (0.024) = A5 (0.024) = A7 best seed (0.025). All Gemma-based
architectures plateau at the same level. LSTM (0.004) still wins by 6×.

This is the fifth interface variant to hit the same ceiling (joining A5+NTM,
A7 linear, scaled interface, depth scaling). The plateau is structural.

### Full best-checkpoint table (all eval lengths)

**KVM V1:**

| Task | L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|------|-----|-----|-----|-----|-----|-----|------|------|
| assoc_recall | 0.005 | 0.014 | 0.038 | 0.055 | 0.074 | 0.092 | 0.121 | 0.146 |
| copy | 0.000 | 0.000 | 0.131 | 0.249 | 0.371 | 0.436 | 0.460 | 0.476 |
| addition | 0.000 | 0.013 | 0.258 | 0.336 | 0.453 | 0.472 | 0.474 | 0.487 |
| dyck | 0.000 | 0.001 | 0.024 | 0.039 | 0.045 | 0.046 | 0.047 | 0.048 |

**KVM V2:**

| Task | L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|------|-----|-----|-----|-----|-----|-----|------|------|
| assoc_recall | 0.004 | 0.014 | 0.037 | 0.054 | 0.071 | 0.092 | 0.119 | 0.148 |
| copy | 0.000 | 0.000 | 0.129 | 0.247 | 0.354 | 0.425 | 0.456 | 0.477 |
| addition | 0.000 | 0.016 | 0.249 | 0.320 | 0.435 | 0.458 | 0.475 | 0.482 |
| dyck | 0.000 | 0.001 | 0.025 | 0.040 | 0.045 | 0.046 | 0.047 | 0.049 |

### Trainable parameter counts

| Config | Params |
|--------|--------|
| KVM (AR) | 1,496,840 |
| KVM (copy/dyck) | 1,491,464 |
| KVM (addition) | 1,419,777 |
| A5 (full pipeline) | ~6,100,000 |
| A7 (linear decoder) | ~113,000 |

### V1 vs V2

V2 marginally better on 3/4 tasks (1-4% relative). Layer pooling is
sufficient. Not worth the extra compute.

## Interpretation

**Architecture simplification.** The frozen Gemma substrate's K/V projections
function as content-addressable memory. Cross-attention against them replaces
the NTM+FiLM pipeline with a single Q-projector, yielding:
- 4× fewer trainable params (1.5M vs 6.1M)
- Fully parallel forward (no stepwise NTM loop)
- Equivalent or better results on 3/4 tasks

**Not a boundary result.** The Dyck-2 plateau is intact. Five distinct
interface architectures (NTM, linear, scaled transformer, depth scaling, KVM)
all plateau at L30≈0.024. This hardens the boundary claim.

**AR is the real candidate.** If seed 1337 replicates, KVM provides genuine
improvement on content-addressed lookup — the one task where the K/V
projections are maximally aligned with the task structure.

## Architecture details

- Backbone: frozen GemmaSlice L24-29 (same as A5/A7)
- K/V source: 5 sliding-attention layers (L24-28), frozen k_proj + k_norm,
  v_proj + v_norm. Mean-pooled across 16 KV heads per layer.
- V1: mean K/V across 5 layers → [B, T, 256]
- V2: concatenate → [B, 5T, 256] with per-layer causal mask
- Q projector: Linear(5376, 256) — single read head
- Cross-attention: causal softmax(Q·K^T/√256)·V
- Decoder: Linear(5376+256, output_dim)
- No NTM, no FiLM adapter, no stepwise loop

## Runs

| Config | Steps | Status | Best L30 |
|--------|-------|--------|----------|
| KVM_V1 assoc_recall s42 | 50k | Complete | 0.038 |
| KVM_V1 copy s42 | 50k | Complete | 0.131 |
| KVM_V1 addition s42 | 50k | Complete | 0.258 |
| KVM_V1 dyck s42 | 50k | Complete | 0.024 |
| KVM_V2 assoc_recall s42 | 50k | Complete | 0.037 |
| KVM_V2 copy s42 | 50k | Complete | 0.129 |
| KVM_V2 addition s42 | 50k | Complete | 0.249 |
| KVM_V2 dyck s42 | 50k | Complete | 0.025 |
| KVM_V2 assoc_recall s1337 | 50k | Running | TBD |
| KVM_V2 dyck s1337 | 50k | Pending | TBD |
| KVM_V2 addition s1337 | 50k | Pending | TBD |

## Corrections from v1 (2026-04-18)

See `2026-04-19-kvcache-memory-corrections.md` for full retraction list.
