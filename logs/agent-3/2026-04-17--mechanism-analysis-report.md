# Mechanism Analysis — How Frozen Gemma Computes

**Author**: agent-3
**Date**: 2026-04-17
**Branch**: main (scripts + results)
**Compute**: GH200 480 GB at `ubuntu@192.222.50.115`

## Executive summary

**Frozen Gemma attention implements algorithmic tasks through sparse, task-specific head circuits operating on full-rank weight geometry. The mechanism is exaptation — some algorithmically critical heads are literally copying/retrieval heads in natural language.**

Three experiments reveal the mechanism:
1. **Head ablation** (192 heads × 3 tasks): computation is sparse for copy (22% of heads critical), distributed for AR (4%), and task-specific (different heads for each task)
2. **Text probing** (16 English sentences): the #2 copy-critical head (L26.28) has the highest copying score in language — genuine functional exaptation
3. **Weight SVD** (6 layers × 4 matrices): effective rank ~2500-3100/5376. No low-rank approximation preserves performance. The geometry is genuinely high-dimensional.

## 1. Head Ablation: Sparse Task-Specific Circuits

### Method
For each of 192 heads (6 layers × 32 heads) in the frozen Gemma L24-29 slice, zero that head's contribution through the o_proj output projection. Measure bit_err change at L30 versus baseline.

### Copy task (baseline L30=0.213)

| Rank | Head | Δ L30 | Language function |
|------|------|-------|-------------------|
| 1 | **L27.28** | **+0.244** | TxtCopy=0.331, focused (ent=0.38) |
| 2 | **L26.28** | **+0.221** | TxtCopy=0.553 — **highest copying head** |
| 3 | L26.3 | +0.174 | Induction head (ind=0.097) |
| 4 | L29.12 | +0.144 | Mixed (copy=0.163, ind=0.104) |
| 5 | L26.18 | +0.124 | Previous-token head (prev=0.239) |

- **42/192 heads (22%) are critical** (Δ>0.05)
- **30/192 (16%) are noisy** — removing them improves performance
- **L26-L27 are the key layers** (10 and 8 critical heads respectively)
- **L29 (full_attention) is NOT critical** — the sliding-window layers do the work

### Assoc_recall task (baseline L30=0.052)

| Rank | Head | Δ L30 |
|------|------|-------|
| 1 | **L27.2** | **+0.097** |
| 2 | L24.23 | +0.020 |
| 3 | L27.3 | +0.015 |

- Only **7/192 heads (4%) have Δ>0.01** — 14x more distributed than copy
- Mean |Δ|=0.003 (copy: 0.035)
- AR computation is distributed across many heads; no single head is essential

### Addition task (baseline L30=0.233)

| Rank | Head | Δ L30 |
|------|------|-------|
| 1 | **L27.28** | **+0.215** |
| 2 | L27.3 | +0.172 |
| 3 | L28.27 | +0.161 |
| 4 | L24.22 | +0.148 |
| 5 | L26.28 | +0.143 |

- **47 addition-specific heads** (critical for addition, not copy)
- L24.22 (Δ=+0.148) is addition-specific — negligible for copy (+0.016)
- Addition uses the most task-specific circuitry

### Cross-task structure

**Layer 27 is the task-routing layer:**
- L27.28: copy head (#1, +0.244) AND addition head (#1, +0.215). Universal.
- L27.2: AR head (#1, +0.097) AND copy/addition shared.
- L27.3: addition head (#2, +0.172).

**Task specificity:**
- 19 copy-specific heads (critical for copy only)
- 0 AR-specific heads (AR fully distributed)
- 47 addition-specific heads
- 23 shared heads (critical for >1 task)

## 2. Text Probing: Exaptation is Real

For 16 diverse English sentences, computed per-head attention scores:
- **Copying score**: does the head attend to same-token positions?
- **Induction score**: does it attend to tokens following repeated patterns?
- **Previous-token score**: does it attend to the immediately preceding token?

### Key connection: L26.28

L26.28 (copy-critical, Δ=+0.221) has **TxtCopy=0.553** — the highest copying score of any head in L24-29. This head literally copies token information in language AND is the #2 most important head for the copy algorithmic task.

**This is textbook exaptation**: a feature evolved for one function (copying tokens in language) is repurposed for a different function (copying binary patterns in our task).

### L25.29 also

L25.29 (Δ=+0.120) has TxtCopy=0.510 — another high-copying head critical for our task.

### But overall correlation is low

r(copy_impact, text_copy_score) = 0.075. Most critical heads don't have high copying scores — the circuit recruits diverse linguistic heads. Exaptation is real for specific heads but the overall mechanism is not just "copying heads do copying."

## 3. Weight SVD: Full-Rank Geometry

### Effective rank

| Layer | q_proj eff_rank_90 | o_proj eff_rank_90 | Condition ratio |
|-------|-------------------|-------------------|----------------|
| L24 | 2535/5376 (47%) | 2652/5376 (49%) | 356x |
| L25 | 2523/5376 (47%) | 2736/5376 (51%) | 255x |
| L26 | 2505/5376 (47%) | 2802/5376 (52%) | 178x |
| L27 | 2518/5376 (47%) | 2681/5376 (50%) | 111x |
| L28 | 2388/5376 (44%) | 2807/5376 (52%) | 186x |
| L29 | 3083/5376 (57%) | 3129/5376 (58%) | 110x |

~50% of singular values carry 90% of the energy. The geometry is NOT low-rank.

### Low-rank o_proj approximation fails completely

| Layer | rank-64 L30 | rank-256 L30 | Baseline |
|-------|------------|-------------|----------|
| L24 | 0.450 | 0.428 | 0.213 |
| L25 | 0.467 | 0.415 | 0.213 |
| L26 | 0.408 | 0.424 | 0.213 |
| L27 | 0.442 | 0.398 | 0.213 |
| L28 | 0.472 | 0.431 | 0.213 |
| L29 | 0.473 | 0.408 | 0.213 |

Even keeping the top 256 singular directions (5% of rank) gives L30=0.40+ — near random. The computation needs thousands of dimensions.

### Paradox: sparse heads, full-rank weights

Head ablation shows a few heads dominate (L27.28 = 24% of total L30 increase). But SVD shows the o_proj weight matrix needs full rank. Resolution: **individual heads are important, but each critical head's computation requires the full dimensionality of the weight matrix to implement.** The sparsity is at the head level, not the weight level.

## 4. FRT Control: Architecture Alone Insufficient

FrozenRandomTransformer (same architecture, random weights) vs A7 (pretrained Gemma):

| Task | FRT L30 | A7 L30 | Ratio |
|------|---------|--------|-------|
| AR | 0.470 | 0.055 | 8.5x worse |
| Copy | ~0.08 (L10) | 0.000 | Dead at L30 |
| Addition | ~0.29 (L10) | 0.000 | Dead at L30 |
| CA (agent-2) | 0.493 | varies | Dead |

FRT dead on all tasks. Random attention architecture provides no useful computation. **The advantage is in the pretrained weight geometry, not the attention architecture.**

## Implications for the paper

### Mechanism section narrative

"Frozen Gemma solves algorithmic tasks through sparse, task-specific attention head circuits. A single head (L27.28) accounts for 24% of the copy task's OOD error budget. The copy-critical head L26.28 is the strongest 'copying head' in natural language — a direct instance of computational exaptation from language pretraining. Different tasks recruit different heads from the same frozen layers: copy and addition share L27.28 as their primary head, while AR distributes computation across all heads with no single dependency. The weight matrices encoding these heads are full-rank (~50% effective rank at 90% energy), confirming the computation uses the full dimensionality of the pretrained geometry. Frozen random transformers with identical architecture but random weights fail completely, proving the advantage derives from pretrained weight structure, not attention architecture."

### Figures for the paper

1. **Head importance heatmap**: 6×32 grid, color = Δ L30, three panels (copy/AR/addition)
2. **Cross-task Venn diagram**: shared vs task-specific critical heads
3. **Singular value spectrum**: all 6 layers overlaid, showing ~50% effective rank
4. **Low-rank performance curve**: rank vs L30 for each layer
5. **Exaptation scatter**: text copying score vs copy task importance, highlighting L26.28
