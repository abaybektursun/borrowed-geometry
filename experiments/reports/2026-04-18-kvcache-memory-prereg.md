# KV-Cache as Differentiable Memory — Pre-Registration

**Author**: agent-3
**Date**: 2026-04-18
**Branch**: `exp/extract-kvcache-memory`

## Hypothesis

The NTM was assumed to provide associative memory, but mechanism work
(exaptation circuit, PR #19) shows Gemma's attention heads already perform
content-addressable lookup: TxtCopy heads match tokens by content, induction
heads complete patterns. If we replace the NTM with cross-attention against
Gemma's own frozen K/V projections, we get associative memory with ZERO
trainable memory parameters. This tests whether the substrate already includes
a usable memory module — building on the "NTM unnecessary" result (A7).

## Architecture

1. Forward input through frozen Gemma slice L24-29
2. Capture K and V from each sliding-attention layer's frozen `k_proj`,
   `k_norm`, `v_proj`, `v_norm` (5 layers: L24-L28; L29 is full-attention
   with K=V and different head_dim, excluded for simplicity)
3. Per-layer: K, V ∈ [B, T, 16 kv_heads, 256 head_dim] → mean-pool across
   kv_heads → [B, T, 256]
4. Trainable Q-projector: maps h_t (backbone output, 5376-dim) → query (256-dim)
5. Cross-attention READ: r_t = softmax(Q · K^T / √256, causal) · V
6. Decoder: Linear([h_t ∥ r_t], output_dim)

### Variants

- **V1** (layer-pooled): mean K/V across 5 sliding layers → [B, T, 256].
  Standard causal cross-attention.
- **V2** (all layers concat): concatenate 5 layers → [B, 5T, 256].
  5× more memory slots. Causal mask per layer-position.
- **V3** (V2 + temperature): V2 with per-layer learnable log-temperature
  scaling on attention logits. 5 extra params.

### Trainable params estimate

| Component | Params |
|-----------|--------|
| input_enc | ~54K (copy: 10×5376) |
| stats_matcher γ,β | ~11K |
| q_proj | ~1.4M (5376×256) |
| decoder | ~45K ((5376+256)×8) |
| **Total** | **~1.5M** |

Compare: A5 = 6.1M, A7 = 113K. KVM is between the two.

## Pre-registered predictions

### Associative recall (PRIMARY)

**Prediction**: KVM V1 ≈ A5 at L30, both >> A7.

**Reasoning**: AR requires content-addressed lookup (match query key to stored
key, return associated value). Gemma's TxtCopy heads perform exactly this
operation in language (L26.h28 is the #1 head for AR in exaptation analysis).
The frozen K/V from these heads should provide the lookup table; the Q
projector learns to formulate the query in the right subspace.

**Scenario where KVM > A5 on AR**: The NTM's softmax addressing + shift +
sharpen pipeline adds noise to what is fundamentally a content-match operation.
Cross-attention against the native K/V is a cleaner implementation of the same
function. If so, KVM would beat A5 — implying NTM is actively hurting.

**Best checkpoint L30 targets**:
- A5: ~0.05 (from memory)
- A7: ~0.05 (A7 already matches A5 on AR)
- KVM V1: predict ~0.04-0.06 (≈ A5/A7)

### Copy

**Prediction**: KVM ≈ A7.

**Reasoning**: Copy is solved by the frozen geometry alone (A7 matches A5).
NTM is unnecessary for copy. Adding cross-attention memory shouldn't help
or hurt — the backbone already handles it. Expect KVM ≈ A7 ≈ A5.

**L30 targets**: all ~0.15 (established baseline).

### Addition

**Prediction**: KVM between A7 and A5, closer to A7.

**Reasoning**: Addition requires sequential carry propagation. The NTM was
shown unnecessary here too (A7 matches or beats A5 when decoder capacity is
sufficient). K/V memory may help slightly with carry lookup but carry is
fundamentally sequential, not associative.

### Dyck-2

**Prediction**: KVM ≈ A7 ≈ A5 ≈ 0.031 (all plateau).

**Reasoning**: Dyck-2 requires hierarchical stack tracking. Gemma's K/V
provides sequence-level content matching, not stack semantics. This is outside
the substrate boundary regardless of memory architecture. All architectures
plateau at the same floor.

## Summary table

| Task | KVM V1 prediction | A5 baseline | A7 baseline | Reasoning |
|------|------------------|-------------|-------------|-----------|
| assoc_recall L30 | ≈0.05 (≈A5) | ~0.05 | ~0.05 | K/V IS content-addressable memory |
| copy L30 | ≈0.15 (≈A7) | ~0.15 | ~0.15 | Memory unnecessary |
| addition L30 | between A5,A7 | TBD | TBD | Carry is sequential, not associative |
| dyck L30 | ≈0.031 (plateau) | ~0.031 | ~0.031 | Outside substrate boundary |

## Evaluation discipline

- Best-checkpoint per task per length (not final-step)
- Eval lengths: [10, 20, 30, 40, 60, 80, 100, 120]
- 50k training steps, batch=32, lr=3e-4, warmup=500
- Compare V1 vs V2 vs V3 on AR (primary task)
