# LIMe (Layer-Integrated Memory) — Pre-Registration

**Date:** 2026-04-19
**Branch:** `exp/extract-lime`
**Author:** Agent 1

## Hypothesis

PR #18 showed Dyck-2 plateaus at L30 ≈ 0.031 across 6L/12L/18L depths.
PR #21 showed 60M adapter doesn't break it. Standard interpretation:
substrate cannot do hierarchy. Alternative (Gemini deep research):
hierarchical state IS computed across intermediate layers but the canonical
extraction reads only L29's residual stream, where bracket-depth distinctions
have been collapsed by L29's global-attention compression. The hierarchy
info is "scattered and collapsed."

LIMe tests this by giving the trainable adapter explicit access to K/V
buffers across ALL frozen layers via a learned per-head cross-attention
router.

## Architecture

- **K/V Capture:** Hook each frozen layer's self_attn to capture post-RoPE
  K and V tensors.
  - L24-28 (sliding): K, V = [B, 16, T, 256] (16 KV heads, head_dim=256)
  - L29 (global): K, V = [B, 4, T, 512] (4 KV heads, head_dim=512, K=V)
  - Total KV heads across 6 layers: 5 × 16 + 1 × 4 = 84

- **Router:** For each of H_q trainable query heads, learnable router
  weights r ∈ R^6 (softmax over layers) select which layer's K/V to attend to.
  Per-head layer mixing: K_routed = Σ_l r[l] · proj_l(K_l).

- **Cross-attention:** Trainable Q (from task input encoding) attends over
  routed K/V. Standard scaled dot-product attention.

- **Decoder:** Linear on cross-attention output.

- **Trainable params:** ~200-400K (Q-projector + router + per-layer K/V
  projectors + decoder). No NTM, no FiLM.

## Conditions

| Abbrev | Task | Seeds | Notes |
|--------|------|-------|-------|
| LIMe_dyck2 | Dyck-2 | 42, 1337 | PRIMARY — 2 seeds for confidence |
| LIMe_gol | GoL Hilbert | 42 | Secondary boundary test |
| LIMe_copy | copy | 42 | Sanity control |
| LIMe_ar | assoc_recall | 42 | Sanity control |
| LIMe_add | addition | 42 | Sanity control |
| LIMe_ca | CA R90 | 42 | Sanity control |

All: 50k steps, batch=32, lr=3e-4, AdamW wd=0.01, grad_clip=10.

## Baselines

| Task | A7 L30 | Notes |
|------|--------|-------|
| Dyck-2 | 0.031 | Known structural ceiling |
| GoL Hilbert | 0.129 L8 | Known structural ceiling |
| copy | ~0.000 | Near-perfect |
| AR | best-ckpt | |
| addition | best-ckpt | |
| CA R90 | best-ckpt | |

## Predictions

### Scenario A — "Extraction artifact" (optimistic)
LIMe breaks Dyck-2 ceiling to <0.015 L30. The boundary was a reading
mechanism limitation, not a substrate limitation. Intermediate layers DO
compute bracket-depth, and LIMe's cross-attention over K/V buffers can
extract it. Massive paper update needed.
- Expected router: Dyck-2 heavily weights L25-27 (intermediate layers)
- Working tasks: comparable or better than A7

### Scenario B — "Substrate limit" (moderate)
LIMe ≈ A7 on Dyck-2 (~0.031). Boundary is real — the substrate genuinely
cannot represent hierarchical state, regardless of extraction method.
LIMe's advantage (if any) shows up only on working tasks via better routing.
- Expected router: near-uniform or arbitrary on Dyck-2
- Working tasks: small improvements from better K/V access

### Scenario C — "Intermediate" (mixed)
LIMe gives 1.5-2x improvement on Dyck-2 (0.015-0.020 L30). Hierarchy
info is partly scattered across layers, partly absent. Cross-attention
can extract some but not all.
- Expected router: Dyck-2 favors early-to-mid layers (L24-26)
- Working tasks: comparable to A7

## My bet

**Scenario B**, with 70% confidence.

**Reasoning:**
1. PR #21 already tried scaling the adapter to 60M params — if the info
   were there but hard to extract, more capacity should have helped. It
   didn't.
2. The frozen Gemma slice (L24-29) is only 6 layers of a 60-layer model.
   If hierarchical computation happens in Gemma's original forward, it
   happens across MANY layers. Our 6-layer window may not contain it.
3. The Dyck-2 ceiling held across 6L/12L/18L slices (PR #18). Even 18
   frozen layers didn't help. The computation simply isn't there.
4. The per-head routing experiment (PR #29) showed Dyck-2 best L30=0.029
   with routing — barely different from 0.031. Direct head access didn't
   help.

However, LIMe is qualitatively different from prior attempts: it gives
cross-attention over K/V (not just residual stream output), which could
access information that's present in the key-value computation but lost
in the output projection. This is why I give 20% to Scenario A and
10% to Scenario C.

## What would change my mind

- If LIMe Dyck-2 L30 < 0.015: Scenario A confirmed — the boundary was
  extraction, not substrate. Need to rerun with more layers (L0-29).
- If LIMe Dyck-2 ≈ A7 but router weights heavily favor L25-27: partial
  evidence for Scenario C — intermediate layers have SOME signal.
- If router weights are uniform on Dyck-2: Scenario B confirmed — no
  layer has useful hierarchical info.

## Expected router patterns

| Task | Expected layer preference | Reasoning |
|------|--------------------------|-----------|
| Dyck-2 | uniform or L27 | if B: no useful signal; if A: mid layers |
| GoL | uniform | outside boundary |
| copy | L28-29 | per-head routing showed L28-29 for copy |
| AR | L26 | per-head routing showed L26 for AR |
| addition | L27 + L29 | per-head routing showed L27.25 + L29 |
| CA R90 | L27 + L29 | per-head routing showed L29.2 + L27.14 |
