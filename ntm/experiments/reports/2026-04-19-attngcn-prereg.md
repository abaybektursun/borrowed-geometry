# AttnGCN — Pre-Registration

**Date:** 2026-04-19
**Branch:** `exp/extract-attngcn`
**Author:** Agent 1

## Hypothesis

GoL 2D shows "memorization without generalization" (memory note gol_2d_result).
Standard interpretation: substrate has no 2D primitives. Alternative (from
mech-interp literature): transformers solving 2D tasks learn convolutional-like
attention patterns (3x3 neighbor attention). These live in the QK^T attention
scores, NOT the residual stream. Single-tap residual reading discards adjacency
information. GCN-style readout over attention patterns may expose 2D-relational
primitives the residual hides.

## Architecture

- Frozen GemmaSlice L24-29 runs in **eager attention mode** to capture
  post-softmax attention weights A_{l,h} ∈ R^{T×T} for all 192 heads
- Treat each A_{l,h} as a directed weighted adjacency matrix on T nodes
- Node features: input embeddings projected to d_gcn=128
- Learnable per-head gate α_{l,h} (192 scalars, softmax)
- Combined adjacency: A = Σ α_{l,h} · A_{l,h}
- GCN layers (2): H' = ReLU(A · H · W + H · W_self)
- Output projection: d_gcn → hidden_dim → decoder

Trainable params: ~1.5M (node_proj 5376→128, gcn layers 128→128 ×2,
out_proj 128→5376, 192 gate logits).

## Conditions

| Abbrev | Task | Seeds | Notes |
|--------|------|-------|-------|
| AGCN_gol_hilbert | GoL Hilbert | 42, 1337 | PRIMARY |
| AGCN_gol_raster | GoL raster | 42 | PRIMARY |
| AGCN_ca | CA Rule 90 | 42 | 1D control |
| AGCN_copy | copy | 42 | Non-spatial control |

All: 50k steps, batch=32, lr=3e-4, AdamW wd=0.01, grad_clip=10.

## Baselines (from `docs/BASELINES.md @ ee638ca`)

| Task | Arch | Best L8/L30 | Notes |
|------|------|-------------|-------|
| GoL Hilbert | A5 | L8=0.213 | Known ceiling |
| GoL raster | A5 | L8=0.081 | Known ceiling |
| GoL raster | A0 mean | L8=0.254 | LSTM baseline |
| GoL Hilbert | A0big_hilbert | L8=0.050 | Big LSTM |
| CA R90 | A7 mean | L30=? | Strong A7 |
| copy | A7 mean | L30=0.193 | |

## Predictions

### Scenario A — "Attention encodes 2D" (optimistic)
AGCN breaks GoL OOD generalization. Attention heads in frozen Gemma have
learned convolutional-like patterns (attend-to-neighbor) from language
pretraining. GCN readout extracts this, enabling 2D spatial reasoning.
- GoL: <2x error on largest eval grid vs A7. OOD curve improves.
- CA R90: comparable or better (1D spatial also in attention).
- Gate inspection: specific heads get high weights, correlating with
  spatial attention patterns.

### Scenario B — "No 2D primitives" (moderate)
AGCN ≈ A7 on GoL. The substrate genuinely lacks 2D spatial computation.
Attention patterns in frozen language-pretrained Gemma don't encode
2D spatial adjacency when given GoL input.
- GoL: same ceiling as A7/A5.
- CA R90: comparable (attention adjacency may help 1D slightly).
- Gate inspection: near-uniform or arbitrary.

### Scenario C — "Helps in-distribution, fails OOD" (mixed)
AGCN improves small-grid GoL (L4-L6) but not large-grid (L10-L12).
Attention patterns encode some local adjacency but can't generalize
to larger grids because the positional patterns change with grid size.
- GoL L4: better. GoL L8+: same ceiling.
- CA: helps small L, same ceiling at long L.

## My bet

**Scenario B**, with 75% confidence.

**Reasoning:**
1. Gemma was pretrained on text, not 2D spatial data. Its attention
   patterns reflect sequential text structure (next-token, co-reference),
   not 2D grid adjacency. The input encoding (raster/Hilbert) maps 2D
   grids to 1D sequences — the resulting attention patterns would need
   to discover grid topology from the input, which is a task-specific
   computation the frozen model hasn't learned.

2. The SI experiment (PR #21) tried 60M trainable adapter and still
   couldn't generalize. If the information existed in the frozen
   representations (including attention), a large adapter should have
   found it.

3. The causal attention mask limits adjacency: each token only attends
   to previous tokens. For raster scan, this means a cell can't see
   neighbors below it. The GCN is working with half-information.

4. Five prior approaches failed on GoL generalization (A5, A7, SI,
   HR per-head routing, LIMe). Adding GCN on attention patterns is a
   fundamentally different extraction surface, but the substrate issue
   likely persists.

I give 15% to Scenario C (helps small grids via local attention) and
10% to Scenario A (genuine 2D breakthrough).

## Expected gate patterns

| Task | Expected | Reasoning |
|------|----------|-----------|
| GoL | near-uniform or L29 | no 2D signal; global attention (L29) covers most |
| CA R90 | L28-L29 | 1D adjacency in attention |
| copy | L28-L29 | same as HR/LIMe copy pattern |
