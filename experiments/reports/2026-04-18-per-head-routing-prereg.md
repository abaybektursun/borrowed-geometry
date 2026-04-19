# Per-Head Sparse Routing — Pre-Registration

**Date:** 2026-04-18
**Branch:** `exp/extract-headroute`
**Author:** Agent 1

## Hypothesis

Mechanism analysis (PR #19) identified task-specific critical heads:
- L27.28 — universal copy head (copy + addition)
- L26.28 — exaptation (text-copying circuit reused for task-copying)
- L27.3 — CA/addition
- L27.2 — AR

Currently the adapter sees only the post-o_proj summed residual stream — a
single 5376-d vector that aggregates all 32 heads per layer. Exposing per-head
outputs with learnable routing should give the decoder direct access to critical
heads, improving sample efficiency on tasks with known top heads.

## Architecture

- **Backbone:** Frozen GemmaSlice L24-29 (unchanged)
- **Extraction:** Hook into each layer's self_attn, capture pre-o_proj per-head
  outputs. L24-28 (sliding): 32 heads × 256 head_dim. L29 (full): 32 heads × 512
  global_head_dim. Total: 192 heads.
- **Gating:** Learnable gate g ∈ R^192 (one scalar per head). Softmax across
  all 192 heads. Gate weights multiplied into pre-o_proj tensor before applying
  each layer's frozen o_proj.
- **Output:** Gated sum of per-head o_proj outputs → [B, T, 5376] → linear decoder.
- **No NTM, no FiLM adapter** (A7-style parallel path).
- **Trainable params:** input_enc + stats_matcher γ/β + 192 gate logits + decoder
  ≈ same as A7 plus 192 params.

## Conditions

| Abbrev | Task | Train L | Eval L |
|--------|------|---------|--------|
| HR_copy | copy | 1-20 | 10,20,30,40,60,80,100,120 |
| HR_ar | assoc_recall | 2-8 | 4,8,12,16,20,30 |
| HR_add | addition | 1-20 | 10,20,30,40,60,120 |
| HR_ca | CA Rule 90 | 3-20 | 10,20,30,40,60 |
| HR_dyck | Dyck-2 | 3-20 | 10,20,30,40,60 |
| HR_gol | GoL Hilbert | 4-8 | 4,6,8,10,12 |

All: seed=42, 50k steps, batch=32, lr=3e-4, AdamW wd=0.01, grad_clip=10.

## Baselines (A7 best-checkpoint)

| Task | A7 L30 | Notes |
|------|--------|-------|
| copy | ~0.00 | perfect or near-perfect |
| assoc_recall | best-ckpt | from A7_assoc_recall_s42 |
| addition | best-ckpt | from ADD_A7_s42 |
| CA R90 | best-ckpt | from prior runs |
| Dyck-2 | 0.031 | known structural ceiling |
| GoL Hilbert | 0.129 L8 | known structural ceiling |

## Predictions

### Scenario A — "Direct access breaks interference" (optimistic)
Per-head routing eliminates destructive interference from non-critical heads.
- Copy: 2-3x faster convergence to L30≈0
- AR: 1.5x sample efficiency gain
- Addition: 1.5-2x improvement on L30
- CA R90: small improvement (already very good)
- Dyck-2: stays at ~0.031 (structural, not interface)
- GoL: stays at ~0.129 (structural, not interface)
- Gate inspection: top-3 heads per task match mechanism findings (>0.5 weight)

### Scenario B — "Modest routing benefit" (moderate)
Routing helps but residual stream already provides most information.
- Copy: 10-30% faster convergence, same final performance
- AR: comparable to A7
- Addition: 10-20% improvement on L30
- CA R90: flat (already saturated)
- Dyck-2: flat at ceiling
- GoL: flat at ceiling
- Gate inspection: known critical heads rank in top-10 but weight is distributed

### Scenario C — "Residual stream is sufficient" (pessimistic)
Per-head routing adds complexity without benefit. The o_proj + residual aggregation
is not a bottleneck — all head information is already accessible.
- All tasks: HR ≈ A7 within seed variance
- Gate inspection: weights near-uniform or arbitrary (not matching mechanism map)
- Extra 192 params don't help or marginally hurt via optimization noise

## My bet

**Scenario B**, leaning toward C.

**Reasoning:** The residual stream after o_proj is a linear sum of per-head contributions.
A linear decoder on top of this can already access any linear combination of head
outputs (since linear(sum(heads)) = sum(linear(head_i))). The gate adds a
multiplicative control that the linear decoder can't express — it scales heads
BEFORE o_proj mixing — but the practical impact should be small because:
1. A7 already achieves near-perfect copy (L30≈0), so headroom is minimal on the
   strongest task.
2. The mechanism work showed 89% of variance from just 3 primitive circuits —
   the information IS flowing through the residual stream.
3. The Dyck-2 and GoL ceilings are structural (wrong computational class), not
   interface limitations.

The most likely win is on addition (the task with most headroom where specific heads
matter), with copy convergence speed as a secondary signal.

## What would change my mind

- If HR_copy converges 3x faster than A7 at L30, Scenario A is likely correct.
- If gate weights are near-uniform across all tasks, Scenario C is confirmed.
- If Dyck-2 or GoL improve beyond known ceilings, the mechanism analysis was
  incomplete and per-head routing accesses previously unavailable computation.

## Expected gate patterns (if B or A)

| Task | Expected top heads | Basis |
|------|-------------------|-------|
| copy | L27.28, L26.28 | PR #19: TxtCopy heads |
| AR | L27.2, distributed | PR #19: AR was distributed |
| addition | L27.28, L27.3 | PR #19: copy + CA overlap |
| CA R90 | L27.3 | PR #19: CA head |
| Dyck-2 | uncertain | outside known circuit map |
| GoL | uncertain | outside known circuit map |
