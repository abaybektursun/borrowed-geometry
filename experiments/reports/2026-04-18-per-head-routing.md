# Per-Head Sparse Routing — Results

**Date:** 2026-04-18 / 2026-04-19
**Branch:** `exp/extract-headroute`
**Pre-registration:** `experiments/reports/2026-04-18-per-head-routing-prereg.md`
**Compute:** GH200 (ubuntu@192.222.50.71), ~8.5 hours total

## Question

Does per-head routing from frozen Gemma L24-29 attention heads improve
over A7's residual-stream extraction? Do learned gate weights match
mechanism analysis findings (PR #19)?

## Architecture

PerHeadRouter hooks into each layer's self_attn.o_proj, captures per-head
pre-o_proj activations (192 heads = 32 heads × 6 layers), applies learnable
softmax gate, routes through frozen o_proj, sums. Linear decoder on output.
Only 192 extra trainable parameters beyond A7.

- L24-28 (sliding_attention): 32 heads × 256 head_dim
- L29 (full_attention): 32 heads × 512 global_head_dim
- Total: 192 heads, 113,096 trainable params

## Results

### Best-checkpoint bit error per task and length

| Task | L4 | L8/L10 | L20 | L30 | L40 | L60 |
|------|-----|--------|------|------|------|------|
| **copy** | — | L10=0.000 | 0.000 | 0.230 | 0.299 | 0.405 |
| **AR** | 0.000 | L8=0.006 | L20=0.026 | 0.043 | — | — |
| **addition** | — | L10=0.011 | 0.189 | 0.367 | 0.414 | 0.467 |
| **CA R90** | — | L10=0.000 | 0.074 | 0.378 | 0.448 | 0.478 |
| **Dyck-2** | — | L10=0.000 | 0.001 | **0.029** | 0.042 | 0.048 |
| **GoL Hilbert** | 0.091 | L8=0.303 | — | — | — | — |

### Comparison with A7 baselines

Baselines from `docs/BASELINES.md` @ `ee638ca` (best-checkpoint, not final-step).

| Task | HR best L30 | A7 best-ckpt L30 | Delta | Verdict |
|------|-------------|------------------|-------|---------|
| copy | 0.230 | 0.193 (mean) | +19% | HR ~20% worse |
| AR | 0.043 | 0.049 (mean) | -12% | HR comparable |
| addition | 0.367 | 0.321 (mean) | +14% | HR ~15% worse |
| CA R90 | 0.378 | 0.257 (A5 mean) | +47% | HR much worse |
| Dyck-2 | 0.029 | 0.027 (mean) | +7% | HR tied (n=1 vs n=2) |
| GoL Hilbert | L8=0.303 | L8=0.129 (A7) | **much worse** | HR hurts GoL |

**Key finding:** Per-head routing does NOT improve over A7 on any task.
On copy, addition, and CA, HR is 15-47% worse at length generalization.
Dyck-2 (0.029 vs 0.027) is within seed variance — tied, not improved.

### Learned gate weights — task-specific head routing

The primary contribution of this experiment is the gate analysis, which
reveals clear task-specific routing patterns:

| Task | #1 Head | Weight | Top Layer | Gate Entropy | Pattern |
|------|---------|--------|-----------|-------------|---------|
| copy | L29.2 | 7.0% | L28-29 | 4.57 | Deep layers (full-attn L29 dominant) |
| AR | L26.5 | 7.6% | L26 | 4.13 | Single layer (L26 only, top-8 all L26) |
| addition | L27.25 | 7.6% | L27+L29 | 4.64 | Mixed (L27 primary + L29 support) |
| CA R90 | L29.2 | 24.0% | L27+L29 | 2.35 | Ultra-sparse (top-4 = 70% weight) |
| Dyck-2 | L27.4 | 7.5% | L27+L28 | 4.83 | Moderate (L27 primary) |
| GoL | L29.22 | 2.0% | uniform | 5.15 | Near-uniform (no useful heads) |

#### Gate concentration correlates with task structure

1. **CA R90** has the sparsest routing (entropy 2.35, 4 heads = 70%).
   The task has the most regular structure (local XOR rule).

2. **AR** routes exclusively to L26 (top-8 all L26). This is the
   shallowest layer focus, suggesting AR uses different computational
   primitives than other tasks.

3. **Copy and addition** both favor L29 (the full_attention layer) but
   with different secondary heads.

4. **GoL** shows near-uniform gates (entropy 5.15/5.257) — no useful
   heads found. Consistent with GoL being outside the borrowed geometry
   boundary.

### Comparison with mechanism analysis (PR #19)

PR #19 identified critical heads via ablation: L27.28 (universal copy),
L26.28 (copy exaptation), L27.3 (CA/addition), L27.2 (AR).

**The gate weights do NOT match these specific heads:**
- Copy: gates select L29.2, L28.15 — NOT L27.28
- AR: gates select L26.5, L26.31 — NOT L27.2 (though same layer L26)
- CA: gates select L29.2, L27.14, L27.23 — NOT L27.3

The mechanism analysis identified heads whose ABLATION caused the largest
performance drop. The per-head router identifies heads whose OUTPUT is
most useful for the decoder. These are different questions — ablation
measures necessity (which heads can't be removed), while routing measures
sufficiency (which heads provide the best signal for the task).

## Prediction scorecard

| # | Prediction | Result |
|---|-----------|--------|
| A | Direct access breaks interference → 2-3x faster copy | **Wrong** — HR worse on copy length gen |
| B | Modest routing benefit, 10-30% faster | **Wrong** — no improvement on any task |
| C | Residual stream is sufficient | **Closest** — HR ≈ or worse than A7 |

**Outcome: Scenario C confirmed.** The residual stream already provides
sufficient access to head outputs. Per-head routing adds complexity
without benefit. On tasks with strong signals (copy, CA), routing
is 15-47% worse at length generalization — the gate concentrates on
a few heads and loses the balanced residual-stream representation
that A7 benefits from. Dyck-2 ties A7 within seed variance (0.029
vs 0.027 mean, n=1 vs n=2).

## Interpretation

1. **Residual stream is not a bottleneck.** A7's post-o_proj residual
   already exposes all head information to the linear decoder. The
   per-head gate can't improve on this because the decoder already has
   access to the same information via the linear sum.

2. **Routing HURTS length generalization.** By concentrating on specific
   heads, the model becomes dependent on those heads' specific behaviors.
   At longer sequences (OOD), these heads may shift behavior, causing
   worse extrapolation than the balanced residual.

3. **Gate analysis is the main contribution.** While routing doesn't
   improve performance, the learned gate weights provide independent
   confirmation of task-specific computation in frozen Gemma:
   - Different tasks route to different layers (L26 for AR, L27 for
     Dyck-2/addition, L28-29 for copy/CA)
   - Gate concentration correlates with task regularity (CA ultra-sparse,
     GoL uniform)
   - This supports the "discrete-sequential computation library" thesis
     from a new angle

4. **Ablation ≠ routing.** The heads that matter for ablation (PR #19)
   are not the heads that get highest gate weight. This is theoretically
   expected — removing a critical head damages the residual stream for
   downstream layers, but that same head's direct output may not be the
   most informative signal for a linear decoder.

## Compute

| Condition | Wall time | Steps/sec |
|-----------|-----------|-----------|
| HR_copy | ~99 min | ~8.4 |
| HR_ar | ~74 min | ~11.3 |
| HR_add | ~102 min | ~8.2 |
| HR_ca | ~102 min | ~8.2 |
| HR_dyck2 | ~97 min | ~8.6 |
| HR_gol | ~estimated 140 min | ~6.0 |
| **Total** | **~10.2 hours** | |

Note: GoL ran slower due to GPU contention with other agents' processes.
