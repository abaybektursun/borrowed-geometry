# Experiments

Per-ablation work logs. One file per ablation. Each file: hypothesis, config,
status, full per-seed results, lessons learned, links to artifacts.

For chronological session-by-session narrative, see `../WORK_LOG.md`.
For project plan, see `../EXPERIMENT_PLAN.md` and `../ENGINEERING_PLAN.md`.

## Index

| ID  | Ablation | Backbone | Status | Best L20 | Best L30 | Best L120 |
|-----|----------|----------|--------|----------|----------|-----------|
| [EXP-001](EXP-001-A0-lstm-baseline.md) | A0 | LSTM 256 (Graves classic) | done (n=2) | 0.090 | 0.287 | 0.500 |
| [EXP-002](EXP-002-A1-identity-control.md) | A1 | Identity + LayerNorm | done (n=1) | 0.438 | 0.469 | 0.498 |
| [EXP-003](EXP-003-A2-random-gemma-control.md) | A2 | Random-init Gemma L24-29 | done (n=1) | 0.000 | 0.481 | 0.497 |
| [EXP-004](EXP-004-A5-frozen-valley.md) | **A5** | **Frozen Gemma 4 31B L24-29** | **done (n=1)** | **0.000** | **0.137** | **0.437** |
| [EXP-005](EXP-005-A3-early-layers.md) | A3 | Frozen Gemma L0-5 (early) | **done 42** (L0 stats) + running 1337 on GH200 | 0.0001 | 0.234 | 0.466 |
| [EXP-006](EXP-006-A4-late-layers.md) | A4 | Frozen Gemma L54-59 (late) | **done 42** (L54 stats) + running 1337 on GH200 | 0.000 | 0.372 | 0.475 |
| [EXP-007](EXP-007-seed-1337-replication.md) | A1/A2/A5 × 1337 | (multiple) | primary H100 done (A1/A2/A5) | — | — | — |
| [EXP-008](EXP-008-A5-instrumented.md) | A5 | Frozen Gemma L24-29 + full instrumentation | primary H100 running (A5/99 + A5/2024) | — | — | — |

## Conventions

- **Status** ∈ {planned, running, done, killed, failed}
- **n** = number of seeds completed
- **Best metrics** = lowest bit-error eval value seen across the run (last-sane eval if NaN'd)
- All eval lengths are out-of-distribution beyond L20 (training range = [1, 20])
- Lower bit-error = better. 0.5 = random.

## Adding a new experiment

1. Pick next free EXP-NNN.
2. Create `EXP-NNN-{ablation_id}-{slug}.md` from the template at the bottom of any existing file.
3. Add row to the table above.
4. Link config, results, scripts.

## Hypothesis evidence summary (2026-04-14 ~16:20 UTC)

> **Frozen mid-depth Gemma 4 31B layers form a useful geometric substrate
> for differentiable memory operations. The effect is depth-specific
> and monotonic: valley > early > late.**

Live depth profile at step 34000 (partial, both runs on GH200, fork):

| len  | A3 v2 (L0-5)  | A4 v2 (L54-59) | A5 v2 (L24-29) |
|------|---------------|----------------|----------------|
| L10  | 0.0001        | 0.0000         | 0.0000         |
| L20  | 0.0005        | 0.0000         | 0.0000         |
| L30  | **0.235**     | **0.384**      | **0.137**      |
| L40  | 0.341         | 0.416          | 0.234          |
| L60  | 0.384         | 0.441          | 0.339          |
| L120 | 0.461         | 0.475          | 0.437          |

- **A5 (valley) ≫ A3 (early) ≫ A4 (late) on length generalization.** Clean
  monotonic ordering. The compression-valley hypothesis is supported
  from BOTH sides (not just "Gemma helps"; specifically the valley helps).
- **A5 ≫ A2** on L30 (3×): random Gemma layers fail length generalization
  completely. Pretraining matters, not just architecture.
- **A5 ≫ A1** on everything. Capacity-matched identity backbone barely
  learns. Frozen Gemma layers are doing real work, not just providing
  parameters.
- **A4 with correct L54 stats CONVERGES in-distribution** (L10/L20 = 0),
  reversing the v1 "A4 never learns" result. Late layers CAN fit the
  training distribution — they just don't length-generalize.

**Still needed**:
1. **Instrumentation** (EXP-008) — per-module grad norm, frozen-attention
   entropy, NTM addressing diagnostics. Biggest gap.
2. Seed 1337 for depth controls (A3/1337, A4/1337) — fork TODO.
3. Investigate A5 step-40k transient via instrumented rerun.
4. Recalibrate `data/gemma_stats.pt` with ~1000-token corpus (fork has
   done this: `data/gemma_stats_L{0,24,54}.pt` on GH200, 908 tokens).
