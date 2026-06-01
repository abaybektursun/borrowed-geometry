# EXP-008 — A5 instrumented rerun (investigation of step-40k transient + depth-control verification)

**Ablation**: A5 (frozen Gemma L24-29)
**Status**: PLANNED (launch when current A4 v2 + A3 v2 complete on GH200, ~17:15 UTC)
**Purpose**: The single most important missing piece of the project's evidence is **frozen-Gemma attention entropy per layer**. Without it, the hypothesis "frozen mid-depth layers are doing novel computation on binary inputs" is indirect evidence only. Plus: A5/42 v2 had an unexplained single-step gradient spike at step ~31800 and eval regression at step 40000. Second instrumented run lets us capture both.

## Hypothesis

Two things to measure:

1. **Frozen-Gemma attention entropy**. If entropy H(attn) ≈ log(T) the frozen layers collapsed to uniform — the adapter is doing everything. If H(attn) is structured (low entropy, concentrated on specific positions), the layers are actually computing over the task. This distinguishes "frozen Gemma is useful computation" from "frozen Gemma is expensive no-op and only the adapter matters".

2. **Per-module grad norm history through the step-40k transient**. The current run (captured offline) showed a single-step spike (`gnorm=27.88 loss=0.825` at step 31800) and a delayed eval regression (L20 = 0.000 → 0.247 → 0.000 over three evals). Per-module decomposition tells us whether the blowup originates in NTM addressing (likely sharpening drift), in the adapter (unlikely — adapter is post-Gemma and weight-norm stable), or in the stats_matcher (possible, since γ/β are trainable and can drift).

## Config

`configs/A5_instr.yaml` — identical to A5.yaml but with:
```yaml
instrument:
  enabled: true
  spike_gnorm_threshold: 5.0
  canary_length: 20
  canary_seed: 999999
```

Uses new calibrated `data/gemma_stats_L24.pt` (908 tokens, fork recalibration) instead of old 287-token `data/gemma_stats.pt`.

## Expected runtime

~2.5h on uncontended GH200. Instrumentation overhead ~5% (per-module grad norm is ~20 tensor norms per step; attention entropy and NTM trace collection are eval-only).

## Metrics captured beyond the baseline

- Tier 1: per-module grad norm every step, per-tensor finite-grad check + skip, weight drift, spike dumps on gnorm>5, in/OOD mean curves
- Tier 2: frozen-Gemma attention entropy per layer (L24-29), NTM addressing entropy + row usage + shift distribution, backbone output stats drift
- Tier 3: canary fixed-batch bit_err every eval
- Tier 4: best-so-far checkpoints keyed by {L20, L30, L60, avg_OOD}

## Success criteria

- **A5/42 v3 reaches L30 ≤ 0.14 by step 50k** (reproduces v2 ballpark)
- **Captures at least one spike.pt** if the step-40k transient reproduces deterministically
- **Attention entropy per frozen layer is meaningfully below log(T) = log(42) ≈ 3.74** at step 50k, confirming the layers are doing structured attention rather than collapsing to uniform
- **NTM w_write row usage ≈ 20** (the copy length) at converged state, not 5 (too sparse) or 128 (diffuse)

## Output artifacts

- `results/A5_instr/42/metrics.json` — standard metrics file
- `results/A5_instr/42/instr.jsonl` — full instrumentation event stream
- `results/A5_instr/42/spikes/spike_{step}.pt` — any gradient spikes captured
- `results/A5_instr/42/{best_L20,best_L30,best_L60,best_avg_ood}.pt` — best trainable states
- `results/A5_instr/42/checkpoint.pt` — final state
- `results/A5_instr/42/last.pt` — periodic checkpoint

## Open questions this run answers

1. **Do frozen L24-29 layers attend structurally?** Attention entropy per layer will tell us.
2. **Where does the step-40k gnorm spike originate?** Per-module grad history around the spike.
3. **What policy does A5 learn?** NTM shift distribution entropy + w_write row usage pattern.
4. **Does backbone output drift?** Fixed-canary output stats over training.
