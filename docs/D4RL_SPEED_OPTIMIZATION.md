# GemmaDT Training Speed — L40S Optimization Findings

**Target**: reduce 11.7h (baseline) per 100K-iter walker2d run.
**Method**: hardcore profiling + kernel-level optimization attempts.
**Conclusion**: **1.50x achievable on L40S (11.7h → 7.9h)**. Core workload is compute-bound on bf16 tensor cores. Further speedup needs hardware upgrade (H200) or arch change (breaks apples-to-apples claim).

## Baseline

| Metric | Value |
|---|---|
| Trainable params | 521,478 |
| Frozen params | 2,928,805,376 |
| Per-iter (L40S unoptimized) | **425 ms** |
| 100K iter wall | **11.8h** |
| GPU peak mem | 15.4 GB |

## Decomposition of Tier A knobs

Measured on 50-iter bench, B=64 K=20, post-warmup (compile amortized):

| Config | ms/iter | Peak GB | Speedup |
|---|---|---|---|
| baseline (no opt) | 415 | 15.4 | 1.00x |
| NF4 quant (bitsandbytes Linear4bit) | 437 | 11.1 | **0.95x** |
| torch.compile (reduce-overhead) | **263** | 13.2 | **1.58x** |
| NF4 + compile | 278 | 19.9 | 1.49x |

**Headline finding**: NF4 quant is a **net negative on L40S**.
- Saves memory bandwidth (frozen weights stored 4-bit), but this matters only
  when workload is memory-bound.
- L40S matmul is compute-bound on bf16 tensor cores — NF4 dequant adds work
  without opening a bottleneck.
- NF4 + compile pathologically inflates peak memory (compile unrolls dequant
  paths).
- **Keep**: `quantize_nf4: false`, `compile_backbone: true`.

## Compile mode sweep (with tf32=high)

| Mode | ms/iter | Peak GB | Notes |
|---|---|---|---|
| reduce-overhead | 267 | 13.2 | uses CUDA graphs; lowest mem |
| max-autotune | 259 | 19.0 | autotunes kernels; +5.8 GB mem for 3% gain |
| default (no reduce) | 262 | 24.9 | biggest mem, middle speed |
| fullgraph | 267 | 24.9 | same speed, bigger mem |

**Keep**: `mode="reduce-overhead"`. max-autotune's 3% win not worth +5.8 GB.

## SDPA backend sweep

| Backend priority | ms/iter |
|---|---|
| default (all available) | 270.9 |
| flash first | 270.3 |
| cudnn first | 272.2 |
| efficient only | 275.5 |
| math only | 279.3 |

Attention is <20% of compute; matmul (43008-dim MLP) dominates. SDPA backend
choice is ~1% noise. Flash attention already active by default for Gemma's
shapes.

## Per-iter profile (torch.profiler, 5 iters)

CUDA time share:

| Kernel group | % CUDA time |
|---|---|
| CompiledFunctionBackward | 47.7% |
| CompiledFunction (forward) | 39.9% |
| cutlass bf16 matmul | 75% (cumulative, spans fwd+bwd) |
| flash-attn fwd + bwd | 8.2% |
| triton fused norm/gelu | 3% |
| rest (opt step, host, etc) | <3% |

**Backward dominates because**: even though Gemma body is frozen
(requires_grad=False), autograd must retain the forward computation graph
to compute dL/d(gemma_input) which flows back to trainable stats_matcher
and modality embeds. This retains all activations, and the backward pass
computes input-gradients through every matmul. You can't short-circuit
this without breaking gradient flow to the student head.

## Theoretical compute floor (L40S)

Per-iter FLOPs (fwd only):
- Self-attn per layer: 4 × H² × B × T = 4 × 5376² × 64 × 60 = 4.4e11
- MLP per layer (gate + up + down): 3 × H × I × B × T = 3 × 5376 × 43008 × 64 × 60 = 2.67e12
- Per layer: **~3.11e12 FLOPs**
- 6 layers forward: **1.87e13 FLOPs**
- Backward adds ~0.5x (input-grad only, no weight grad): **~0.93e13**
- **Total per iter: ~2.8e13 FLOPs**

L40S bf16 peak: 362 TFLOPs. Realistic sustained: 70-120 TFLOPs.
- At 120 TFLOPs: 0.23 s/iter → 6.4h / 100K
- At 100 TFLOPs: 0.28 s/iter → 7.8h / 100K (**observed**)
- At 70 TFLOPs: 0.40 s/iter → 11.1h / 100K

**We're hitting ~100 TFLOPs sustained — near the realistic L40S peak for
this workload.** No more easy wins on this GPU.

## What we tried that didn't help

| Attempt | Result | Why |
|---|---|---|
| NF4 quantization | -5% | compute-bound, memory BW savings wasted |
| max-autotune compile | +3% (–5.8 GB mem) | marginal, mem trade-off |
| Force flash attention | <1% | Gemma already uses sdpa→flash by default |
| fullgraph compile | 0% | no additional fusion headroom |
| tf32 (fp32 matmul) | 0% | student ops tiny; Gemma is bf16 anyway |

## Paths to further speedup (NOT pursued — each breaks something)

| Direction | Est. speedup | Break |
|---|---|---|
| Reduce to 3 layers (L24-26) | 2.0x | not same-arch as published GemmaDT |
| Reduce context K=10 (seq 30) | 1.8x on attn | DT paper uses K=20 |
| fp8 matmul via TransformerEngine | 2x (fwd) | needs model surgery, numerical risk |
| Gradient checkpointing | -20% (hurts, not helps) | only helps memory-bound |
| Custom fused SwiGLU Triton kernel | 1.2-1.4x | real engineering (~2 days); need to write + validate |
| Distill 6-layer into 3-layer student first | 5-10x per iter | breaks the "use frozen Gemma" claim; is the distill-embed direction |
| H200 upgrade | 4-5x | hardware |

## Final config (production)

```yaml
train:
  # Tier A: 1.50x speedup on L40S for GemmaDT. Validated loss curve matches
  # unoptimized baseline (same first 500 iters trajectory within bf16 noise).
  quantize_nf4: false
  compile_backbone: true
```

## Wall-time comparison

| Run | Per-iter | 100K wall | $ on L40S @ $2.24/h |
|---|---|---|---|
| Baseline (s42, s1337 done) | 425 ms | 11.8h | $26 |
| Optimized (walker s42 overnight) | 284 ms | 7.9h | $18 |
| **Savings per run** | — | **3.9h** | **$8** |
| Across 6 runs (3 envs × 2 seeds) | — | **~23h** | **$52** |

## DT paper wall-time gap (unchanged conclusion)

| Method | Wall to reach DT 74.0 |
|---|---|
| DT paper from scratch on L40S | ~30-60 min |
| GemmaDT L40S unoptimized | ~5.8h (matches @ 50K iters) |
| GemmaDT L40S optimized | **~4.0h (matches @ 50K iters)** |
| GemmaDT H100 optimized (projected) | ~1.2h |
| GemmaDT H200 optimized (projected) | ~45 min |

**Conclusion**: closing the 10x DT-wall-time gap requires H100/H200 hardware.
Single L40S maxed out at ~4x DT wall time. Scientific claim integrity
preserved: same arch, same trainable head, same eval protocol, same data —
just faster iteration by removing torch eager-mode dispatch overhead.
