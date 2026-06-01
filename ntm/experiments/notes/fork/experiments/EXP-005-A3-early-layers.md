# EXP-005 — A3 Frozen Gemma early layers L0-5 (depth control)

**Ablation**: A3
**Backbone**: `GemmaSlice(start=0, end=5)` — frozen Gemma 4 31B layers 0-5. Pre-valley, low-depth representations.
**Trainable params**: 6,142,744 (same as A5/A2)
**Status**: planned (not yet started)

## Hypothesis

A3 is one half of the **depth-control pair**. The hypothesis is specifically
that *mid-depth* (compression valley) layers do the work — not just any
frozen Gemma layers. A3 takes the same six-layer architecture but slices
from the early end of the network.

If A3 ≈ A5 on length generalization: the result is "any 6 frozen Gemma
layers help" — the compression-valley claim collapses.

If A3 ≪ A5 on length generalization: the result is "specifically the
mid-depth valley helps" — the compression-valley claim is supported by
direct evidence, paper-ready.

## Why this is the highest-leverage next experiment

Without A3 (and its sibling A4), the claim from EXP-004 is "frozen Gemma
helps NTM" — interesting but a weaker version of Lu et al. 2021. With A3+A4
showing that early/late layers help LESS than the valley, the claim becomes
"the compression-valley specifically provides length-generalising structure"
— the actual novel scientific contribution.

## Config (planned)

`configs/A3.yaml` — identical to `configs/A5.yaml` except:
```yaml
backbone:
  type: gemma
  start: 0
  end: 5
  model_dir: /home/ubuntu/models/gemma-4-31B
out_dir: results/A3/42
```

L0–L5 layer types per `constants.LAYER_TYPES`:
`(sliding, sliding, sliding, sliding, sliding, full)`. Same as L24–L29. The
slice has the same internal structure, just different pretrained weights.

## Predictions

- L20 (in distribution): A3 will likely match A5 (~0.000) — early layers can
  still memorise the training distribution.
- L30+ (OOD): A3 will be worse than A5. Best guess: A3 L30 ∈ [0.20, 0.35]
  vs A5 L30 = 0.137. Strongest signal expected at L30–L60 — late enough to
  test generalisation but not so far OOD that everything collapses.
- L120: A3 likely closer to random (0.50) than A5 (0.44).

## Stats matcher

Caveat: `data/gemma_stats.pt` was calibrated from L24 input. For A3, the
correct calibration target is L0 input — i.e. the model embedding output.
Two options:
1. Recalibrate stats for L0 input. Cleanest.
2. Reuse L24 stats. Wrong distribution but quick smoke test first to see if
   A3 trains at all.

Recommendation: smoke-test reusing L24 stats; if A3 trains, recalibrate L0
stats and rerun for the final figure.

## Run plan

```
# After verifying GPU is free
cd ~/ntm-frozen-gemma
cp configs/A5.yaml configs/A3.yaml
# edit start: 0, end: 5, ablation: A3, out_dir: results/A3/42
~/gemma4/bin/python -m src.train --config configs/A3.yaml --device cuda
```

ETA: ~2.5h on uncontended H100. Same as A5.

## Success criteria

- Run completes 50k steps without NaN.
- A3 vs A5 comparison shows:
  - L20: ≈ similar (both small).
  - L30+: A3 worse than A5 by a clear margin.

## What to do with the result

- A3 ≪ A5 on L30+: launch A4 (late layers) to confirm the directional
  claim, then write up.
- A3 ≈ A5 on L30+: serious update against compression-valley specificity.
  Pivot to "frozen pretrained transformers help differentiable memory" as
  the claim — still publishable but a different paper.

## Artifacts (when run)

- `results/A3/42/metrics.json`
- `results/A3/42/checkpoint.pt` (or `last.pt`)
- Live log: `/tmp/a3_42.log`

## Open questions

- Should A3 use a recalibrated stats matcher targeting L0 input
  distribution? (Probably yes for the final figure.)
- Is L0-5 the right "early" range, or should we use L6-11 to skip the
  embedding-adjacent layers? L0 is essentially raw embedding; L6 is the
  first layer past the early "embedding refinement" zone (Skean et al.
  2025). L6-11 may be the cleaner "early but real layers" comparison.
