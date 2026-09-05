# EXP-006 — A4 Frozen Gemma late layers L54-59 (depth control)

**Ablation**: A4
**Backbone**: `GemmaSlice(start=54, end=59)` — frozen Gemma 4 31B layers 54-59. Post-valley, high-depth representations adjacent to the LM head.
**Trainable params**: 6,142,744 (same as A5/A2)
**Status**: planned (not yet started; should follow EXP-005)

## Hypothesis

The other half of the depth control. The compression valley is at ~50%
network depth; layers near the output (L54-59) are typically interpreted
as task-specialised features that pull representations toward the
next-token distribution. They should be LESS useful as a general geometric
substrate for an algorithmic memory task.

If A4 ≪ A5: late layers are too task-specialised, only mid-depth helps.
If A4 ≈ A5: late layers also work, the claim is "frozen Gemma layers help"
not "valley specifically helps".

## Why both A3 AND A4 are needed

Either alone would be ambiguous:
- A3 alone: maybe early layers fail because they're "too raw", and late
  layers would work fine.
- A4 alone: maybe late layers fail because they're "too task-specialised",
  and early layers would work fine.

Together they bracket the valley from both sides. If both A3 and A4 fail
relative to A5, the valley specifically has the structure we claim.

## Predictions

- L20 (in distribution): A4 will likely match A5 (~0.000). 6 frozen
  transformer layers can fit a small distribution.
- L30+: A4 should be worse than A5 but probably better than A3, on the
  intuition that late-layer features are still rich (just oriented toward
  language modelling rather than algorithmic structure).
- L120: A4 likely closer to random than A5.

## Config (planned)

`configs/A4.yaml`:
```yaml
backbone:
  type: gemma
  start: 54
  end: 59
  model_dir: /home/ubuntu/models/gemma-4-31B
out_dir: results/A4/42
```

L54–L59 types: `(sliding, sliding, sliding, sliding, sliding, full)` — same
5+1 pattern, same internal structure. Last layer L59 is a global-attention
layer (the final layer in the network).

## Stats matcher

Same caveat as A3 — `data/gemma_stats.pt` is calibrated for L24 input. For
A4 the correct calibration target is L54 input. Two-stage strategy: smoke
with L24 stats, then recalibrate L54 stats and rerun for the final figure.

## Run plan

```
# After EXP-005 (A3) finishes or in parallel on a 2nd GPU
cp configs/A5.yaml configs/A4.yaml
# edit start: 54, end: 59
~/gemma4/bin/python -m src.train --config configs/A4.yaml --device cuda
```

ETA: ~2.5h on uncontended H100.

## Success criteria

- Run completes 50k steps without NaN.
- A4 vs A5 comparison shows L30+ degradation.

## Potential confound

L59 is the very last layer of Gemma 4 31B — it sits immediately before the
LM head. Its features may be even more entangled with the vocabulary
projection than typical "late layers" in smaller models. If A4 fails, it
could be because of this final-layer effect, not because of late-layer
generality. Alternative slicing: L48-53 (still late but not the very last
6) would isolate this confound.

## Artifacts (when run)

- `results/A4/42/metrics.json`
- `results/A4/42/checkpoint.pt`
- Live log: `/tmp/a4_42.log`

## Open questions

- L54-59 vs L48-53 — which is the cleaner "late" comparison?
- After A3+A4 land, should we run a *finer* depth sweep (L0-5, L12-17,
  L24-29, L36-41, L48-53, L54-59 — six points) for a depth-vs-length-gen
  curve in the paper figure?
