# EXP-002 — A1 Identity backbone (capacity-matched control)

**Ablation**: A1
**Backbone**: `IdentityBackbone(use_layernorm=True)` — `nn.LayerNorm(5376)` then identity pass-through
**Trainable params**: 6,153,496 (matches A5 within 0.2%)
**Status**: done — seed 42 only (1 NaN, 1 stuck-near-random, 1 stable). Seed 1337 not yet run.
**Started**: 2026-04-13 (multiple attempts) → 2026-04-14 ~04:12 CDT (final v4)
**Completed**: 2026-04-14 ~05:30 CDT

## Hypothesis

Capacity-matched control to A5. If A1 (identity backbone, 6.14M trainable
heads) trains as well as A5 (frozen Gemma + same heads), then "frozen Gemma
helps" is JUST a capacity argument. If A1 fails to learn, the frozen Gemma
layers are doing real computational work.

## Config

`configs/A1.yaml` — same lr/batch/steps as A5; backbone `type: identity` with
`hidden_dim: 5376`. LayerNorm wraps the identity pass-through (added after
v1 NaN — see "Lessons").

## Results (final eval, step 49999)

| seed | L10    | L20    | L30    | L40    | L60    | L80    | L100   | L120   |
|------|--------|--------|--------|--------|--------|--------|--------|--------|
| 42   | 0.3729 | 0.4380 | 0.4690 | 0.4810 | 0.4900 | 0.4932 | 0.4972 | 0.4982 |
| 1337 | —      | —      | —      | —      | —      | —      | —      | —      |

**Sample efficiency**: never reached L20 < 0.25 in 50k steps.

## Length-generalization profile

A1 barely learns ANY length. L10 = 0.37 at end (vs A5's 0.0000). Bit-error
remains close to random for all eval lengths.

## Iteration history

- **v1** (lr=3e-4, no LN): trained for 6200 steps, then NaN. Loss was
  descending (0.49 → 0.37) before blow-up.
- **v2** (lr=1e-4, grad_clip=1.0, no LN): too tight, never made progress past
  L20 ≈ 0.42.
- **v3** (lr=1e-4, grad_clip=1.0, LayerNorm in IdentityBackbone): NaN'd at
  step 3200 — gamma clamp not yet in place.
- **v4** (lr=3e-4, grad_clip=10, LayerNorm + gamma clamp in NTM): completed
  50k. Slow learner — final L10 = 0.37.

## Lessons

- **Identity backbone is a stress-test for the trainable head pipeline.**
  Without backbone normalization, stats-matched inputs amplify through the
  unnormalized FiLMAdapter + NTM heads → gradient explosion.
- Adding LayerNorm to the IdentityBackbone fixed the NaN problem but did not
  make A1 a fast learner. The trainable heads alone, even with 6M params,
  cannot do what frozen Gemma layers do for the same task.
- This is a **strong positive signal for the hypothesis**: capacity is not
  the explanation. Frozen Gemma layers are doing computation that the
  trainable heads cannot replicate from scratch in 50k steps.
- LayerNorm contaminates the comparison slightly: A1 is not a *pure*
  identity baseline. Acknowledge in writeup.

## Artifacts

- `results/A1/42/metrics.json`, `results/A1/42/checkpoint.pt`
- Live train log: `/tmp/a1_42.log` on H100 box

## Open questions

- Is A1 *eventually* able to learn at higher step counts (e.g. 200k)? If it
  matches A5 at 200k, the hypothesis weakens to "A5 is more sample
  efficient", not "A5 generalises differently". Worth a longer run.
- Would A1 with a higher learning rate or different optimizer reach
  competitive performance? — out of scope for v1.
- Seed 1337 for variance. Highest priority next launch.
