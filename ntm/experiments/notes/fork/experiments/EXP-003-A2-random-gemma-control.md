# EXP-003 — A2 Random-init Gemma slice (pretraining control)

**Ablation**: A2
**Backbone**: `RandomSlice(start=24, end=29)` — same architecture as A5 but with weights freshly initialised at `std = config.initializer_range = 0.02`. Frozen.
**Trainable params**: 6,142,744 (matches A5 within 0.001%)
**Status**: done — seed 42 (v2 successful after gamma-clamp fix). Seed 1337 not yet run.
**Started**: 2026-04-14 ~02:58 CDT (v1 launched parallel to A5 v1)
**Completed**: 2026-04-14 ~07:43 CDT (v2 50k complete)

## Hypothesis

A2 is THE cleanest controlled comparison to A5. Identical capacity, identical
6-layer transformer architecture, identical training. The ONLY difference
is whether the backbone weights came from pretraining or random init.

If A2 ≈ A5: pretraining doesn't matter, the architecture alone is sufficient.
If A2 ≪ A5 on length generalization: pretrained mid-depth geometry is the
load-bearing thing. Random transformer layers don't substitute.

## Config

`configs/A2.yaml` — same as A5 except `backbone.type: random_gemma`. Same
seed control, same lr/batch/steps. Frozen backbone after init.

## Results (final eval, step 49999)

| seed | L10    | L20    | L30    | L40    | L60    | L80    | L100   | L120   |
|------|--------|--------|--------|--------|--------|--------|--------|--------|
| 42   | 0.0000 | 0.0001 | 0.4809 | 0.4733 | 0.4541 | 0.5019 | 0.4980 | 0.4971 |
| 1337 | —      | —      | —      | —      | —      | —      | —      | —      |

**Sample efficiency**: first eval where L20 < 0.25 was step 12000.

## Length-generalization profile

The result is striking and unambiguous:

- **L10–L20 (in distribution)**: bit-error → 0.0001. A2 PERFECTLY memorises
  the training-length copy task. Identical to A5 in this regime.
- **L30+ (out of distribution)**: bit-error 0.45–0.50. *Completely* fails to
  generalise to even one length step beyond the training range.

This is the cleanest binary outcome in the project. A2 has the same
architecture, same capacity, same training, same task — and it cannot do
length generalisation while A5 can. The only difference is pretraining.

## Lessons

- **Random transformer layers are not neutral noise.** They actively
  eliminate the length-gen capability that pretraining provides. A2 didn't
  do *worse than* a no-backbone baseline on L20; it matched A5 in the
  training range. But on L30+ it falls off a cliff.
- **The L30 cliff is the smoking gun.** A2 L30 = 0.481 vs A5 L30 = 0.137
  (3.5× advantage). Same 6-layer Gemma 4 31B architecture. Only the
  pretrained weights differ.
- v1 NaN'd at step ~17k (same gamma-clamp root cause as A5). v2 with the
  clamp survived 50k cleanly. The gamma clamp is a project-wide fix, not
  A5-specific.
- A2 perfectly memorising L1-20 (L20 = 0.0001) is genuinely surprising —
  random Gemma layers are still expressive enough to fit the training
  distribution exactly. The "useful pretrained geometry" claim is therefore
  precisely about generalisation, not in-distribution learnability.

## Artifacts

- `results/A2/42/metrics.json`, `results/A2/42/checkpoint.pt`
- Live train log: `/tmp/a2_42.log` on H100 box
- Initial v1 metrics file backup: `results/A2/42/metrics.json.live`

## Open questions

- Would A2 with longer training (200k) eventually develop length-gen? If yes,
  hypothesis becomes "pretraining gives a head start" not "pretraining is
  necessary for OOD". Worth a deferred long run.
- Does the choice of initialization scale (`std=0.02`) matter? Could a
  different init (orthogonal? scaled by depth? Xavier?) give random layers
  a better generalisation tail? — out of scope for v1.
- Seed 1337 for variance. **Highest priority next launch alongside A5/1337.**
