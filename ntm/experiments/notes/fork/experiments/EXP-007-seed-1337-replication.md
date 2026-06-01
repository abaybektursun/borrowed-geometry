# EXP-007 — Seed 1337 replication for A1 / A2 / A5

**Ablation**: existing A1, A2, A5 configs — second seed only.
**Status**: planned. A0 already has seeds 42 + 1337; this experiment fills in the missing 1337 runs for the load-bearing ablations.

## Hypothesis

Stage 1 v1 was specified as 4 ablations × 2 seeds = 8 runs. We have 5 of 8.
This experiment closes the gap so every ablation has n ≥ 2 and we can
report variance-aware results.

## Why this is non-negotiable for a paper

n = 1 is anecdotal. Any reviewer will reject "A5 L30 = 0.137 vs A0 L30 = 0.287"
without an error bar. Even one extra seed gives us a min/max range and lets
us check whether the ordering of ablations is stable. Without this we
cannot quote A5 ≫ A0/A1/A2 with any confidence.

## Run plan

Three seed-1337 launches, sequential or parallel depending on available GPU
memory. Each is identical to its seed-42 counterpart except `seed: 1337`
and `out_dir: results/{A1,A2,A5}/1337`.

Configs already exist:
- `configs/A1_s1337.yaml`
- `configs/A2_s1337.yaml`
- `configs/A5_s1337.yaml`

Launch order (priority):

1. **A5/1337** — most important; the headline result.
2. **A2/1337** — second most important; the "pretraining matters" control.
3. **A1/1337** — confirms the "capacity alone is not enough" control.

ETA: ~2.5h each on uncontended H100, ~6.5h total sequential. Could shave to
~3h with parallel A2+A5 if the second GPU lands.

## Success criteria

- All three runs complete 50k steps without NaN. (gamma clamp + fail-loud
  in place — should be safe.)
- For each ablation, seed-1337 final eval is within ~10% relative of
  seed-42. If it diverges much more than that, instability is real and we
  need a third seed or a stability fix before claiming any number.

## What to look for in results

- **A5/1337 length gen**: should reproduce A5/42 to within seed noise.
  Specifically L30 should be 0.10–0.18 (vs 42 = 0.137).
- **A2/1337 L30**: should be ~0.45–0.50 (essentially random, matching 42).
  If A2/1337 *doesn't* fail at L30+, the cleanest control comparison is
  shaky.
- **A1/1337 L20**: should be 0.40–0.50. If A1/1337 actually learns
  meaningfully (e.g. L20 < 0.20), the capacity-control argument needs
  rethinking.

## Artifacts (when run)

- `results/{A1,A2,A5}/1337/metrics.json`
- Live logs: `/tmp/a{1,2,5}_1337.log`

## Open questions

- Is one more seed (n = 2) enough, or should we go to n = 3 for the paper?
  Plan said "third seed only if v1 variance high". Decide after seeing
  seed 1337 spread.
- Should we lock the seed-1337 step-40k transient region for instrumentation
  to see whether it reproduces seed-independent? If yes, instrument
  per-tensor finite checks and per-module grad-norm history before
  launching A5/1337.
