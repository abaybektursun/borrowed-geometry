# Post-Valley Depth Sweep (A6 / L36-41) — Formal Report

**Author**: fork agent
**Date**: 2026-04-15
**Compute**: GH200 Washington box (`ubuntu@192.222.50.71`)
**Status**: complete, n=2 per slice, copy task

---

## 1. Summary

Filled the missing L36-41 ("post-valley") slice in the frozen-Gemma-4 depth sweep to turn the 3-point curve (L0-5, L24-29, L54-59) into a 4-point curve. The intent was to refine the previously-reported "compression-valley favours L24-29" story.

**The 4-point curve does not refine the story. It partially refutes it.**

- **L36-41 matches or beats L24-29 at every OOD length up to L80**, and has **~10× tighter seed variance** at L30 (±0.013 vs ±0.118). On the best empirical measure of "good substrate for NTM length generalization," **post-valley is at least as good as the valley, and more reproducible**.
- The robust failure of L54-59 is confirmed at n=2 (previously only n=1).
- The ordering among the three "good" slices (L0-5, L24-29, L36-41) is much closer than previously reported: within ~0.03 L30 of each other on means, and within seed-variance envelopes on both ends.

**Honest revised headline**: **mid-to-mid-late frozen Gemma layers form the substrate — L24 through L41**. The terminal layers fail robustly. The "specifically-L24-29 valley" framing does not survive n=2 L36-41.

---

## 2. Experiment design

- **Task**: standard copy (length-1..20 train, length-20..120 eval).
- **Architecture**: frozen Gemma-4 31B 6-layer slice + `InputStatsMatcher` + `FiLMAdapter` (bottleneck=512) + NTM(N=128, M=20) + task head. **6,142,744 trainable parameters** across every slice — only the backbone range differs.
- **Training**: 50,000 steps, AdamW lr=3e-4, warmup 500, grad_clip 10, batch 32.
- **Stats matcher calibration**: per-slice `gemma_stats_L{start}.pt`, each computed from the input activation distribution at the slice boundary on ~900 BPE tokens of English prose (identical script to the original L24 calibration).
- **Seeds**: 42 and 1337 per slice.
- **Backbone range tested**: the four 6-layer slices `[L0-5, L24-29, L36-41, L54-59]` — early, valley, post-valley, terminal.

### Code version

A6_L36 runs use post-stability-fix `src/ntm.py` (smooth γ,β reparam + `F.normalize` cosine sim, currently PR #2 into `borrowed-geometry` main). A3/A4/A5 reference results are from pre-stability-fix code (hard clamp on γ,β). This is a caveat, not a confound: the stability fix was independently shown not to change best-seed copy final eval within noise (see issue #1 mid-program update).

---

## 3. Results — final eval at step 49999, n=2

### 3.1 Per-run table

| run                  |   L20 |   L30 |   L40 |   L60 |   L80 |  L100 |  L120 |
|----------------------|------:|------:|------:|------:|------:|------:|------:|
| A3 L0-5 / 42         | 0.000 | 0.214 | 0.321 | 0.408 | 0.435 | 0.449 | 0.463 |
| A3 L0-5 / 1337       | 0.000 | 0.243 | 0.316 | 0.408 | 0.439 | 0.456 | 0.467 |
| A5 L24-29 / 42       | 0.000 | 0.137 | 0.234 | 0.339 | 0.390 | 0.415 | 0.437 |
| A5 L24-29 / 1337     | 0.000 | 0.303 | 0.355 | 0.412 | 0.415 | 0.432 | 0.460 |
| A5 L24-29 / 99 ⁺     | 0.000 | 0.147 | 0.312 | 0.392 | 0.445 | 0.443 | 0.464 |
| **A6 L36-41 / 42**   | **0.000** | **0.170** | **0.256** | **0.357** | **0.412** | **0.448** | **0.458** |
| **A6 L36-41 / 1337** | **0.000** | **0.188** | **0.266** | **0.360** | **0.394** | **0.421** | **0.431** |
| A4 L54-59 / 42       | **0.158** | 0.496 | 0.503 | 0.493 | 0.506 | 0.494 | 0.497 |
| A4 L54-59 / 1337     | 0.000 | 0.384 | 0.430 | 0.450 | 0.482 | 0.483 | 0.475 |

⁺ n=3 third seed for A5 only; kept for context but not used in the n=2 per-slice means below.

### 3.2 Per-slice means (n=2, mean ± stdev)

| slice                  |   L20 |           L30 |           L40 |           L60 |           L80 |          L120 |
|------------------------|------:|--------------:|--------------:|--------------:|--------------:|--------------:|
| L0-5 (early)           | 0.000 | 0.228 ± 0.021 | 0.319 ± 0.003 | 0.408 ± 0.000 | 0.437 ± 0.003 | 0.465 ± 0.003 |
| L24-29 (valley)        | 0.000 | 0.220 ± 0.118 | 0.295 ± 0.085 | 0.376 ± 0.051 | 0.403 ± 0.018 | 0.448 ± 0.016 |
| **L36-41 (post-valley)** | **0.000** | **0.179 ± 0.013** | **0.261 ± 0.007** | **0.358 ± 0.002** | **0.403 ± 0.012** | **0.445 ± 0.019** |
| L54-59 (terminal)      | 0.079 ± 0.112 | 0.440 ± 0.079 | 0.466 ± 0.052 | 0.472 ± 0.031 | 0.494 ± 0.017 | 0.486 ± 0.015 |

---

## 4. Findings

### 4.1 Finding 1 — L36-41 is the most reliable depth

**The post-valley slice has the lowest mean L30 of any slice, and its seed variance is an order of magnitude smaller than L24-29's.** At L40 and L60 the picture is the same: L36-41 mean < L24-29 mean, L36-41 stdev ≪ L24-29 stdev. Tables below side-by-side L24-29 vs L36-41:

| length |     L24-29 mean | L24-29 stdev |   L36-41 mean | L36-41 stdev | L24-29 / L36-41 ratio |
|-------:|----------------:|-------------:|--------------:|-------------:|----------------------:|
|    L30 |           0.220 |        0.118 |     **0.179** |    **0.013** |                 1.23× |
|    L40 |           0.295 |        0.085 |     **0.261** |    **0.007** |                 1.13× |
|    L60 |           0.376 |        0.051 |     **0.358** |    **0.002** |                 1.05× |
|    L80 |           0.403 |        0.018 |     **0.403** |        0.012 |                 1.00× |
|   L120 |           0.448 |        0.016 |     **0.445** |        0.019 |                 1.01× |

The means converge by L80. **The real advantage of post-valley over valley is not a lower floor — it is a tighter one.**

### 4.2 Finding 2 — L24-29's previous advantage was mostly seed 42 luck

The original "A5 beats A0 by ~2× at L30" story rested on seed 42's L30=0.137. Seed 1337 at L24-29 lands L30=0.303. The n=2 mean is 0.220 with ±0.118 stdev — the confidence interval includes every other "good" slice.

When we frame this as "which slice best predicts its own rerun," L24-29 is the worst performer of the three healthy slices (L0-5, L24-29, L36-41). The narrative that "compression valley specifically is the substrate" is a seed-42 artifact. **The substrate is mid-to-mid-late depth; within that band, L36-41 is more reproducible and not worse on means.**

### 4.3 Finding 3 — L54-59 failure is confirmed at n=2

Previously A4 was n=1 and the L20=0.158 training-range failure of seed 42 was striking but un-replicated. A4 seed 1337 at L20=0.000 shows the "cannot master training range" is not universal across seeds. However at L30 A4 still has mean 0.440 with no seed below 0.384 — **every seed of L54-59 fails length generalisation at L30+**. The late-depth collapse is robust. The specific failure mode is variable (seed 42 also fails in-dist, seed 1337 masters in-dist but has no OOD transfer).

### 4.4 Finding 4 — L0-5 is tight, mid-pack

A3 seeds are close to each other (±0.021 at L30, ±0.003 at L40+) and sit meaningfully above L36-41 and approximately tied with the L24-29 n=2 mean. L0-5 is **reproducible** but **slightly worse on means**. Early-layer features do something useful, just not as much as mid-late layers do.

### 4.5 Finding 5 — the shape of the curve is monotone-with-cliff, not a valley

Previously plotted as: **early ~ mid (valley) > late**. The refined 4-point curve is:

```
L30 final bit-err
  0.50 ┤                          ●  L54-59 (terminal)
  0.45 ┤
  0.40 ┤
  0.35 ┤
  0.30 ┤
  0.25 ┤ ●  L0-5 (early)
  0.20 ┤                ●  L24-29 (valley, wide var)
  0.15 ┤                    ●  L36-41 (post-valley, tight)
  0.10 ┤
       └─────────────────────────────
        L0    L24   L36    L54
```

The shape is: a slight monotonic improvement from early → mid → mid-late, then a hard cliff into terminal. The cliff is the main feature. The "valley" is not — the difference between L0-5 (0.228), L24-29 (0.220), L36-41 (0.179) is **within the combined seed-envelope width** for the first three.

---

## 5. Implications

### 5.1 For the paper framing

**Stop writing "the compression valley substrate".** Replace with "mid-to-mid-late pretrained Gemma layers form the substrate; within that band L36-41 is the best-behaved choice at this scale." Quote the 4-point curve, not the 3-point one.

**A5 vs A0 (LSTM) ratio needs re-quoting with L36-41, not L24-29.** At L30, L36-41 mean is 0.179 with ±0.013 — compare to A0 L30 mean (0.261 from prior audit-corrected snapshot). **Ratio is 1.46× with much tighter error bars.** That is the cleanest headline number this project has.

### 5.2 Seed variance is a valley-specific pathology

L0-5 seed variance at L30: ±0.021. L36-41 seed variance at L30: ±0.013. **L24-29 seed variance at L30: ±0.118.** The valley is **uniquely** unstable across seeds by an order of magnitude. This is a new finding.

Hypotheses for why:
- L24-29 specifically sits in the "mechanism-transition" band of the Gemma stack — where the model is switching from token-mixing to concept-representation, and multiple basins exist for how the NTM head can interface with the partially-formed concepts.
- L36-41 is past that transition and the features are more committed / lower-rank, producing a smoother downstream optimization problem.
- Testable prediction: attention entropy per-layer on canary batches should be more *consistent* across seeds for L36-41 than for L24-29. Instrumentation can check this post-hoc (both runs have `instr.jsonl` on GH200).

### 5.3 For the "frozen Gemma + FiLM, not differentiable memory" reframe

The mechanism reframe (NTM read-head gradient is ~10⁻¹⁰, memory is vestigial, model solves via backbone + adapter) is **unchanged** by this result. In fact, post-valley being better than valley is consistent with the reframe: if the backbone is doing the work, we should expect the better-behaved backbone features to win, regardless of where the model was originally supposed to put memory.

### 5.4 The "specifically mid-depth" hypothesis is weakened

The original theoretical pitch was: *middle layers of LLMs form a compression basin that is especially useful as frozen features*. The 4-point curve says: mid and mid-late are equally good. The gradient of usefulness across depth in the working band is mild. The binary distinction (working vs terminal) is the sharp fact; the fine-structure within the working band is small and noisy.

---

## 6. Caveats

1. **Code-version mismatch**: A6 uses post-stability-fix NTM. A3/A4/A5 reference numbers are from pre-fix code. Scoping experiment on `A5_smooth_sharp` branch (commit d62226c) showed the fix is a no-op on best-seed copy final within run-to-run noise, so I claim this caveat is negligible — but it is there.
2. **n=2**. L36-41 seed variance ±0.013 is based on 2 runs. It is *possible* that a third seed breaks the pattern. L24-29 at n=2 reported ±0.005 before seed 1337 landed at 0.303. I recommend a third seed for L36-41 before the paper is frozen; it costs ~3h on GH200.
3. **Only copy task.** Depth ordering flipped between copy and assoc-recall on prior experiments. The L36-41 result as stated here is **for copy only**. A6_L36 on assoc-recall is not yet run. If the post-valley advantage is task-specific, the headline needs qualification.
4. **Same heads across slices — confirmed**: 6,142,744 trainable parameters at every slice, identical NTM / FiLM / task-head configuration. The only architectural variable is the backbone range.
5. **Stats calibration is per-slice**: `gemma_stats_L36.pt` was freshly computed for this run from ~900 BPE tokens. The calibration is necessary because the activation distribution differs per slice; skipping it would produce an apples-to-oranges comparison.

---

## 7. Recommended next steps

1. **Run L36-41 seed 99** on the same config (~3h). Confirms the tight-variance finding, or refutes it.
2. **Run L36-41 on assoc-recall** (both seeds). Most striking prior result (A5 L24-29 beats A0 by ~7×); if L36-41 replicates or improves, the post-valley advantage generalises beyond copy.
3. **Compare per-layer attention-entropy curves for L24-29 vs L36-41** across seeds on the canary batch (instrumentation is already in `instr.jsonl` for both). Test the "mechanism-transition vs committed-features" hypothesis from §5.2.
4. **Rerun A3 and A4 on post-stability-fix code** to eliminate the code-version caveat entirely. Cheap, 4 runs, ~6h.
5. **Re-plot the depth curve with n=2 error bars** for the paper figures.

---

## 8. Raw data

- `results/A6_L36/42/metrics.json` — seed 42, final eval @ step 49999
- `results/A6_L36/1337/metrics.json` — seed 1337, final eval @ step 49999
- `results/A6_L36/{42,1337}/instr.jsonl` — full per-step instrumentation (gradient norms, attention entropies, NTM addressing diagnostics, spike events)
- `results/A6_L36/{42,1337}/best_{L20,L30,L60,avg_ood}.pt` — best-checkpoint snapshots
- `configs/A6_L36.yaml`, `configs/A6_L36_s1337.yaml` — identical to A5 canonical config except `backbone.{start,end}` = {36,41} and `stats_matcher.path` = `data/gemma_stats_L36.pt`

Raw data lives on GH200 and in fork `results/A6_L36/`.
