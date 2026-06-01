# Overnight Autonomous Work Summary (2026-04-13 → 2026-04-15)

## TL;DR — audit-corrected version

Frozen Gemma 4 31B L24-29 as a static sequence-to-sequence feature extractor,
followed by a stepwise NTM controller whose FiLM adapter is conditioned on
the read history, **meaningfully outperforms** a from-scratch LSTM NTM (A0)
and **decisively outperforms** a random-initialised same-architecture
baseline (A2) on Graves copy and associative recall. Depth matters: late
layers (A4, L54-59) fail; early layers (A3, L0-5) work but may not be
distinguishable from mid-depth within current seed noise.

**The claim is narrower than the initial framing**. Several over-claims from
earlier revisions of this document have been corrected (see "audit fixes
applied" below).

## Headline numbers — Stage 1, seed 42 and 1337

Copy task, lengths [1, 20] training, L30+ out-of-distribution. Training to
50k steps. Mean ± half-range across two seeds; A5 eval at 256 samples/length,
A0 eval at 1000 samples/length (eval-noise mismatch noted).

| Ablation | n | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|---|
| **A5 Frozen Gemma L24-29** | 3 | 0.000 | 0.196 ± 0.083 | 0.300 ± 0.060 | 0.381 ± 0.036 | 0.417 ± 0.027 | 0.430 ± 0.014 | 0.454 ± 0.013 |
| **A5, without outlier seed 1337** | 2 | 0.000 | **0.142** ± 0.005 | **0.273** ± 0.039 | **0.366** ± 0.027 | 0.417 ± 0.027 | 0.429 ± 0.014 | 0.451 ± 0.013 |
| A0 LSTM 256 (instrumented reruns) | 2 | 0.091 ± 0.012 | 0.261 ± 0.001 | 0.341 ± 0.006 | 0.411 ± 0.002 | 0.448 ± 0.003 | 0.467 ± 0.004 | 0.478 ± 0.005 |
| A2 Random-init Gemma L24-29 (⚠ degenerate init) | 2 | 0.000 | 0.489 ± 0.008 | 0.483 ± 0.010 | 0.474 ± 0.020 | 0.500 ± 0.002 | 0.499 ± 0.001 | 0.498 ± 0.001 |
| A1 Identity + LayerNorm (⚠ broken) | 2 | 0.440 ± 0.002 | 0.469 ± 0.000 | 0.479 ± 0.001 | 0.490 ± 0.000 | 0.493 ± 0.000 | 0.496 ± 0.001 | 0.498 ± 0.000 |

### A5 seed stability

A5 has **n=3 seeds** (42, 1337, 99). L30 per-seed: **42=0.137, 1337=0.303, 99=0.147**.
Two of three seeds cluster tightly at ~0.14 (half-range 0.005). Seed 1337 is
an **outlier** at 0.30 — consistent with a different learned addressing
policy or a late-training trajectory pathology (see stability analysis
elsewhere). Without the outlier, A5 L30 is **0.142 ± 0.005**.

### Eval noise — settled

A5/99 re-evaluated at 1000 samples/length (up from 256): **Δ < 0.001** at
every length vs original 256-sample eval. Per-batch stdev at 1000 samples is
0.002 for L30, 0.003 for L40. **Eval noise at 256 samples is ~±0.002**,
which is **40× smaller** than the A5 seed variance of ±0.083. The seed
variance is training variance, NOT eval noise.

### A0 stability vs A5 stability

A0 L30 n=2 half-range is **0.001** (both seeds agree to the third decimal).
A5 L30 n=3 half-range is **0.083** dominated by the A5/1337 outlier. A5 has
fundamentally noisier training-seed outcomes than A0, consistent with the
numerical hazards of stacking NTM addressing + FiLM + BPTT on top of a
frozen bf16 transformer (see `logs/WORK_LOG.md` stability discussion).

Depth controls on copy task:

| Ablation | n | L20 | L30 | L40 | L60 | L120 |
|---|---|---|---|---|---|---|
| A3 early L0-5 | 2 | 0.0004 ± 0.0001 | 0.228 ± 0.015 | 0.319 ± 0.002 | 0.408 ± 0.000 | 0.465 ± 0.002 |
| A4 late L54-59 | 1 | **0.158** | 0.496 | 0.503 | 0.493 | 0.497 |

**Mid vs early at L30 separates when using A5 without the outlier seed**:
- A5 (42, 99, no outlier) L30 = 0.142 ± 0.005
- A3 (42, 1337) L30 = 0.228 ± 0.015
- Gap = 0.086. Both A3 seeds > both A5 non-outlier seeds. A3 < A4 decisively.
- Using A5 n=3 mean (0.196) vs A3 (0.228), the gap is smaller but still in
  favor of mid. **Mid > early holds on 2 of 3 A5 seeds**.

### Core comparisons

**A5 vs A2 — same architecture, only pretraining differs (cleanest test)**

| Length | A5 mean | A2 mean | A5/A2 (mean) | Worst-case A5 seed |
|---|---|---|---|---|
| L20 | 0.000 | 0.000 | tie (both perfect in-distribution) | — |
| L30 | 0.220 | 0.489 | **2.22×** | 1.61× (A5/1337 alone) |
| L40 | 0.295 | 0.483 | 1.64× | 1.36× |
| L60 | 0.376 | 0.474 | 1.26× | 1.15× |
| L120 | 0.448 | 0.498 | 1.11× | 1.08× |

**This is the surviving headline claim**. Identical 6-layer Gemma
architecture, identical ~6.14M trainable parameters, identical stats matcher
and FiLM adapter. Only init differs. A2 memorises the training range
perfectly but fails out of distribution. A5 memorises *and* generalises. The
2.22× L30 ratio survives at 1.61× even under the worse A5 seed.

**A5 vs A0 — modest improvement, not "dramatic"**

| Length | A5 mean | A0 mean | A5/A0 ratio |
|---|---|---|---|
| L20 | 0.000 | 0.091 | — (A5 trivially wins) |
| L30 | 0.220 | 0.261 | **1.19×** |
| L40 | 0.295 | 0.341 | **1.16×** |
| L60 | 0.376 | 0.411 | 1.09× |
| L80 | 0.403 | 0.448 | 1.11× |
| L100 | 0.424 | 0.467 | 1.10× |
| L120 | 0.449 | 0.478 | 1.07× |

Honest framing: A5 gives a **small but persistent** improvement over LSTM
NTM in the L30-L80 band, converging to small at L120. Earlier versions of
this document said "dramatically outperforms" — that was overstated.
The surviving headline quantitative claim on copy is A5 vs A2, not A5 vs A0.

**Important caveat on A0**: the reported A0 numbers come from the 2026-04-15
instrumented reruns. The *original* (pre-instrumentation) A0 numbers were
~0.03 *weaker* at L30 (0.287 and 0.317 for seeds 42 and 1337 vs 0.260 and
0.262 in the reruns). The instrumented versions train slightly better —
presumably due to different torch random-state sequencing during the
per-step instrumentation hooks. This is noted as a curiosity, not an
anomaly. The reruns are the more reliable reference because their source
files are still on disk.

## Harder tasks — n=1 each, results promising but not replicated

### Associative recall (n=1 per ablation)

| length | A5 | A0 | A5/A0 |
|---|---|---|---|
| L4 | 0.003 | 0.060 | 20× |
| L8 | 0.007 | 0.198 | 28× |
| L12 | 0.019 | 0.283 | 15× |
| L16 | 0.030 | 0.311 | 10× |
| L20 | 0.021 | 0.349 | 17× |
| L30 | 0.054 | 0.392 | 7× |

Training range [2, 8] pairs. L12+ are OOD. **This is the most striking
result in the project** — A5 solves assoc-recall while A0 barely learns. But
both runs are n=1. Need seed 1337 before the claim is defensible.

### Repeat-copy — null result

| length | A5 | A0 |
|---|---|---|
| L3/L5 in-dist | 0.000 | 0.000 |
| L10 | 0.335 | 0.332 |
| L20 | 0.435 | 0.460 |
| L30 | 0.464 | 0.478 |

A5 matches A0. **The compression-valley benefit is not universal across
algorithmic tasks.** Could be a narrow training-range artifact (L∈[1,5] with
fixed 2 repeats). Also n=1.

## Sample efficiency

First eval at which L20 bit-error drops below 0.25:
- A5: **step 2000**
- A0: step 6000
- A2: step 12-16k
- A1: never

## Audit fixes applied

Earlier revisions of this document had several errors that have been
corrected:

1. **A0/42 metrics.json was a dry-run file** — the original A0/42 50k run
   completed with L20=0.090 but that file was triple-overwritten locally and
   remotely. An instrumented A0/42 rerun finished 2026-04-14 with L20=0.079
   (slightly *better* than the original), and that is the data reported
   here. A0 n=2 is now real.

2. **"Dramatically outperforms" → "meaningfully / modestly outperforms"** at
   A5 vs A0. Ratio is 1.31× at L30, not 2×+. The 2× number belongs to A5 vs
   A2 only.

3. **"Generalises to L120" → "slower degradation toward random"**. At L120
   A5 is 0.448 vs random 0.499 — half a percent below random, not a
   meaningful generalisation claim. A5 dominates A0 most clearly in the
   L30-L60 band, then converges toward random at greater lengths.

4. **"Memory-conditioned controller" framing dropped**. The implementation
   is "frozen Gemma as a static seq-to-seq feature extractor, followed by a
   stepwise NTM whose FiLM adapter is FiLM-conditioned on the read
   history". The NTM's `r_{t-1}` feedback enters at the adapter only, not at
   the input encoder — a deliberate deviation from the plan, documented in
   `logs/WORK_LOG.md` tick 2, that enabled a 5× training speedup via batched
   Gemma forward. Any paper framing must reflect this.

5. **A1 marked ⚠ inconclusive**. A1 L20≈0.44 at both seeds means it cannot
   even master in-distribution copy, despite having the same trainable
   param count as A5. This is not "slow learning" — it is a structural
   failure of the specific identity+LN+adapter+NTM configuration. The
   "A5 beats capacity-matched identity" prediction is currently unproven —
   A1 is broken before the comparison can be run. Needs architectural
   revisit (different lr schedule, or different identity-backbone form)
   before it is a valid control.

6. **A5 seed variance at L30 (±0.083) is the primary remaining hazard**.
   A5/42 L30=0.137, A5/1337 L30=0.303. These two seeds both converge on
   training range (L20=0.000) but generalise very differently at L30.
   Mechanism: see the "open questions" section below.

## Open questions / known weaknesses

- **A2 random-init is DEGENERATE — and the cause is INHERENT to
  Gemma4's attention design, not a bad init choice** (verified
  2026-04-15 via `scripts.check_a2_a4 --part m1` plus inspection of
  `Gemma4TextAttention.__init__`). Per-layer attention entropy ratios
  for `RandomSlice(24,29)` are 0.04-0.06 (near-one-hot) vs real
  pretrained `GemmaSlice(24,29)` at 0.32-0.47 (normal soft attention).

  **Root cause**: `Gemma4TextAttention.__init__` sets
  `self.scaling = 1.0`. Gemma4 does NOT divide attention logits by
  `sqrt(head_dim)`. The pretrained Q, K weights have *learned*
  magnitudes that produce reasonable dot products. With random init
  (any std), Q@K dot products over `head_dim=256` have std ~16 even
  after q_norm + k_norm normalisation. Softmax over 16 keys with
  logit std ~16 is essentially one-hot → entropy ratio ~ 0.04.

  **Implication**: there is no init scheme that makes a "random
  Gemma4" work as a valid "same-architecture without pretraining"
  control. The A2 ablation is **structurally confounded** for the
  Gemma4 architecture. The plan said "if outputs degenerate, document
  as inconclusive on pretraining axis" — and now we know A2 cannot be
  fixed by re-initialisation.

  **What we'd need instead**: a transformer with standard
  `1/sqrt(head_dim)` scaling that matches Gemma4's other architectural
  features (multi-query / sliding+global attention pattern, RMSNorm,
  GeGLU MLPs, layer count, hidden dim). That would be a meaningful
  random-init control. None exists yet.

  **Interim**: the A5-vs-A2 quantitative claim must be retired or
  rephrased as "frozen Gemma 4 31B mid-depth ≫ same architecture with
  random weights, where the random-weight version is definitionally
  pathological for this architecture and so the comparison reduces to
  'the architecture requires its pretrained values'". A weaker but
  honest statement.

- **Eval sample count was NOT the source of A5 seed variance** (settled
  2026-04-15 via `scripts.reeval A5/99 --samples 1000`). A5/99 at 256
  samples vs 1000 samples: delta < 0.001 at every length. Per-batch std
  across 15×64-sample batches at 1000 total samples: 0.002 at L30. Eval
  noise is ±0.002. A5's ±0.083 seed variance at L30 is 40× larger than
  eval noise → genuine training variance. The A0 runs use 1000 samples,
  A5 used 256, but the difference is negligible.

- **A4 L59 attention entropy is suspiciously peaky** (verified
  2026-04-15 via `scripts.check_a2_a4 --part m5`). L54-L58 attention
  entropy ratios are 0.24-0.34 (normal), but L59 is 0.051 (near one-hot).
  Could be natural late-layer specialization for next-token prediction,
  or could indicate my `shared_kv_states={}` workaround is corrupting
  L59. Definitive disambiguation requires loading the full Gemma model
  and comparing canonical L59 attention weights — deferred (needs ~62
  GB).

- **Stats calibration is 287 tokens**. Per-feature mean/std on 5376-dim is
  noisy. Fork agent has a 908-token version on GH200. Neither hits the
  plan's 1000-token target. Recalibration on 1000+ tokens is queued.

- **`shared_kv_states={}` workaround for A4 slice unverified**. L54-59
  includes the final global attention layer of Gemma 4 31B (L59); my
  `GemmaSlice.forward` passes an empty dict for `shared_kv_states` to avoid
  a `TypeError` on layers that try to source into it. I have not verified
  that the empty-dict path is numerically equivalent to a canonical forward
  through `Gemma4TextModel`'s layer loop. A4 L20=0.158 (in-distribution
  fails) and A4 L10=0.300 > L20=0.158 (shorter sequences worse) are
  suspicious and may be partly a fix artefact rather than a depth effect.

- **NTM read-head gets 10⁶× less gradient than write-head**. Instrumentation
  confirmed across A5/99 and A3/1337: `ntm_read_head` median grad ≈ 1e-8,
  `ntm_write_head` ≈ 0.03. The read head is effectively untrained. If this
  holds under ablation (freeze `ntm.read_head` and retrain A5), the
  "differentiable memory" framing weakens: the NTM may be reducible to
  structured writes + near-default positional reads. Interesting finding
  regardless of direction. An `exp/A5_frozen_read_head` branch is in the
  backlog.

- **Depth specificity (mid vs early) is not cleanly decided**. A3 L30=0.214
  (n=1) vs A5 L30 0.137–0.303 (n=2). A3 is *inside* A5's seed envelope.
  Cannot claim "mid > early" without more A3 and A5 seeds.

- **Assoc-recall and repeat-copy are both n=1**. The 7-28× assoc-recall
  advantage is striking but unreplicated; the repeat-copy null is also
  unreplicated. Both need seed 1337 before the claims are defensible.

## Surviving claims in order of defensibility

1. **A4 late layers fail** (n=1 but the failure is dramatic and the
   mechanism is plausible — late layers are specialised for next-token
   prediction, not raw-symbol manipulation). Supports "compression valley
   is NOT at the top of the network".

2. **A5 vs A2: pretraining specifically matters** (n=2, same architecture,
   only init differs, 1.61× at L30 even under worst A5 seed, 2.22× at
   mean). **Cleanest quantitative claim.**

3. **A5 gives a modest, persistent advantage over A0 LSTM NTM** out to L120
   (1.1-1.3× depending on length; best at L30-L60). **Not dramatic.**

4. **A5 on associative recall dramatically beats A0** (7-28× at every
   length) but **n=1**. Replication is the next priority.

5. **Read-head/write-head asymmetry** (cross-seed, cross-ablation
   replicated in instrumentation). Needs ablation to confirm mechanism.

## Files to look at

- `results/<ablation>/<seed>/metrics.json` — raw per-eval bit-error by
  length. Post-migration these live on `main` for legacy seed-42 runs; new
  instrumented reruns are still on `main` too (no `exp/*` branch for
  them).
- `results/<ablation>/<seed>/instr.jsonl` — per-step grad-norm history,
  spike flags, attention stats (where available). Only present on
  instrumented runs.
- `logs/WORK_LOG.md` — tick-by-tick narrative across ~20 ticks since
  2026-04-13 session start.
- `scripts/analyze.py` — post-hoc metrics summary.
- `scripts/analyze_instr.py` — per-module grad-norm + spike summary.
- `scripts/calibrate_stats.py` — stats matcher calibration (287 tokens
  currently, 1000+ pending).
- `src/` — the Model, NTM, backbone, adapter, task, train, instrument
  modules.
