# MERCATOR journal — continued (2026-08-15)

Continues `2026-08-14_mercator_journal.md`. Append-only; nothing backfilled.

## M-B1, fourth launch (`results/mercator_b1e`)

`b1d` was **SIGKILLed at exit=137** by its own 5-hour budget, after completing the 24-checkpoint
stream — including **one transport retry that worked**, which is the guard added as M-D14 doing
its job — and all 18 down_proj cells. It died partway through gate_proj.

**Measured rate on the wide types: ~6 minutes per cell.** That is memory bandwidth, not arithmetic:
each Lanczos matvec streams the whole 2.1 GB Gram, so the cost is (number of matvecs) x (matrix
size). Two knobs follow, and neither is a silent tune — both are named constants gated by the
existing dense-equivalence test:

- **Krylov basis width** 2k+8 rather than 4k+1: a wide basis costs a full pass over the matrix per
  restart vector.
- **Convergence tolerance 1e-9** rather than machine precision: every statistic in this program
  consumes a SUBSPACE, and an eigenvector good to 1e-9 and one good to 1e-15 give the same one.

Relaunched with all seven types in one pass and a **480-minute** budget, sized from the measured
rate rather than from an estimate: ~2 h of stream plus ~2 h of wide-type eigen-work plus the cheap
types. Streaming once matters — three partitioned runs would re-stream ~300 GB each time.

### down_proj is complete and consistent across three independent runs

The avoidance ratio and leverage concentration reproduced across `b1`, `b1d` and their partial
predecessors: ratio falls from ~0.21 in the middle layers to **0.0475 at L17**, with core/haar
leverage_max rising to **28.95**. Recorded as a stable measurement; the complete run supersedes it
for the artifact of record.

### Defect ledger

- **M-D15.** M-B1's budget was set from an estimate rather than a measured rate, twice. The second
  time the measurement existed (~6 min/cell from `b1d`) and the fix was to size the budget from it.
  Blast radius: wall-clock only; per-cell banks are durable and the stream is the only repeated
  cost.

## M-E3 (queue E3 + 7c) — KV-cache quantization (`results/mercator_e3`)

Perplexity with the cache quantized in place, 12 windows per context, 13 of 256 cache dimensions
held at fp16, protected-dimension overlap between the two routing rules **0.271** (so the arms are
genuinely different experiments — the gate for that passed).

| context | uniform 4-bit | routed sink-image | routed top-magnitude | fp16 | sink − incumbent |
|---|---|---|---|---|---|
| 128 | 42.816 | 84.678 | 80.918 | 39.190 | **+3.759** |
| 256 | 30.256 | 55.971 | 58.872 | 28.385 | **−2.901** |
| 512 | 27.713 | 50.081 | 51.235 | 26.081 | **−1.155** |

### The arm's named contrast: mixed, 2 of 3 to the sink image

The incumbent this arm names is `routed_top_magnitude` — the standard KV-quant move — and the two
routed arms are exactly matched: same 13 protected dimensions' worth of budget, same 3-bit bulk,
differing ONLY in which dimensions are protected. Sink-image routing wins at contexts 256 and 512
and loses at 128. **The frozen gate required it at every context and FAILED.** Recorded as a
NOT-GRADUATED contrast, not as a two-thirds win.

### A DESIGN FLAW IN MY OWN MATCHING, stated plainly

Both routed arms lose badly to uniform 4-bit, and that comparison is **not** the routing result it
appears to be. Holding 13 of 256 dims at fp16 leaves an exact matched bulk of **3.358 bits**, and
the bulk width must be an integer, so it floors to **3**. The routed arms therefore run a 3-bit
bulk over 95% of the dimensions against uniform's 4-bit, and going 4 → 3 bits costs far more than
protecting 13 dimensions gains. The nominal budgets are matched to within 8.5% (937 vs 1024 bits,
against the routed arms), but the EFFECTIVE bulk widths are not, and the bulk is what dominates.

So: `uniform` is a REFERENCE POINT at a different effective bulk width, not a matched incumbent,
and the uniform-versus-routed gap in the table above is dominated by 3-vs-4-bit quantization rather
than by routing. The comparison that IS matched is sink-image versus top-magnitude, and that is
what the arm's gate was written against — correctly, as it turns out.

The fix for a future run is to choose the protected count so the exact matched bulk lands on an
integer, or to compare at equal bulk width and charge the fp16 dimensions as declared extra budget.
Recorded rather than re-run now, because the matched contrast the arm exists for did run and did
report.

### Defect ledger

- **M-D16.** M-E3's matched-bits construction floors the bulk width, which at j=13 of 256 turns a
  nominally matched comparison into 3-bit-bulk versus 4-bit-uniform. The routed-versus-uniform
  column of this arm measures bit width, not routing. The arm's own named contrast (sink-image vs
  top-magnitude) is unaffected and is the one the gate reads.

## M-B1, fifth launch (`results/mercator_b1f`) — the dense path, budget sized to the measurement

`b1e` was killed after **one gate_proj cell failed to finish in roughly four hours**. The Lanczos
shift is the wrong trade for this matrix and the reason is structural: a PSD consensus Gram has
most of its eigenvalues near zero, so cI − A maps them to a dense CLUSTER at the top of the shifted
spectrum, which is exactly where Lanczos converges slowest. Getting the small end from a large-end
solve looked obviously right and is not.

That is the **second** failed optimisation of this arm. The first — LAPACK's index-subset driver —
was measured at ~9 min/cell because the cubic term is the Householder tridiagonalisation, which a
subset request does not avoid. Both are now documented at the constant in `mercator_rowgram.py`,
because the second one in particular reads as correct until you think about where a PSD Gram's
eigenvalues actually sit.

**Conclusion: the bottom-32 of a dense 16384-wide PSD matrix costs O(n³), and that is simply what
this measurement costs.** Relaunched on the dense path with a **720-minute** budget: ~2 h of stream,
the 90 narrow cells in minutes, and 36 wide cells at ~10 min each.

### What this cost, stated plainly

Five launches of M-B1. Two were my algorithmic errors, one was a budget set from an estimate
instead of a measurement, one was a Hub transport failure (whose fix worked on the next run), and
one is the current attempt. No science was lost at any point — the arm writes each cell's banks as
it goes and down_proj's 18 cells have now reproduced identically across four runs — but roughly
sixteen CPU-hours went into finding out that the obvious optimisations do not apply here.

### Defect ledger

- **M-D17.** The Lanczos small-end path via a spectral shift does not converge on a PSD consensus
  Gram, because the shift clusters the very eigenvalues it is asked to separate. Blast radius: one
  7-hour run that banked down_proj and nothing else. The dense path is restored and both rejected
  alternatives are documented where the next person will look.

## M-A3 stage 1 (queue A3) — the settling diagnostic (`results/mercator_a3b`)

Adam's asymptotic step is |μ| / sqrt(σ² + μ²), so the one quantity deciding whether a coordinate
moves is the noise-to-signal ratio σ²/μ². Measured ELEMENTWISE on q_proj and o_proj, 48 frozen
windows, collapsed per input coordinate by the column median, leverage-weighted into each bank.

### The diagnostic separates the core from the WHOLE battery, and only with depth

Median core/haar over 36 cells: **1.408**. The gate passed. But the number that matters is the
depth profile, which is not uniform at all:

| q_proj layer | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 13 | 15 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|
| core / haar | 1.13 | 0.96 | 0.82 | 1.22 | 1.46 | 1.71 | 2.42 | **2.83** | **3.41** | 2.04 |

Below layer ~5 the core's settling ratio is AT OR BELOW the twin level; from layer 6 it rises
steadily to 2-3.4x. And at the top of the stack the separation is from the entire battery, not
just from the haar twins — q_proj L17: **core32 0.782** against anti32 0.388, topsigma32 0.396,
bottomsigma32 0.413, complement32 0.376, haar 0.382/0.384/0.384. Every non-core bank sits at
~0.39; the core is double.

### Epsilon is NOT the limiter — a negative control that had to pass

The derivation drops Adam's ε, and if √v̂ were comparable to ε then ε, not the second moment, would
be what limits the suppressed coordinates' motion and the mechanism claim would be about a
hyperparameter. Measured at q_proj L17: √v̂ median **1.02e-4**, minimum **4.9e-5**, and the fraction
of coordinates below ε is **0.000 at every ε in {1e-8, 1e-7, 1e-6}**. √v̂ exceeds ε by two to four
orders of magnitude. The second moment is doing the work.

### THE FIRST RUN OF THIS ARM REPORTED THE OPPOSITE, AND WHY

`results/mercator_a3` gave median core/haar **0.538** — sink coordinates LESS noisy than random,
which under Adam predicts they should move MORE, contradicting their measured 0.2x motion. That
reversal was a symptom of my own statistic, not a finding: I aggregated the gradient into per-column
SUMS and took the ratio of those. Adam's second moment is elementwise, and summing over `out` rows
first averages per-element noise down by sqrt(out), so a column of noisy, cancelling elements looks
consistent. The unit test now makes it concrete — elements +0.1 and −0.1 sum to zero, so the
column-sum route calls that column DEAD while the elementwise route correctly calls it noisy.

Both numbers are recorded. The superseded one is 0.538 by the wrong statistic; the arm's result is
1.408 by the right one.

### Defect ledger

- **M-D18.** M-A3's settling ratio was computed on per-column gradient SUMS rather than
  elementwise, which inverted the arm's answer. Blast radius: one run, superseded before any claim
  left the artifact, and the direction reversal is what exposed it — a diagnostic that contradicted
  a measured mechanism was more likely to be wrong than the mechanism.

## M-AB stage (i) (queue standing W1-A/B) — the ICL screen PASSES, and W1-A/B's VOID is explained

`results/mercator_ab_screen`. 96 items per task, shots drawn from a held-out pool with the query
item asserted out of its own prompt, paired bootstrap over items.

| task | 0-shot | 1-shot | 2-shot | 4-shot | lift (4 − 0) | 95% CI | min detectable | screen |
|---|---|---|---|---|---|---|---|---|
| **copy** (induction) | 0.1042 | 0.2500 | 0.5312 | 0.5104 | **+0.4062** | [+0.3021, +0.5104] | 0.2083 | **PASS** |
| position (control) | 0.0312 | 0.0521 | 0.0000 | 0.0000 | **−0.0312** | [−0.0729, 0.0000] | 0.0729 | fail |

**Both gates pass.** A task shows real in-context lift far above the frozen 0.10 screen, and the
control separates from it — position retrieval carries its own answer key in the prompt, so
demonstrations can only teach format, and its lift is slightly NEGATIVE (demonstrations actively
hurt it, dropping it to 0.000 at 2 and 4 shots).

### What this settles about W1-A/B

DARWIN recorded W1-A and W1-B VOID-INSTRUMENT because their task showed no real ICL lift at 2B, so
neither the context-burning nor the amplifier arm could have detected anything. **The absence was in
the TASK, not in the model**: PG1 shows a +0.41 in-context lift on repeat-copy, with a CI whose
lower bound is three times the screen threshold. Stages (ii)-(iv) of the chain — burning, the
amplifier, prompt priming, adapter stacking — now have a valid substrate, which they did not have
before.

Recorded alongside: the lift **saturates at two shots** (0.531 at n=2 against 0.510 at n=4), so a
downstream arm that assumes more shots means more lift would be assuming something this measurement
does not support.

## M-12 stage (c) (`results/mercator_m12c`) — the discriminator is VOID-READOUT, and the copy result is real

Ablating a 32-dim subspace from what attention READS, at every layer, 64 items, 2 shots, the same
shot draw in every arm.

| ablated bank | copy damage | 95% CI | copy acc after | position damage |
|---|---|---|---|---|
| anti32 | **+0.4375** | [+0.312, +0.562] | **0.000** | +0.031 |
| topsigma32 | **+0.4062** | [+0.281, +0.531] | 0.031 | +0.031 |
| core32 | **+0.3594** | [+0.234, +0.500] | 0.078 | −0.047 |
| haar32_s1 | +0.0625 | [+0.000, +0.141] | 0.375 | 0.000 |
| haar32_s2 | +0.0625 | [+0.016, +0.125] | 0.375 | +0.031 |
| bottomsigma32 | +0.0000 | [−0.047, +0.047] | 0.4375 | 0.000 |
| complement32 | +0.0000 | [−0.047, +0.047] | 0.4375 | +0.031 |
| haar32_s0 | −0.0469 | [−0.125, +0.031] | 0.484 | −0.016 |

Intact: copy **0.4375**, position **0.0312**.

### THE DISCRIMINATOR DOES NOT RESOLVE THE LABEL, and my own gate should have said so

Position's intact accuracy is 0.0312 — **2 correct items out of 64, which is the floor**. Its damage
can therefore only range over about ±0.03, so `damage(copy) − damage(position)` is just the copy
damage wearing a discriminator's name. The headroom gate I wrote required position accuracy
"> 0.0", which 2/64 passes. **M-AB's screen had already measured position at 0.031 and failed it on
that same run's data**, and I did not carry that threshold across.

So conserved-core's position-vs-induction label **stays WAIVED**, now with a measured reason:
PG1 cannot do explicit-position retrieval well enough to serve as the position-pure arm. That
reason is itself the missing information — the same failure mode as W1-A/B, a task the model cannot
do. Recorded as **VOID-READOUT** on the discriminator; the gate now demands the same 0.15 headroom
of BOTH arms and reports the outcome literal.

### What the run DOES establish, cleanly

In-context copying on PG1 depends on structured read-subspaces and not on random ones. Ablating
**anti32 destroys it outright** (0.4375 → 0.000), **topsigma32** nearly so (→ 0.031), and
**core32** most of the way (→ 0.078), while the three haar twins cost at most 0.06 and
**bottomsigma32 and complement32 cost exactly nothing**. The matched-random control is flat, which
is what makes the structured result readable.

Note that this is again NOT core-specific: anti32 and topsigma32 do at least as much damage as
core32. What separates the damaging banks from the harmless ones is whether the subspace is one the
model actually uses — the consensus extremes and the top singular directions — rather than whether
it is the sink.

### Defect ledger

- **M-D19.** M-12c's headroom gate required the position arm only to exceed zero, which the floor
  passes, so an invalid discriminator was computed and gated as valid. The information needed to
  set the bar correctly was already in M-AB's screen from earlier the same day. Fixed: both arms
  are held to the screen's own 0.15 threshold and the run records VOID-READOUT when either fails.

---

## Wave 1 continues: three arms built and launched (2026-08-15)

### M-A2 — the breathe ceiling

W1-S opened the valve to 21× realized core motion with no damage; REFEREE's full SGD dose destroyed
the model; the band between was unmapped. The arm extends W1-S's ladder to 8/16/32/64/128 on W1-S's
own recipe (`darwin_w1_optdata` defaults copied argument for argument, so the two ladders join into
one curve rather than two), and adds the three things W1-S did not have:

- **the valve opened on the full eight-bank battery, at every gain.** W1-S valved `core32` only and
  used the battery to *measure* motion, so it never ran the control that matters: amplifying ANY
  32-dimensional subspace of the update costs something, and the question is only ever whether
  amplifying the sink costs more. Damage onset is read against the twins' own onset at the same
  dose.
- **a retention readout** (`codeparrot-clean-valid:completion200`, the recipe substitution
  `darwin_w1_u` records).
- **the g4-better-than-stock anomaly replicated over three fresh seed pairs** — both arms re-run at
  each seed, because stock's own seed-to-seed spread is the only thing that can say whether "better
  than stock" is an effect or a draw.

Two decisions that are load-bearing:

**The motion object is REFEREE's, not an energy fraction.** REFEREE's `motion_units` is
`p4_ratio_horizon_matched × λ` — a RATIO of realized in-subspace motion to a matched reference run.
So M-A2 measures ‖ΔW U‖_F in the valved run over the same quantity in the valve-off run at the same
step budget. Feeding `motion_fraction` (energy share) into a law fitted on a ratio would have been
the same class of error as the scale mismatch below.

**The power law is fetched, not transcribed, and evaluated on every scale REFEREE fitted.** The
anchor recompute (M-A7) found the exponent is 1.4175 on `ppl/ppl_base` and 1.9922 on the excess
scale over the same nine rows. `referee_law()` reads the fit from `anchors.json` by `(task, scale)`
and derives the coefficient as `exp(intercept)`; `--damage-scale` is required and has no default;
all three of REFEREE's scales are computed and banked, with the pre-registered one flagged.

### M-Q stage 2 — fine-tuning under a gauge

Stage 1 proved PG1 has an exact residual-stream gauge. Stage 2 spends it on the question the gauge
exists for: **the sink is a set of coordinates and Adam's second moment is per-coordinate, so "the
core is a gradient sink" may be a statement about the model or a statement about the basis.** A
rotation changes the basis and not the function, which makes it the one intervention that separates
them.

Five gauges (fold-only, Hadamard, align-to-consensus, two Haar draws), one recipe, three matched
seeds. Every gauge re-passes the function-preservation gate against the **measured reassociation
floor** before a single training step.

The bank is **transported, not reused**: a fold makes a reader `W diag(g)` and a rotation makes it
`W Rᵀ`, so the subspace pushes forward as `orth(R diag(g) U)`, recomputed per gauge per layer. An
arm that reused the original `U` in every gauge would be measuring a different subspace in each and
calling the difference an effect.

Scope is `q_proj` only — not a shortcut. `q_proj`'s input IS the gauged residual stream, while
`o_proj` reads the attention output, which no residual-stream rotation touches; training both would
average a gauged cell with an ungauged one. ERLANGEN independently found H_repelled scoped to
`q_proj`.

"Align" needs a single stream-level address, since one rotation is shared by all 18 layers, so it
aligns to the **consensus** of the folded per-layer banks and reports the per-layer agreement
alongside — a weak consensus must not pass as a strong one.

### M-A3 stage 2 — the denominator interventions

Stage 1 measured the settling ratio σ²/μ² and predicted from it. Stage 2 edits the one term the
prediction rests on, from two directions that should agree if the mechanism is real:

- **`ScalarDenomAdam`** replaces the per-coordinate √v̂ with its mean over the matrix, everything
  else identical to `ExactAdam`. **When v̂ is uniform the two rules coincide exactly**, and the job
  asserts that identity on synthetic gradients before it trains anything — so any difference they
  produce is attributable to the SPREAD of the second moment and to nothing else.
- **an ε ladder** 1e-8 → 1e-2, reaching the same place from the other side, with a validity gate
  that the ladder actually **brackets** √v̂. A ladder entirely below the second moment could only
  ever read flat, and that flatness would be a fact about the grid, not about Adam. That gate
  carries `VOID-INSTRUMENT` when it fails.

The statistic is deliberately the same object M-Q stage 2 uses — gradient share in, motion share
out, delivery ratio between them, under the full battery — so the two arms read on one axis: **M-Q
changes the basis the denominator is computed in, M-A3 changes its shape.** Both are edits to the
same term.

### Defect ledger

- **M-D20.** M-A3 stage 2 was launched into `results/mercator_a3b`, which already held M-A3 stage
  1's artifacts. Every job writes `atlas.jsonl`, `gates.json` and `surprise_log.*` under its
  prefix, so the run would have shadowed stage 1's atlas with stage 2's; the stale `STATUS` marker
  also fooled `pg watch` into reporting `exit=0` in zero seconds before the job had started. S3
  versioning means the bytes survive, but "the latest version of this arm's atlas belongs to a
  different arm" is the §0.18 provenance failure. Caught within three minutes of launch, instance
  killed, relaunched as `results/mercator_a3s2`. Fixed at the source: `scripts/mercator_launch.sh`
  now refuses any prefix that already carries a `STATUS` and names the deliberate override.
- **M-D21** (caught pre-launch, no run consumed). The first draft of the M-A2 valve imported torch
  at the top of `apply()`, above the `gain == 1.0` early return, so the "off" position of the valve
  could not be exercised without the framework — and the off position is precisely what has to be
  provably inert. The no-op now returns before touching torch at all.
