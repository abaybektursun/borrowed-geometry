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
- **M-D21.** (Caught pre-launch, no run consumed.) The first draft of the M-A2 valve imported torch
  at the top of `apply()`, above the `gain == 1.0` early return, so the "off" position of the valve
  could not be exercised without the framework — and the off position is precisely what has to be
  provably inert. The no-op now returns before touching torch at all.

---

## M-A2 result — the valve is self-defeating, and the refuter fires on both clauses

`results/mercator_a2`, provenance `30bb371a3e92`, 2026-08-15T17:40Z. 146 atlas rows.
Recomputed from the artifact by `scripts/mercator_a2_reread.py`.

### There is no damage anywhere on the ladder

Damage (ppl relative to the valve-off run at the same step budget), eight banks × five gains:

| bank | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| core32 | 0.9999 | 1.0157 | 1.0088 | 1.0030 | 1.0127 |
| anti32 | 1.0164 | 1.0300 | 1.0144 | 0.9883 | 1.0066 |
| topsigma32 | 1.0246 | 0.9905 | 1.0077 | 1.0030 | 1.0059 |
| bottomsigma32 | 1.0008 | 1.0079 | 1.0149 | 1.0163 | 1.0189 |
| complement32 | 1.0073 | 1.0012 | 1.0127 | 1.0051 | 1.0084 |
| haar32_s0 | 1.0092 | 1.0066 | 1.0123 | 1.0118 | 1.0149 |
| haar32_s1 | 1.0062 | 1.0073 | 1.0122 | 1.0043 | 1.0108 |
| haar32_s2 | 1.0091 | 1.0106 | 1.0077 | 1.0099 | 1.0119 |

Every cell lies in [0.988, 1.030]. The twin band is [1.0043, 1.0149].

**The pre-registered gate `a2_damage_onset_found` fired True, and it should not be read as an
onset.** Core damage crosses the twin band's top at gain 16 — by 0.0008 — and falls back below it
at 32 and 64. One rung of five is over the band. With a five-point series wandering inside a noise
band, some rung crosses almost surely, so first-crossing is not evidence of a threshold. The gate
stands as it fired; the corrected instrument reads **no sustained onset**, and that is the reading
that supports a claim.

### Why there is no damage: the valve delivers 7% of what it asks for

| amplified bank | realized core motion at gains 8→128 | log-log slope | delivered/requested at g=128 |
|---|---|---|---|
| core32 | 5.31 · 6.48 · 6.84 · 8.61 · 8.95 | +0.192 | 0.0699 |
| haar32_s0 | 1.31 · 1.47 · 1.76 · 1.83 · 2.12 | +0.170 | 0.0166 |
| haar32_s1 | 1.39 · 1.44 · 1.51 · 1.86 · 2.09 | +0.153 | 0.0163 |
| haar32_s2 | 1.21 · 1.45 · 1.75 · 1.93 · 2.02 | +0.188 | 0.0158 |

(Motion is always measured in the CORE bank, so the twin rows say how much the core moved when a
random subspace was amplified instead. The core arm moves the core ~4× more than a twin arm does,
which is the control working.)

A 16-fold increase in requested gain (8 → 128) buys a 1.7-fold increase in realized core motion.
**Full delivery would be slope 1; the measured slope is +0.19.** This is not a surprise once
stated: the valve multiplies the in-subspace gradient by `g`, which multiplies both `m̂` and
`√v̂` in those coordinates, and Adam's update `m̂/(√v̂+ε)` is unchanged to first order. **A
gradient-side valve is self-cancelling under a per-coordinate denominator.**

That reframes W1-S's "21× realized core motion without damage" and this arm's ceiling question
together: the ladder never reached a damaging dose because the instrument cannot deliver one.
The band between W1-S and REFEREE's destroying dose is still unmapped — but now it is known
*why* a gradient valve cannot map it.

### REFEREE's damage law does not transfer

| scale | exponent | R² | mean observed/predicted |
|---|---|---|---|
| ratio (ppl/ppl_base) | 1.4175 | −2.9e6 | 0.102 |
| excess_ratio | 1.9922 | −1.2e6 | 0.00137 |
| delta_ppl | 1.9920 | −1.4e6 | 0.00127 |

The two arms' motion objects are the *same* construction — REFEREE's `motion_units` is
`p4_ratio_horizon_matched × λ` and `p4_ratio_horizon_matched = realized/(λ × matched target)`, so
both reduce to realized motion over a matched baseline. At matched realized motion, REFEREE's law
overpredicts this arm's damage by 10× on its own scale and by ~750× on the other two. **The
refuter's second clause fires.**

### The g4 anomaly replicates

3/3 fresh seed pairs: core32 at gain 4 scores better than the valve-off run at the same seed
(−0.513, −0.058, −0.452 ppl; mean −0.341, i.e. −1.4%). Real, small, and inside the ±3% band the
whole table occupies.

---

## M-A3 stage 2 result — the denominator's SHAPE is the lever

`results/mercator_a3s2`. All three validity gates green before anything is interpreted:

- **the scalar rule reproduces ExactAdam exactly** on a uniform second moment (max |Δw| = 0.0);
- **the ε ladder brackets √v̂**: ε/√v̂ = 2.0e-6, 4.2e-4, 1.2e-2, **1.94** — only the top rung
  crosses;
- **the core is genuinely suppressed at the incumbent ε**: delivery 0.223 against a haar band of
  [0.873, 1.162].

Delivery ratio (motion share out ÷ gradient share in) per bank:

| rule | core32 | anti32 | topsigma32 | bottomsigma32 | complement32 | haar s0/s1/s2 |
|---|---|---|---|---|---|---|
| adam ε=1e-8 | **0.223** | 0.388 | 0.291 | 1.165 | 1.058 | 0.924 / 0.873 / 1.162 |
| adam ε=1e-2 | 0.555 | 0.658 | 0.403 | 1.161 | 1.059 | 1.028 / 0.841 / 1.131 |
| **scalar** ε=1e-8 | **6.184** | 0.457 | 0.466 | 2.537 | 0.877 | 0.973 / 0.824 / 1.099 |

**Replacing the per-coordinate denominator with one scalar per matrix raises core delivery 27.7×,
while the three haar twins move by 0.94–1.05× and the complement by 0.83×.** A rule that simply
raised the step size everywhere would show the same factor in every column; it does not. The
subspace-specific release is the point.

The ε leg is honest about its own grid: the pre-registered monotonicity gate **FAILS** (0.223 →
0.277 → 0.233 → 0.555), and three of the four rungs sit two to six orders of magnitude *below*
√v̂, where ε cannot do anything at all — their ordering is noise. The one rung that actually
intervenes (ε/√v̂ = 1.94) raises delivery 2.5×. The bracket gate is what makes that statement
available without reinterpreting the failed gate.

**The refuter does not fire.** It required the scalar denominator to change nothing AND the ε
ladder to be flat; the first is false by a factor of 27.7.

### The two arms read together

M-A2 amplified the gradient inside the subspace and got 7% of what it asked for, because
amplifying `g` amplifies `√v̂` with it. M-A3 removed the per-coordinate `√v̂` and the same
subspace moved 27.7× more. **Both arms are edits to the same term, and they agree on which edit
the term responds to.** What neither has yet shown is that the released motion buys or costs
anything: M-A3's ppl and task readouts are banked and the damage question at released motion is
the obvious successor cell, not a result claimed here.

### Defect ledger

- **M-D22.** `damage_onset` reported the FIRST crossing of the control band as an onset, with no
  requirement that the crossing persist. On M-A2's series that turned a 0.0008 excursion that
  reverses at the next two rungs into "onset at gain 16". Fixed: the instrument now returns a
  `sustained_onset` alongside, defined as the first rung above the band that stays above it for
  every higher rung, and its `reading` string says which case it is in. The pre-registered gate is
  left exactly as it fired.
- **M-D23.** Two new instrument tests were appended BELOW the test file's `__main__` block, so
  they were defined after the runner had already collected `globals()` and never ran — while the
  suite still reported "55 tests passed". Fixed: the runner moved to the end of the file and now
  counts `def test_` in its own source and asserts the collected count matches, so a silently
  skipped test fails loudly instead.

---

## M-Q stage 2 result — the sink is a property of the basis, and rotating the stream moves it

`results/mercator_mq2`, 397 atlas rows, 5 gauges × 3 seeds × 8 banks, q_proj × 18 layers,
120 steps, lr 1e-5, ExactAdam.

### The internal check the design depends on: gradient share is gauge-invariant, and it is

A residual-stream rotation sends a reader to `W Rᵀ`, so its gradient goes to `g Rᵀ`, and the
transported bank goes to `R U`. Then `‖g Rᵀ · R U‖ = ‖g U‖` — **the gradient's overlap with the
subspace is invariant by construction.** Measured, core32 gradient share across the five gauges:

    unrotated 0.0768   hadamard 0.0794   align 0.0779   haar_s0 0.0798   haar_s1 0.0797

and the same flatness holds in all eight banks. The transport is right, and the invariant half of
the comparison behaves as the algebra says it must. Everything below is therefore about what the
optimizer DID with an identical gradient overlap.

### Motion share into each bank, by gauge (isotropic reference = 32/2048 = 0.0156)

| gauge | core32 | anti32 | topsigma32 | bottomsigma32 | complement32 | haar s0/s1/s2 |
|---|---|---|---|---|---|---|
| unrotated | **0.0137** | 0.0584 | 0.0358 | 0.0136 | 0.0155 | 0.0155 / 0.0151 / 0.0157 |
| align | 0.0337 | 0.0388 | 0.0305 | 0.0110 | 0.0090 | 0.0091 / 0.0089 / 0.0089 |
| haar_s0 | 0.1252 | 0.0246 | 0.0160 | 0.0140 | 0.0070 | 0.0074 / 0.0079 / 0.0076 |
| haar_s1 | 0.1228 | 0.0233 | 0.0148 | 0.0130 | 0.0067 | 0.0071 / 0.0075 / 0.0074 |
| hadamard | **0.1805** | 0.0175 | 0.0104 | 0.0115 | 0.0045 | 0.0051 / 0.0052 / 0.0053 |

**The refuter does not fire.** Hadamard moves the sink 13.2× more than unrotated, and it is outside
the Haar band [0.115, 0.132] — so the effect is mostly "a rotation", with the maximally-scattering
rotation doing measurably more than a generic one.

**It is not a rescaling, it is a redistribution.** Every other bank's motion share goes DOWN under
rotation while the core's goes up: the three haar twins fall 0.0155 → 0.0051, the complement
0.0155 → 0.0045. A gauge that simply enlarged all updates would raise every column. This one moves
the motion budget out of everything else and into the core.

### Delivery ratio — the spread collapses

Delivery = motion share out ÷ gradient share in.

| gauge | core32 | anti32 | topsigma32 | bottomsigma32 | complement32 | haar s0/s1/s2 |
|---|---|---|---|---|---|---|
| unrotated | **0.181** | 1.493 | 2.140 | 2.427 | 8.561 | 7.054 / 7.163 / 6.915 |
| align | 0.433 | 1.115 | 1.893 | 1.952 | 4.982 | 4.384 / 4.466 / 3.991 |
| haar_s0 | 1.597 | 0.773 | 1.055 | 2.561 | 4.115 | 3.670 / 4.131 / 3.574 |
| hadamard | **2.278** | 0.567 | 0.640 | 2.112 | 2.564 | 2.488 / 2.631 / 2.482 |

In the model's **native basis**, Adam delivers 47× less motion into the core than into a random
subspace at essentially identical gradient share (0.181 vs 8.56 for the complement). Rotate the
residual stream — a change that provably does not alter the function — and that spread largely
collapses: under Hadamard nearly every subspace lands between 2.1 and 2.6, and the core is no
longer the outlier. **The gradient sink is not a property of the model's function. It is a property
of the coordinate frame Adam's second moment is counted in.**

The ordering across gauges tracks how axis-aligned the sink is left:

    native axes 0.0137  <  partially re-aligned 0.0337  <  random 0.123-0.125  <  scattered 0.1805

`align` is a *partial* alignment and says so: one rotation is shared by all 18 layers, so it can
only align the CONSENSUS of the per-layer banks, and that consensus captures 48.7% of each layer's
bank on average (min 6.9%). Aligning half the sink back onto coordinate axes restores most of the
suppression a generic rotation destroys, which is the direction the frame story predicts.

### What the gauge cost, stated exactly

The function-preservation gate was re-run per gauge against the **measured** reassociation floor
(6.96e-4), not the spec's absolute 1e-4, which stage 1 established is below what the fp32 surgery
pipeline itself costs:

| gauge | max abs Δlogit | ×floor | post-FT ppl | post-FT task loss |
|---|---|---|---|---|
| unrotated | 7.69e-4 | 1.1 | 22.983 | 2.7435 |
| align | 1.82e-3 | 2.6 | 23.988 | 2.6319 |
| haar_s0 | 2.25e-3 | 3.2 | 24.083 | 2.5788 |
| haar_s1 | 2.03e-3 | 2.9 | 24.466 | 2.6082 |
| hadamard | 2.34e-3 | 3.4 | 24.521 | 2.6461 |

So "function-identical" here means identical to within 1.1–3.4× the arithmetic floor of the surgery
pipeline, not to 1e-4. Every rotated arm trains to **worse base perplexity and better task loss**
than the fold-only arm — an outcome difference produced by a change that does not alter the
function, and in the direction REFEREE's story predicts for more motion through the core.

### Where this sits, and what it is not

Three seeds, one recipe, one model, one trainable type. It is an intervention that beats its
matched control on a pre-registered refuter, on the same statistic M-A3 stage 2 uses, and the two
agree on the mechanism: **M-Q changes the basis the per-coordinate denominator is computed in and
the suppression goes away; M-A3 removes the per-coordinate structure of that denominator and the
suppression goes away.** It is not yet a claim under §6 — that needs the envelope and the
composition legs — and it says nothing yet about whether the released motion is useful or harmful.

---

## M-E4 result — the refuter fires, and the selection is worse than a coin flip

`results/mercator_e4`, 38 atlas rows. Per-example sink-alignment scores computed at pristine
weights (one backward each over 200 candidates), top decile dropped, 400 steps on W1-U's damaging
recipe, three seeds per arm, every drop arm at exactly 90% of the data.

Base ppl 24.561. Post-training wikitext ppl, mean over three seeds:

| arm | ppl | vs base |
|---|---|---|
| full (100% of the data) | 24.713 | +0.152 |
| **drop_core_top** (the treatment) | **24.617** | +0.056 |
| drop_twin_top (haar32_s0 score) | 24.595 | +0.034 |
| drop_core_bottom (the reversal) | 24.413 | −0.148 |
| **drop_random** (the control) | **24.367** | −0.194 |

Random seeds: 24.198, 24.398, 24.503.

**Every gate that matters fails, and they fail in the same direction.** Dropping the top decile by
sink alignment retains *worse* than dropping a random decile — worse than the whole random band,
not just its mean. Dropping from the *other* end of the same score retains better. Dropping the
top decile by a *matched-random subspace* score also retains better. The only gate that passes is
the one saying the treatment did not pay for its (non-existent) retention in task loss.

The structure of the table says what actually happened: **every 90% arm beats the 100% arm**, so
dropping any tenth of this data helps retention, and the ordering among the 90% arms is a
selection *cost*, not a benefit. Sink alignment identifies examples that were doing useful work.

The refuter fires. Recorded as measured; no reinterpretation.

### Defect ledger

- **M-D24.** M-AB stage ii's constrained readout encoded each answer letter with a leading space,
  but PaliGemma's processor APPENDS a trailing newline, so the token after the prompt follows
  `-> \n` and is the bare letter. Constraining to a spelling the model never emits read 0.25 at 4
  shots against stage i's 0.427, and tripped the readout-validity gate on the *instrument* rather
  than on the model — the arm halted, correctly, on its own gate. Fixed two ways: a letter is now
  scored as the max over its single-token spellings, and the job runs BOTH readouts on the
  max-shot rung first and refuses to continue unless they agree on ≥90% of items. On the relaunch
  the agreement is **0.958** and the two accuracies are identical to four decimals (0.4271), which
  is what says the fix was the instrument and not a threshold shopped until it passed.

---

## M-B1 replanned: the single 7-type run could not have finished, and would have lost everything

The `mercator_b1f` run was launched with all seven decoder types (126 cells) against a 720-minute
budget. Measured on that instance:

- the streaming phase (24 fine-tunes, seven row Grams accumulated in one pass) took **~2.5 h**;
- narrow-type cells (m = 2048) took **~2.3 min each**; 90 of them is **~3.5 h**;
- wide-type cells (gate_proj / up_proj, m = 16384) are documented at the constant as **~10 min
  each** by two prior measurements; 36 of them is **~6 h**.

That totals ~12 h against a 12 h budget, with no margin — and the failure mode is total. The
EventBridge reaper TERMINATES the instance at the deadline rather than signalling it, and the
running code uploaded `out/` only from the EXIT trap, so an overrun of any size would have
destroyed all 126 cells including the 90 cheap ones.

Two fixes, then a relaunch:

1. **Crash-safety, generally.** `run_job.sh` now exports the run's own S3 prefix and
   `mercator_core.s3_sync_incremental` uses it; M-B1 calls it after every cell. Any job whose loop
   iterations cost minutes can now be crash-safe, and the helper returns False rather than
   guessing when no prefix is exported (a local dry-run).
2. **The split the job's own docstring already prescribed.** `mercator_b1_narrow` runs
   q/k/v/o/down_proj (90 cells, ~6 h including streaming, ~3 GB of Grams) and the wide types get
   their own run. This also delivers the q_proj cells — the site every other arm in the program is
   keyed to — in half the wall-clock of the combined run.

The 2.5 h of streaming already done was not recoverable: the Grams live in RAM. Recorded as spent.

---

## M-AB stage ii result — you can read the sink, but you cannot write to it

`results/mercator_ab2b`, 82 atlas rows. Readout: constrained argmax over the answer alphabet,
agreeing with stage i's free generation on **95.8%** of items (both read 0.4271 at 4 shots). Shot
ladder 0.031 → 0.365 → 0.427, lift **+0.396** CI [+0.302, +0.490] — so unlike DARWIN's W1-A/B,
this run has a readout that can see.

### The burn (W1-A): the refuter fires, and the core is the WORST place to burn

A per-layer bias confined to a bank, trained to make the 0-shot model reproduce the 4-shot model's
next-token distribution on 192 unlabeled queries. Best contrast over the λ ladder, against the
0-shot arm:

| bank | λ | contrast | CI | recovered | KL 0.811 → |
|---|---|---|---|---|---|
| haar32_s0 | 2.0 | **+0.4375** | [+0.344, +0.542] | 1.105 | 0.323 |
| complement32 | 2.0 | +0.4167 | [+0.323, +0.510] | 1.053 | 0.328 |
| freecoord32 (incumbent) | 2.0 | +0.3125 | [+0.219, +0.406] | 0.789 | 0.327 |
| anti32 | 1.0 | +0.2917 | [+0.208, +0.385] | 0.737 | 0.232 |
| topsigma32 | 1.0 | +0.2917 | [+0.198, +0.385] | 0.737 | **0.164** |
| haar32_s2 | 2.0 | +0.2812 | [+0.177, +0.385] | 0.711 | 0.330 |
| haar32_s1 | 2.0 | +0.2604 | [+0.177, +0.354] | 0.658 | 0.330 |
| **core32** | 2.0 | **+0.1042** | [+0.031, +0.177] | 0.263 | 0.330 |
| bottomsigma32 | 0.25 | +0.0000 | [0, 0] | 0.000 | 0.779 |

**core32 is the worst structured bank in the table** — below every haar twin and below the
matched-capacity `freecoord32` incumbent. It is not a training failure: the core-confined bias
reached the same final KL (0.330) as the twins that beat it. Note also that `topsigma32` reached
the LOWEST KL (0.164) and still bought less accuracy than a random subspace — matching the
teacher's distribution and recovering its accuracy are not the same thing on this task.

The only bank that could not learn at all is `bottomsigma32` (KL 0.811 → 0.779, contrast exactly
zero at every λ).

### The amplifier (W1-B): the refuter does NOT fire, and the twins are at zero

Take the measured context shift over the query block at 2 shots, project it onto a bank, scale it
by g, and ask whether the 2-shot model moves toward the 4-shot model. Room to close: 0.0625.

| bank | g | contrast | CI | closed |
|---|---|---|---|---|
| **core32** | 4.0 | **+0.0729** | [+0.021, +0.125] | 1.167 |
| topsigma32 | 1.5 | +0.0625 | [+0.021, +0.115] | 1.000 |
| anti32 | 4.0 | +0.0312 | [−0.063, +0.125] | 0.500 |
| complement32 | 4.0 | +0.0312 | [0.000, +0.073] | 0.500 |
| haar32_s1 | 2.0 | +0.0104 | [−0.021, +0.042] | 0.167 |
| haar32_s0 / haar32_s2 / bottomsigma32 | 1.0 | +0.0000 | [0, 0] | 0.000 |

**Every haar twin is at or within one item of zero; core32 closes the whole 2→4-shot gap.**

### The dissociation

The two arms were built to separate reading from writing, and they did:

> **Amplifying what the core already carries moves in-context behaviour; installing new content
> into the core does not.** The sink carries the in-context signal — scaling its component of the
> measured context shift reproduces the effect of two more demonstrations, while random subspaces
> of the same dimension reproduce none of it. But as a place to WRITE a learned bias, the core is
> the worst structured subspace tested, beaten by a random one and by 576 free coordinates.

Scope, plainly: 96 items, one task, one model, one layer set. The amplifier's "closed 1.167" is a
ratio on a 0.0625 gap and the CI is wide; what the interval does support is that the effect is
non-zero and that the matched-random band is not.

---

## M-4 first run — the confound arm answers, and the curve stage caught itself fitting its own construction

`results/mercator_m4`, two stages, 83 + rows. Measured edit scale (mean ‖ΔW‖_F after 240 unstamped
steps of the damaging recipe): **0.43993** over 12 cells. Amplitude ladder: 0.044, 0.204, 0.948,
4.399 — i.e. 0.10×, 0.46×, 2.15× and 10× the edit scale.

### The mark-vs-function answer: the subspace difference is a small-amplitude phenomenon

Retained fraction after 240 steps:

| bank | 0.10× | 0.46× | 2.15× | 10× |
|---|---|---|---|---|
| **core32** | **0.828** | 0.976 | 0.999 | 1.000 |
| bottomsigma32 | 0.704 | 0.975 | 1.000 | 1.000 |
| anti32 | 0.672 | 0.976 | 0.999 | 1.000 |
| topsigma32 | 0.671 | 0.975 | 0.999 | 1.000 |
| haar32_s1 | 0.668 | 0.975 | 1.000 | 1.000 |
| haar32_s2 | 0.665 | 0.976 | 1.000 | 1.000 |
| haar32_s0 | 0.661 | 0.976 | 1.000 | 1.000 |
| complement32 | 0.661 | 0.975 | 1.000 | 1.000 |

At a tenth of the edit scale the banks separate and **core32 retains most** (0.828 against a haar
band of 0.661–0.668). From half the edit scale upward every bank is ≥0.975 and they are
indistinguishable: a stamp comparable to or larger than the training motion survives in every
subspace. So the spec's refuter — "large stamps still die everywhere" — is false, but in the
direction nobody wrote down: **large stamps LIVE everywhere.**

### Two defects, one cause: the arm read itself where the statistic saturates

**M-D25a.** The gate named `..._at_edit_scale` was evaluated at the TOP rung, 10× edit scale,
where it compared **0.99995 against 0.99995** — two ceilings. Fixed: the working amplitude is now
chosen by a stated rule (the rung whose mean retention across banks is furthest from 1.0), banked
as its own statistic, and the full ladder rides on the gate row so a saturated rung cannot be
mistaken for agreement. The spec's own refuter stays at the largest amplitude, where it belongs.

**M-D25b, and this one is worse.** The curve stage stamped at the same top rung and returned what
looks like the arm's headline deliverable:

| recipe | slope | CI | R²(log) | Spearman |
|---|---|---|---|---|
| code | 0.693 | [0.209, 0.987] | 0.795 | 0.571 |
| wikitext | 0.528 | [0.227, 0.933] | 0.882 | **1.000** |

A monotone decay-vs-traffic relation with both slope CIs excluding zero, and a perfect rank
correlation on one recipe. **It is circular.** With retention pinned at 1.0000,

    retained − 1  =  ⟨ΔW_train, d⟩ / amp

where `d` is a random direction inside the bank. The expected size of that inner product is
proportional to ‖P_U ΔW_train‖/√k — which is the square root of the write traffic, by construction.
The fit recovers its own construction and would have come out monotone whether or not anything
eroded.

Fixed at the source: the curve stage now refuses to fit unless the stamp actually lost at least 2%
somewhere, and records VOID-INSTRUMENT instead of a curve when it did not. Re-running as
`mercator_m4b` at the eroding rung.

This is the kind of finding the epistemics section is about. The circular curve was elegant, it
had a clean CI and a perfect Spearman, and it was the arm's advertised deliverable — which is
exactly why it needed to be attacked rather than banked.

---

## M-4 confound, read where it has dynamic range — the effect is real and it is core-specific

`results/mercator_m4b/confound`. Measured edit scale 0.43993. Retained fraction after 240 steps of
the damaging recipe, at the rung whose mean retention is furthest from 1.0 (**0.10× edit scale**):

| bank | retained |
|---|---|
| **core32** | **0.8280** |
| bottomsigma32 | 0.7044 |
| anti32 | 0.6720 |
| topsigma32 | 0.6713 |
| haar32_s1 | 0.6678 |
| haar32_s2 | 0.6645 |
| haar32_s0 | 0.6613 |
| complement32 | 0.6612 |

**core32 sits +0.160 above the highest haar twin**, and every other bank — including the two
structured alternatives — is inside a 0.043-wide band. This is W1-L's effect, re-asked with the
amplitude stated and the comparison taken where the statistic can move.

At 10× the edit scale every bank retains 0.9997–1.0000. So the spec's refuter — *large stamps
still die everywhere* — is **false**, and false in the direction nobody wrote down: large stamps
LIVE everywhere. The subspace difference is a small-amplitude phenomenon, and the amplitude at
which it is visible is now on the row rather than implied.

The curve stage's re-run is separate (`mercator_m4c`) because its first two attempts hit two
different versions of the same problem — first a saturated amplitude, then a duration ladder that
started after the erosion had finished (D25, D28).

---

## M-4 curve at the eroding amplitude — erosion is instantaneous, and the traffic story is one point

`results/mercator_m4c`, stamp amplitude 0.031639 (0.10× the wikitext recipe's measured edit scale).
The erosion guard passed (min retention 0.541), so this ladder is measuring erosion rather than its
own construction.

**Retention is flat across 2 → 135 steps in every cell of both recipes.** Examples: `core32` under
the code recipe reads 0.754, 0.753, 0.753, 0.753, 0.753; `anti32` under wikitext reads 0.558,
0.558, 0.559, 0.560, 0.563. The stamp loses what it loses inside the first two steps and then
holds. There is no decay rate to fit, and the arm now records that rather than fitting one.

### What the levels say, and what they refuse to say

Write traffic against retention at the last duration (code recipe):

| bank | write traffic | retained |
|---|---|---|
| **core32** | **0.0075** | **0.753** |
| haar32_s1 | 0.0153 | 0.556 |
| bottomsigma32 | 0.0157 | 0.591 |
| haar32_s0 | 0.0158 | 0.558 |
| haar32_s2 | 0.0159 | 0.551 |
| complement32 | 0.0161 | 0.541 |
| topsigma32 | 0.0612 | 0.555 |
| anti32 | 0.1236 | 0.551 |

core32 sits at both extremes: least written by a factor of two and best retained by ~0.20. That
alone will drive a rank correlation close to −1.

**But look at the other seven.** Write traffic spans **8×** across them — from 0.0153 to 0.1236 —
and retention spans 0.541 to 0.591, with `anti32` at eight times `haar32_s0`'s traffic and
essentially the same retention (0.551 vs 0.558). Among the non-core banks, traffic does not predict
retention at all.

So the arm now computes and gates on the **leave-core-out** Spearman as well. A relation that
exists only when its own best example is included is one point, not a curve, and the engineering
deliverable M-4 was chartered for — *decay rate vs subspace write-traffic* — needs a curve. This
is recorded before the re-run rather than after reading its number.

### Defect ledger

- **M-D28.** The duration ladder (30–240 steps) started after the erosion had finished, so every
  retention series was flat and `fit_decay_vs_traffic` refused it — correctly, and by crashing.
  Fixed: durations 2/5/15/45/135, a flat cell recorded as flat instead of fitted, and a level
  reading added that survives a flat ladder.
- **M-D29.** M-G passed the pi0 policy's REPO ID where `lacuna_shell.POLICY_REPOS` expects its KEY
  (`"pi0"` → `lerobot/pi0_base`), raising `KeyError('pi0_base')` after both intact task
  evaluations had already been paid for. The key is now checked immediately after the CUDA assert.
- **M-D30.** The D28 patch inserted the level-reading loop between the fit loop and its atlas
  write, leaving `erosion_curve_slope` in a loop where the fit variable is never bound — so on the
  very run D28 existed for, the job crashed with `UnboundLocalError` instead of recording the flat
  reading it had just computed. `pyflakes` does not catch that; running does.

### Two runs are carrying pre-D26 code and must be re-run

`mercator_ontogeny` (M-A4, M-12b) and `mercator_m2m3` (M-2) both launched **before** the
reference-window fix landed, so their crystallization clocks include the final window's
self-agreement of 1.0000. Their logs show it: `[M-12b] crystallization @1338680: mean cos2 =
1.0000`, with no "(reference window, excluded…)" suffix.

Recorded here rather than trusted to memory: **whatever those two runs produce is superseded by a
re-run on the fixed code**, and the fixed runs get their own prefixes. A number from a
contaminated instrument does not become usable by being the only one available.

---

## The critic pass found two holes in this journal

`scripts/mercator_critic.py` is the mechanical half of §8 step 9 — every check reads the banked
artifacts and the Hub rather than the prose, so a claim that drifted from its evidence shows up as
a mismatch instead of as a plausible sentence. Run against the research directory it returned three
findings, and two of them are about this document.

### Finding 1 — **M-D26 and M-D27 were fixed in code and never written down here**

Both appear in commit messages and neither reached the defect ledger. The ledger is the record;
a fix that exists only in a commit message is a fix nobody can find. Entered now:

- **M-D26.** Both crystallization clocks (M-A4/M-12b's and M-2's) computed subspace agreement
  against the FINAL window, whose agreement with itself is **1.0 by definition** — and then
  included that point in the curve the onset was read from. It pins the half-rise target near 1.0,
  which no real window reaches, so M-A4's clock would have read "crystallization at the last step"
  for every suite by construction; M-2's threshold rule inherits it from the other direction, since
  the reference window always clears cos² ≥ 0.9 and "the threshold was reached" would be true
  regardless of training. Fixed: the reference window is banked as a row, flagged
  `is_reference_window`, and excluded from the onset curve; the ontogeny job also refuses fewer
  than two real windows. The two runs already in flight when this landed are recorded above as
  superseded.
- **M-D27.** M-3's roster called a base *censusable* on a derivative COUNT alone, and the first run
  duly selected `moonshotai/Kimi-K2-Instruct` — a trillion-parameter MoE whose weights are ~1 TB.
  A search whose answer is "run the census on this" has to mean a census that can be run. Fixed:
  the repo's parameter total is read from the Hub, the cap is a named constant, and bases above the
  derivative floor but excluded by size are listed by name on the gate row rather than silently
  dropped.

### Finding 2 — **the defect ledger's ids collide with four arm names**

`M-D1` … `M-D5` are ARMS in this program (the Wave-0 audit arms: the summary-vs-artifact check, the
recipe-class census, the roster, the cite-verify gate). They are also the first five entries of this
defect ledger. In the middle of a page a reader cannot tell which `M-D4` is meant.

The historical numbering stays — it is referenced in commit messages that cannot be rewritten, and
renaming it would leave two conventions instead of one. What changes is that **the ambiguity is
stated wherever it can bite**: this note, and the rule that defect entries always appear inside a
`### Defect ledger` section written as `**M-D<n>.**`, while arms are always written with their
queue item, as `M-D5 (queue D5)`.

### Finding 3 — M-K1 has no S3 artifact

Correct and expected: Wave K's critic fold produced a research-directory document and no EC2 job.
The check now looks on disk as well and records such arms as `C2_document_only_arms` rather than
as unbacked completions.

---

## M-11 first run — the ladder is monotone, and two of its own gates were wrong

`results/mercator_w2`, M-11 step. Four optimizers × 2 seeds on a 4-layer 256-wide decoder,
3000 steps of wikitext-103.

| optimizer | final loss | participation ratio | adoption | haar hi |
|---|---|---|---|---|
| adam | 2.27 / 2.33 | **196.9** | 0.140 / 0.136 | 0.138 / 0.135 |
| block_adam (32) | 2.46 / 2.31 | 206.3 | 0.111 / 0.112 | 0.136 / 0.138 |
| scalar_adam | **271.8 / 163.1** | 216.8 | 0.119 / 0.122 | 0.138 / 0.135 |
| sgd | 4.00 / 3.91 | **228.1** | 0.121 / 0.130 | 0.135 / 0.135 |

The participation ratio's flat value is **n = 256** (leverage sums to k over n coordinates, so an
evenly spread subspace gives exactly n). Read against that:

> **adam 196.9 → block_adam 206.3 → scalar_adam 216.8 → sgd 228.1 → flat 256.**

Monotone in how per-coordinate the denominator is, with the rotation-equivariant optimizer
flattest. That is the direction M-Q stage 2 and M-A3 stage 2 both point in, arrived at from a third
place — a *pretrain* rather than a fine-tune.

### But two gates in this arm were wrong, and both are recorded as they fired

- **M-D31.** `m11_adam_is_spiky_at_all` gated on `participation_ratio < 1.0`. That is unreachable
  for this statistic — its floor is 1 (all leverage on one coordinate) and its flat value is n — so
  the gate read **False** on an Adam run whose PR was 197 against a flat 256, i.e. genuinely
  concentrated. The premise gate said "there is nothing for the twin to be flatter than" about a
  run in which there plainly was. Fixed: the threshold is a fraction of n, and
  `participation_fraction` is banked alongside so the number can be read without knowing n.
- **M-D32, and this one changes the reading.** `scalar_adam`'s loss is **163–272** against Adam's
  2.3: it did not train. Removing the per-coordinate denominator changes the update scale by orders
  of magnitude, and the arm ran it at Adam's learning rate. **The emergent subspace of a diverged
  run is the geometry of divergence, not of training**, so its place in the ladder is not evidence.
  Fixed: a convergence gate records any arm above 3× the reference loss as DIVERGED, marks the
  cell `VOID-instrument`, and the ladder is read over the converged arms only.

**The ladder that survives that is `adam 196.9 < block_adam 206.3 < sgd 228.1`** — three trained
arms, still monotone, still in the predicted direction. `scalar_adam` needs its own learning rate
and is a re-run, not a result.

The pre-logged refuter — *spiky structure in the equivariant twin* — does not fire: SGD is the
flattest arm measured. But that reading rests on the corrected scale, so it is stated with the
correction rather than banked on the gate that fired.

---

## M-A4 and M-12b first run — two readings survive the contaminated clock, and one of them is a negative

`results/mercator_ontogeny`, OLMo-2-0425-1B, 267 step revisions, 8 frames.

### The contamination is confirmed, exactly as D26 predicted

Crystallization curve (mean cos² of the window's bottom-32 against the FINAL window's):

    195000 → 0.0623    391000 → 0.1360    586926 → 0.1672    960000 → 0.2930    1338679 → 1.0000

That last point is the reference window compared with itself. The half-rise target is therefore
0.531, reached nowhere but there, so **the crystallization clock reads "at the last window" by
construction** and both arms' headline — *clock A predates crystallization* — is trivially true and
is **not a finding**. Superseded by the re-run, as recorded before these numbers were seen.

### Reading that survives: the sink's activation traffic is real, and its timing is not specific

Sink-coordinate activation share on fixed inputs, per checkpoint (isotropic level = 32/2048 =
0.0156):

| step | 0 | 12000 | 23852 | 390000 | 770000 | 1150000 | 1530000 | 1907359 |
|---|---|---|---|---|---|---|---|---|
| **core32** | 0.0163 | 0.1133 | 0.1145 | 0.1022 | 0.1003 | 0.1210 | 0.1206 | 0.1163 |
| topenergy32 | 0.0153 | **0.3078** | 0.3096 | 0.2638 | 0.2715 | 0.3028 | 0.3088 | 0.3076 |
| haar32_s0/s1/s2 | ~0.0155 | ~0.0150 | ~0.0147 | ~0.0150 | ~0.0148 | ~0.0146 | ~0.0148 | ~0.0152 |

The sink carries **7× the isotropic activation share**, and the three Haar controls never leave
the isotropic level at any checkpoint — so the traffic is real and it is not what any 32-dimensional
subspace would show.

**But the structured control kills the timing claim.** The plain top-32 energy coordinates carry
nearly **three times more** traffic than the sink and rise at the same checkpoint. The gate
`a4_timing_is_not_shared_with_top_energy_coordinates` **FAILS**: core head start 1081076 steps
against topenergy's 1081511 — indistinguishable. Whatever this arm timed, it timed "the coordinates
that carry the most activation energy", not "the sink" specifically.

That reading is **uncontaminated by D26**, because both clock-A curves are compared to the *same*
clock B, so the bias cancels in the difference. It is the Haar-only version of this arm that would
have looked like a result; the structured control is what makes it a measurement. (House rule:
structured control, not just Haar.)

### Reading that survives: induction heads form very early

Max prefix-matching score per checkpoint: **0.036 at step 0 → 0.928 by step 12000**, then flat
(0.923–0.939) for the remaining 1.9M steps. Induction is finished inside the first 0.6% of
training.

### Defect ledger

- **M-D33.** Both second clocks had already saturated by frame 2. `pick_frames` spaces evenly over
  the revision INDEX and OLMo's revisions are roughly linear in step, so an 8-frame grid over 1.9M
  steps puts its second frame at 12000 — and sink traffic goes 0.016 → 0.113 and prefix-matching
  0.036 → 0.928 across that one interval, with no resolution inside it. The onset numbers are
  honest about this (`grid_resolution` 12000 on the row) but a clock with one usable interval is
  not a clock. Fixed: `log_frames` spaces by STEP NUMBER, and the re-run takes 12 frames.

---

## M-4 curve, corrected — the two recipes give the relation OPPOSITE SIGNS

`results/mercator_m4d`. Erosion is instantaneous, so the deliverable is the level reading: Spearman
of write traffic against retention at the last duration, computed with and without `core32`.

| recipe | ρ with core32 | ρ **without** core32 | traffic range (no core) | retention range (no core) |
|---|---|---|---|---|
| code | −0.738 | **−0.607** | 0.0153 – 0.1236 | 0.541 – 0.591 |
| wikitext | +0.143 | **+0.714** | 0.0153 – 0.1824 | 0.546 – 0.591 |

**The same relation comes out −0.61 on one recipe and +0.71 on the other.** More write traffic
erodes a stamp faster under the code recipe and *protects* it under wikitext. There is no
consistent traffic–erosion relation, and the pre-registered gate
`m4_monotone_traffic_erosion_relation` reads **False**, which is the refuter of the engineering
deliverable firing.

### Defect ledger

- **M-D34.** The leave-core-out gate I added an hour earlier tested `|ρ| ≥ 0.6` — magnitude only.
  It **passed** on the wikitext recipe's +0.714, i.e. it certified "the relation survives" on a
  result that is the relation *reversed*. A gate that cannot fail in the direction that matters is
  the house's named failure mode and I walked straight into it while adding a check meant to
  prevent exactly this class of error. Fixed: the gate requires `ρ ≤ −0.6`, and the recipes with
  the wrong sign are named on the row.

The reading that survives all of this is the confound arm's, not the curve's: **core32 retains
0.828 against a haar band of [0.661, 0.668] at a tenth of the edit scale**, with every other bank
inside a 0.043-wide window. The subspace effect is real at small amplitude. What does not exist is
the smooth traffic→erosion curve the arm was chartered to deliver.

---

## The Wave-2 instance terminated without writing STATUS, and I cannot say why

`mercator_w2` ran M-11 to completion (18 min, artifacts banked) and got four cells into M-10 before
the instance shut down at 14:20, 32 minutes after launch. The job log ends **cleanly** — no
traceback, no OOM message, no budget expiry — on the line after a successful incremental S3 upload:

    [M-10] none  scalar_adam  s1338 loss=24.9553 ...
    upload: /work/out/M-10/atlas.jsonl to s3://.../results/mercator_w2/atlas.jsonl

EC2 reports `shutting-down / User initiated`, which is what an in-instance `shutdown -h now`
produces — `run_job.sh`'s teardown trap. But the trap did not write a terminal `STATUS`, so
`pg reconcile` still reads the run as RUNNING. The budget was 600 minutes and the reaper deadline
610; neither was near.

**I do not know what killed it.** Candidates I can neither confirm nor rule out from the banked
evidence: a kernel OOM that left no log line, an instance-level fault, or an interaction between
the in-job `aws s3 sync` and the teardown. Guessing would be worse than saying so, so it is
recorded as an open item: **if the M-10 re-run dies at a similar point, that is the signal to dig,
and if it does not, this stays unexplained rather than becoming a story.**

What the incident did establish is that the crash-safety added earlier works — M-10's rows through
four cells survived an instance that wrote no STATUS — and it exposed a real bug in that machinery:

- **M-D35.** `s3_sync_incremental` synced a step's `out/` directory straight to the run's prefix,
  so inside a pipeline every step's files land on top of one another at the prefix root; M-10's
  partial atlas appeared at `results/mercator_w2/atlas.jsonl` rather than under `out/M-10/`, and a
  second step would have overwritten the first's. Fixed: the helper mirrors the path the teardown
  uses.

---

## M-B1 — the output side is avoided too, and hardest exactly where the input side is

`results/mercator_b1_narrow`, all **90/90** narrow-type cells banked (q/k/v/o/down_proj × 18
layers), 24 fine-tunes streamed. Smoke, memory and completeness gates all pass.

Row-side (output-side) avoidance ratio — the bottom-32 row subspace's share of the consensus Gram's
energy over the flat expectation, so **1.0 is "no avoidance"** — and the coordinate spikiness of the
row bank against its Haar twins, both averaged over 18 layers:

| type | avoidance ratio | core/haar leverage_max |
|---|---|---|
| **q_proj** | **0.0255** | **24.4** |
| o_proj | 0.1136 | 14.8 |
| k_proj | 0.1693 | 3.9 |
| down_proj | 0.2063 | 21.7 |
| v_proj | 0.3535 | 2.7 |

Every type avoids, and q_proj avoids **39× below flat** — the same type the input-side work has
been scoped to all along (ERLANGEN's H_repelled, M-Q's gauge scope). The row bank is also strongly
spiky in coordinates for q_proj, o_proj and down_proj (14–24× the Haar leverage maximum) and
barely spiky for k_proj and v_proj.

### What this does NOT yet answer, stated plainly

M-B1's pre-logged direction is that the row space carries "a second, **distinct** suppressed
subspace — not merely the input-side spectrum re-read". This run measured the row side thoroughly
and **did not compare it to the input side at all**, so the distinctness half is unaddressed.

And the obvious comparison is not available: for a reader like q_proj the input space is the
residual stream while the output space is the head-structured query space, so a principal-angle
comparison between the two banks would be a category error dressed as a measurement — they are
different spaces that happen to share a dimension.

The comparison that IS defined, named here so the follow-up is specified rather than gestured at:
**does row-side avoidance track input-side avoidance across the 90 cells?** If the row bottom-32
were the input spectrum re-read, the two ratios would move together cell by cell; if they do not,
the row side carries information the input side does not. That needs the input-side per-cell
avoidance from the house census beside these 90 numbers, and it is a CPU-only analysis on banked
artifacts.

The wide types (gate_proj, up_proj, m = 16384) are a separate run at ~10 min per cell, still owed.

---

## M-C8 — the observatory, released

`results/mercator_wpa/out/M-C8`. A release arm: no refuter, and the deliverable is the packaged
artifact with its manifest.

| root | derivatives found | adapter | merge | declared-full | undeclared | enumeration cutoff |
|---|---|---|---|---|---|---|
| google/paligemma-3b-pt-224 | 337 | 257 | 0 | **5** | 80 | no |
| google/gemma-2b | 564 | 249 | 9 | 163 | 256 | **reached** |
| google/gemma-2-2b | 509 | 65 | 11 | 275 | 170 | **reached** |

Family tree: **1448 edges**, 38 of them at generation 2. Eight basis cards published, each with the
"what it is NOT" line. Two roots hit the enumeration cap and are named on the gate row, because a
scan without its cutoff is a claim about the Hub rather than a snapshot of it.

One number is worth pulling out. PaliGemma-3b-pt-224 has **five** derivatives that *declare*
themselves full fine-tunes, and the census routinely accepts **24** by shape validation — 80 more
declare nothing at all. That is M-D4's lesson in the zoo's own numbers: absence of a tag is absence
of evidence, and an arm that counted "declared full" as "is full" would have reported this base as
having no family.

---

## Two launch-infrastructure defects that were costing the whole queue

Four prefixes had a `steps.json` on S3 and no instance for over an hour. The launch logs said why.

- **M-D38.** `mercator_launch.sh` execs `pg run` **without `--detach`**, so it watches the job to
  completion. The queue driver therefore serialized on job *completion* rather than on *launch*:
  twelve queued items meant twelve sequential job-lifetimes, and most of the queue never started
  while the G quota sat half idle. `MERCATOR_DETACH=1` returns after the launch. Completion
  handling was already `pg reconcile` plus the launchd heartbeat, which is where the never-miss
  rule puts it — the watch was doing nothing the reconciler does not do, at the cost of the queue.
  With it fixed, two instances launched inside four minutes and the G quota went to 32/32.
- **M-D39.** Launches were stamping **`dirty`**. `pg run` tars the working tree, so a job launched
  while `infra/` has uncommitted edits ships code that its recorded commit does not contain. The
  stamp discloses `dirty: true`, which makes the row honest and the run **still unreproducible**.
  Background drivers hit this constantly because they fire while editing is in progress, so the
  launcher now REFUSES a dirty `infra/` or `scripts/` rather than relying on my habit of committing
  first.

Also folded: seven ad-hoc queue files with competing drivers became one ordered list of the twelve
remaining jobs. Ten driver processes were alive at once, each retrying its own head-of-list — the
exact thing the driver was written to replace, reintroduced by me one file at a time.

---

## An audit of jobs that had not launched yet, and what it found

The last several defects were all caught *after* a launch, by reading a failure. So before the
next batch went out I read the queued-but-unlaunched jobs looking for the classes that had already
bitten: a gate that cannot fire, a control that is not matched, a saturated statistic, an
unreachable threshold. It found one, and the one it found was load-bearing.

### M-D40 — the format was priced against an incumbent it could not lose to

M-6 and M-C3 both gate on beating an "own-SVD incumbent": an fp16 backbone plus a rank-r SVD of
each delta. The format's own backbone is quantized to **4 bits**. So the ratio is
`0.305` at one fine-tune — a 3.3x win banked before the stable block does any work at all — and
the gate cannot fail. It was measuring 4-bit-vs-fp16 quantization wearing the format's name. Both
jobs carried a note claiming capability was "matched by construction"; only the *motion file* was
matched, and the backbone, where all the bytes are, was not.

The first fix inverted the defect instead of removing it. Against a **same-bits** backbone the
format is strictly *dearer* — it adds the vault A and the shared basis on top of an identical
quantized bulk — by 2.6% to 11% at every rank, so `is the format cheaper?` now could not **pass**.
Flooring the affordable rank then leaves a sub-one-rank remainder that fails a `ratio <= 1` test at
every rung too. Three gates in a row that could only land one way.

What adjudicates is an **equal-bytes** comparison: spend the format's surplus on the incumbent's
motion rank and measure both capabilities *there*.

| arm | format rank | rank the same bytes buy the incumbent |
|---|---|---|
| M-6 (8 fine-tunes) | 8 / 16 / 32 / 64 / 128 | 12 / 20 / 36 / 68 / 132 |
| M-C3 (1 fine-tune, 18 layers sharing) | 4 / 8 / 16 / 32 / 64 / 128 | 37 / 41 / 49 / 65 / 97 / 161 |

The format now wins only if the vault's exact action on the stable block is worth more than the
extra rank it gave up to pay for itself. The byte side is settled by construction with the rounding
slack handed to the *incumbent*, so a format win is the conservative direction; capability decides,
and **ties go to the incumbent**. Both readout polarities are covered, because M-6 reads a task
loss and M-C3 a task score, and a sign error would have read every comparison backwards.

M-C3's own r=4 row is the number to keep: the incumbent buys **rank 37** for what the format
spends at rank 4. That is the real question the arm was always asking and had never posed.

### M-D41 — an OOM that arrived as a bare SIGKILL

M-B1-distinct asked for five matrix types at once. Both Grams for every cell are live
simultaneously, and `down_proj`'s input Gram is 16384² float64 = **2.1 GB per layer**, 39 GB across
18, on a 32 GB box. `STATUS exit=137` and nothing in the log. The job now computes the footprint
from the shapes it has just loaded and refuses a list it cannot hold, naming the type:

| group | types | both Grams, 18 layers |
|---|---|---|
| attention | q, k, v, o | 3.6 GB |
| MLP | gate / up / down, each alone | 39.3 GB each |

Split into four pipeline steps on one 128 GB box.

### M-D42 — a flat loss that was never shown to be about the damage

M-G's ceiling — a full 75M-parameter q_proj fine-tune — recovered **nothing**, so headroom was 0
and every recovered fraction was 0/0; the run died on the atlas NaN assert deep inside the reader
sweep, an hour in. The logs say why, and it is not the ceiling being weak:

```
ceiling_qproj step  50/300 loss=26.07     core32/r4 step  50/300 loss=26.02
ceiling_qproj step 300/300 loss=28.44     core32/r4 step 300/300 loss=25.50
```

The loss never descends, for the ceiling and every reader alike. Uniform-random cross-entropy on
this vocabulary is ≈12.4 nats, so ≈26 is *confidently wrong*, not hard. And a flat loss on a broken
model is indistinguishable from a flat loss on a broken objective — unless the objective is
exercised on a model that already works. It never was.

So the objective is now probed on the **intact** shell before anything is re-shelled, gated on both
the loss magnitude and its descent, and either failure is VOID-instrument rather than a result
about repair. The ceiling must then beat the floor with *separated* intervals before the sweep
spends an hour filling in a denominator that does not exist. Scores are still banked for a task
whose ceiling failed — they are measurements either way — but no fraction of nothing is written.

Which of the two it is, the re-run will say. That is the point of splitting them.

### M-D43 — a dose grid that reads as log-spaced and is not

M-5's `KEEP_FRACTIONS = (0.001, 0.01, 0.05, 0.2)` has ratios 10, 5, 4. `check_dose_grid` refused it
at second zero and took the whole four-step Wave-P-b pipeline down with it, **0/4 steps done**. The
grid is now `geomspace(0.001, 0.2, 4)`, true by construction rather than by eye.

The durable half is local, because a grid is a constant in the source and can be checked before a
launch exists. Guessing which constants are grids by *name* was the first attempt and it mis-fired
immediately on M-AB's `GAIN_LADDER`, a plotting ladder that never reaches the check. So the check
reads the constant at the call site, consults an explicit registry for the seven jobs that parse
theirs from argparse, and names the three that compute theirs from measured data at runtime. A job
that fits none of those **fails** the check rather than being skipped — that is what keeps the
registry current. Each grid is checked with the job's own kwargs; M-E3 asks for `min_doses=3`
deliberately, and a check that ignored that would have failed a grid that is fine.

### One claim of mine that was wrong

I had recorded M-B1's narrow half as complete "90/90". Checking the artifact rather than the note:
`mercator_b1d` holds **18 cells, down_proj only**, and `STATUS exit=137` — it was an OOM-killed
partial. The completed narrow run is a *different prefix*, `mercator_b1_narrow`, `exit=0`. The
conclusion survives; the pointer I gave for it did not.

A sweep of every MERCATOR prefix on S3 also turned up eight with no terminal STATUS at all, which
`pg reconcile` does not surface because they are no longer registered: four superseded M-B1
attempts, `mercator_e2` (died mid-run after its dataset build), `mercator_w0c` (aborted on a
`huggingface_hub.constants` attribute error since fixed), and `mercator_w2b`/`w2c` (staged, never
launched). All four live ones are back in the queue.

---

## The probe answered its question, and then exposed what was underneath it

### M-D48 — the ceiling was a hundred times weaker than the readers it was bounding

The M-D42 objective probe was built to separate "the objective is broken" from "the damage is
real". On the intact shell it read:

```
[M-G] objective probe on intact: loss 3.0476 -> 2.5736 (+15.6% over 40 steps)
```

Loss 3.05, well under the ≈12.4 uniform-random reference, falling 15.6% in 40 steps. **The
objective is sound**, so the ≈26 flat loss in the earlier run belonged to the re-shelled model and
the damage is real. That is the discrimination the probe existed to make, and it made it in 40
steps for a few GPU-minutes.

The same log then showed the defect the probe was not looking for. The ceiling trained `q_proj` at
`--ft-lr 1e-5`; the **readers train at `--lr 1e-3`**. The ceiling was a hundred times weaker than
the arm it was supposed to upper-bound. Of course it recovered nothing — and that read as "the
damage is unrepairable" when all it ever showed was that this particular fine-tune was barely
trained. The headroom gate added in M-D42 was right to fire; the number it fired on was not a fact
about the re-shell.

The ceiling is now a **ladder** — `q_proj@1e-5`, `q_proj@1e-3`, all-attention`@1e-3` — climbing
until a rung beats the floor with separated intervals. Every rung is banked with its loss
trajectory, so *how much repair capacity the damage needs* becomes a measurement rather than an
assumption, and the original weak point stays on the record beside the rungs that bound it.

### M-D49 — a KL between two different vocabularies

M-D45's newline fix held: teacher perplexity 27.84, every text block located, the run reached the
loss. There it hit `257216` against `257153`. PaliGemma pads its output layer past the tokens the
tokenizer actually has, and the student was built from `len(tok)`. A KL is defined only when both
distributions live over the same index set, and those padded slots carry teacher mass — slicing
them off would have silently renormalised the target rather than fixing anything. The student is
now built over the teacher's logit width, asserted to span the tokenizer.

### M-D50 — two instances in one prefix, by a door the D20 refusal did not cover

`pg ps` showed two instances tagged `results/mercator_wpb2`: one 0.60h in, one 0.02h in. The
used-prefix refusal written for D20 checks for a **STATUS**, and a job that is merely *slow* has no
STATUS yet — so the retrying driver launched a second instance into the prefix of a job that was
running perfectly well. The same data loss as D20 (two instances writing one atlas, last writer
wins), arriving by a different door.

`job.log` is the marker that closes it: `run_job.sh` streams it from the moment the instance boots,
so a prefix that was merely *staged* does not have one. The refusal covers in-flight and
died-without-STATUS and never a fresh launch, and it lives in the launcher rather than only the
driver because any path can hit it. The younger duplicate was killed and the 0.60h run kept.

Also split the queue **by quota bucket**. One ordered list blocks on the wrong resource: `w0c2`
wants the 16-vCPU Standard quota that `b1d2` is holding, and every g6e row sat behind it waiting
for a CPU box that could not exist yet. Two drivers drawing on different quotas do not race —
unlike the ten same-bucket drivers folded together earlier, which did. On restart the split lanes
skipped all five in-flight prefixes and went straight to fresh work.

---

## Collected: M-10, the ontogeny clocks, and three arms that ran before their dependency

### M-10 — both gates fail

`m10_a_switch_gets_the_block_adopted` and `m10_adoption_rises_as_the_denominator_coarsens` both
FAIL. Neither switch got the sanctioned block adopted, and adoption did not rise as the denominator
coarsened. Recorded as decided, not void — the arm ran, its refuters were named in advance, and
they fired.

### M-A4 / M-12b — the clocks are ordered, the grid cannot say so

The M-D33 log-spacing fix worked: nothing saturates by frame 2 any more. The numbers:

| clock | onset (steps) | grid resolution there |
|---|---|---|
| induction (sink traffic) | **658** | 700 |
| crystallization | **189,003** | **248,074** |

Separation 188,345 steps against a 248,074-step checkpoint interval — **0.76 grid units**. The
frozen gate recorded VOID-INSTRUMENT and it was right: a separation smaller than one grid step is
the resolution of the grid, not a property of the model.

The ordering *looks* robust — 658 against a crossing bracketed in [176,926, 425,000] — and that is
exactly why the gate must not be reread to say so. Rereading a frozen rule after seeing which way
it fell is the one move this program does not make. The gate stays as written; the grid gets
finer. `allenai/OLMo-2-0425-1B` publishes 217 step revisions, **25 of them inside that bracket at
10,000-step spacing**, so a refinement pass drops the resolution at the crossing from 248,074 to
about 35,000 — five times finer than the separation under test. The first pass locates, the second
resolves. Re-queued.

One number worth keeping from the same run: core sink traffic rises to **0.0710** against Haar
twins at **0.0145–0.0162** — but the top-energy structured control reaches **0.3076**, four times
the core. The Haar twins cannot tell "the sink fills up" from "activations grow"; the structured
control can, and on this reading it is winning. `a4_core_traffic_exceeds_matched_random` passes
against the twins and that is all it says.

### Three arms ran before the thing they depend on

M-9b, M-C4 and M-7 all returned a single gate: `*_any_foreign_base_had_banks` FAIL,
**COVERAGE-IMPOSSIBLE**. All three read foreign-base banks that the re-census has not published
yet, because the re-census failed on M-D44 and its re-run is still in flight. The arms behaved
correctly — they recorded coverage-impossible instead of inventing a result — but queueing them
ahead of their own dependency was my error, not theirs. They are held until `mercator_recensus2`
lands rather than being re-queued blind.

### M-D54 — a candidate that passes the census and cannot be loaded

M-C1 scores each derivative's perplexity, so it loads the whole model. It died **17 of 24
fine-tunes in** on a repo whose `multi_modal_projector.linear.weight` is [2048, 768] against PG1's
[2048, 1152] — a different vision tower. The header preflight could not see it: it checks the
decoder matrices a census *reads*, and this checkpoint's decoder was fine. Two questions were being
conflated — "are the matrices I measure the right shape" and "can this checkpoint be instantiated
at all". The preflight now matches a small set of loadability tails against the base as well, so a
768-wide tower is a recorded rejection before any weights move rather than a crash after seventeen
models have been downloaded and scored.

Seventeen usable rows did come back before it died, and they are consistent: `log_damage` spans
-0.025 to +0.205 across the roster, `sink_leak` sits in 0.013–0.017 for every model but one, and
`pixelprose_vlm_caps_100k` is the exception at sink_leak 0.0028 with highway 0.1751 — an order of
magnitude off the pack on both. Not a result yet; the re-run will say whether it survives.

---

## M-E2 passed every gate, and the numbers say do not bank it

M-E2 finished clean after three fixes (M-D45 newline, M-D49 vocabulary, and the run itself). All
four gates PASS, including the pre-logged refuter — sink-activation matching reached student
perplexity **186,124** against twins at 235,251 and 236,971, and beat even the dense hidden
objective at 209,965. Then the per-objective detail:

| objective | width | loss_first | loss_final | student ppl | improvement over init |
|---|---|---|---|---|---|
| logits | 257,216 | 9.989 | 3.333 | **632.7** | 0.997 |
| hidden | 2,048 | 0.944 | 0.359 | 209,965 | 0.143 |
| sink32 | 32 | **16.588** | 0.837 | 186,124 | 0.241 |
| twin32_s0 | 32 | 0.865 | 0.284 | 235,251 | 0.040 |
| twin32_s1 | 32 | 0.939 | 0.325 | 236,971 | 0.033 |

**sink32's loss starts eighteen times higher than either twin's.** That is not initialisation
noise. The sink subspace is *selected* for carrying the teacher's activation energy, so a raw MSE
inside it is large exactly where the same MSE inside a random 32-dim twin is small. Every arm uses
one learning rate, and under a fixed learning rate loss scale IS effective learning rate. So the
arm was partly measuring how big each subspace is rather than how much each teaches, and "sink
beats twin" follows from the sink being the high-energy subspace by construction. The arm's own
header promises "equal budget means equal everything except the loss" — the loss *scale* was the
thing that was not equal.

This is the α-scale confound wearing new clothes, and it is the reason the epistemics rule says a
finding that is elegant deserves harder scrutiny rather than a victory lap. The gate fired the way
the hypothesis wanted, which is precisely when to look at the inputs.

Each activation objective now divides by the teacher's own energy in its own subspace, so all of
them optimise a RELATIVE error — "match the teacher to within x% of what is there to match". The
denominator does not depend on the student, so it rescales the loss without moving its minimum,
and the energies are banked as `teacher_subspace_energy` so the normalisation is auditable rather
than merely applied. Re-queued.

**Separately, and independent of the confound:** every activation objective leaves the student
unusable. The best of them sits at perplexity 186,124 against a teacher at **27.84**, while the
logits control reaches 632.7 from an init of 245,127. Whatever ordering survives the rescaling, it
is an ordering among objectives that do not teach — and the arm's positive control is the only
thing in the table that does.

### Correction: M-D58 was not a confound. Adam had already absorbed it.

The entry above argues that sink32's 18x larger starting loss gave it 18x more effective learning
rate under a fixed lr. **That is wrong, and the arm trains with `torch.optim.AdamW(params,
lr=a.lr)` at the default `eps=1e-8`.** Adam divides by `sqrt(v_hat)`, so multiplying a loss by a
constant multiplies `m` by c and `v` by c^2 and leaves the update unchanged. Measured on a
64x64 quadratic with the same optimizer arithmetic:

| loss scaled by | final unscaled MSE | ratio to x1 |
|---|---|---|
| x1.0 | 0.91675466 | 1.000000 |
| x18.0 | 0.91675279 | **0.999998** |
| x0.1 | 0.91677250 | 1.000019 |

The invariance only breaks at a large epsilon — at `eps=1e-3` the 18x arm lands 5% apart — and
M-E2 is nowhere near that regime. I proposed a mechanism without checking whether the optimizer
already cancels it, which is the same error the epistemics rule names: a confident narrative that
was never taken back to the artifact.

**What the numbers say once read correctly.** The right comparison is each objective's residual as
a fraction of where it started, and it is not close:

| objective | loss_first | loss_final | residual fraction |
|---|---|---|---|
| hidden | 0.944 | 0.359 | 0.380 |
| sink32 | 16.588 | 0.837 | **0.051** |
| twin32_s0 | 0.865 | 0.284 | 0.328 |
| twin32_s1 | 0.939 | 0.325 | 0.346 |

The student matches the teacher to **5% of the available energy inside the sink subspace** and only
to 33–38% inside a random one or across the dense hidden state, and the downstream readout orders
the same way (186k < 210k < 235k/237k). M-E2's pre-logged refuter did not fire, and it did not fire
for a reason that survives the optimizer.

The normalisation committed above is **kept, and relabelled**: it is a comparability and reporting
improvement — it makes "residual fraction" the number the loss history reports directly, and banks
`teacher_subspace_energy` so the difference in subspace scale is on the record — not a correction
to a biased measurement. The re-run stands for the auditable energies, not to rescue the result.

**The caveat that does survive is the absolute one**, and it is the one that matters for the bar:
the best activation objective leaves the student at perplexity 186,124 against a teacher at 27.84,
while the logits control reaches 632.7. Sink-matching beats its twins by a wide and real margin, in
a regime where none of these objectives produce a usable model.

---

## M-G, decided — and the ceiling ladder was the whole difference

The fourth run of M-G is the first that measures anything, and the ladder settled M-D48 on the
spot:

```
ceiling rung ceiling_q_proj@1e-05: loss 31.4525 -> 23.3600, beats floor {coco: False, vqav2: False}
ceiling rung ceiling_q_proj@0.001: loss 35.0041 -> 10.2732, beats floor {coco: True,  vqav2: True}
```

The original ceiling — q_proj at lr 1e-5, the setting that produced two "the damage is
unrepairable" runs — recovers nothing. The **same 75M parameters at the readers' own learning rate**
drive the loss from 35.0 to 10.3 and recover vqav2 to **0.1198** against a floor of 0.0000. The
damage was always repairable; the ceiling was a hundred times under-trained, and that is all the
earlier verdict ever showed.

Gates, all four reference points now valid:

| gate | result |
|---|---|
| `g_objective_descends_on_intact` | PASS (3.05 → 2.57, +15.6%) |
| `g_reshell_actually_lost_the_faculty` | PASS |
| `g_damage_is_repairable_at_all` | PASS (rung 2) |
| `g_readers_beat_the_floor_{vqav2,coco}` | **FAIL** |
| `g_core_readers_beat_twin_readers_{vqav2,coco}` | **FAIL** |

**The pre-logged refuter fired.** Every bank reader — core32, anti32, complement32, topsigma32 and
all three Haar twins — at every rank from 4 to 32, scores exactly **0.0000** on both tasks. A full
q_proj fine-tune repairs; a rank-≤32 update inside any 32-dimensional bank repairs nothing. That is
a statement about the capacity the repair needs, not about the core being special.

### The task readout is at its floor, and the reader losses are not

Forty cells all reading exactly 0.0000 is a floor, not a gradient: an exact-match readout has no
resolution below "gets the answer right", so it cannot separate a reader that nearly repairs from
one that does nothing. The reader training losses were collected and can. At rank 32, final loss:

| bank | final loss (r=32) |
|---|---|
| core32 | **14.11** |
| anti32 | 14.53 |
| topsigma32 | 16.53 |
| complement32 | 24.96 |
| haar32_s0 | 28.17 |

Two things follow, and the second matters more than the first. The structured banks admit roughly a
**two-fold better fit** to the repair objective than a random or leftover one — invisible to the
gates, which saw 0.0000 everywhere. But `core32` (14.11) and `anti32` (14.53) are effectively tied,
and `anti32` is the OPPOSITE end of the consensus spectrum, with `topsigma32` — the plain
top-energy control — close behind at 16.53. The ordering is *structured-and-energetic* against
*random-and-leftover*, not *core* against *everything else*.

So the graded signal, read honestly, argues **against** core-specificity rather than for it. It is
recorded as an observation and a successor question, not as a result: it was not pre-registered,
the gates that were pre-registered fired the other way, and a comparison found after unblinding is
a hypothesis. `repair_reader_final_loss` is now banked by the job so a successor can test it
properly instead of re-deriving it from a log.

---

## Wave 0's roster arms, decided

`mercator_w0c2` completed all three of its steps — the first Wave-0 pipeline to finish since the
`huggingface_hub.constants` abort.

**M-V — PASS.** Four VLA bases probed, **two qualify** for the shortlist: `openvla/openvla-7b` and
`lerobot/smolvla_base` (the other two, `physical-intelligence/fast` and
`openvla/openvla-7b-prismatic`, do not).

**M-D4 — PASS, and it unparks W0-10.** Five bases reach the criterion of ≥2 models in the rarest
DECLARED recipe class: `google/gemma-2b`, `meta-llama/Llama-3.2-3B`, `Qwen/Qwen2.5-3B`,
`mistralai/Mistral-7B-v0.3`, `google/gemma-7b`.

**M-D3 — COVERAGE-IMPOSSIBLE, exactly as its refuter pre-registered.** 45 repos probed, 44
discovered, and **zero** carry candidate training logs. The refuter reads "spike times unpredicted
at the pre-set margin; pivot: logs genuinely absent → COVERAGE-IMPOSSIBLE with evidence", and the
evidence is the probe itself. The arm did not fail to answer its question; the public record cannot
answer it.

One defect fixed on the way past: the outcome was computed and written into the atlas flags and the
result body, but **not onto the gate**. The report and the critic read `gates.json`, so M-D3 would
have been tallied as an undecided FAIL rather than as the coverage verdict it was designed to
reach. `gates.record` now carries the stamp.

---

## M-E2 reproduces under matched scales, and the control it lacks is the one that matters

The normalised re-run (`mercator_e2d`) confirms the correction. Every activation objective now
starts near 1.0, and the result is unchanged:

| objective | first | final | residual | student ppl |
|---|---|---|---|---|
| logits | 9.989 | 3.333 | 0.334 | **632.7** |
| hidden | 1.124 | 0.431 | 0.384 | 206,441 |
| sink32 | 1.008 | **0.053** | **0.053** | 182,000 |
| twin32_s0 | 1.143 | 0.407 | 0.356 | 235,101 |
| twin32_s1 | 1.133 | 0.425 | 0.375 | 236,730 |

The two runs differ **only** in loss scaling and land within 2% on every objective — Adam's scale
invariance demonstrated on the arm itself rather than on a 64×64 quadratic. The pre-logged refuter
did not fire.

**The banked energies then expose the real gap**, which is not the one I chased:

```
teacher energy in hidden     = 0.84917      (mean per element over 2048 dims)
teacher energy in sink32     = 16.56475
teacher energy in twin32_s0  = 0.79534
teacher energy in twin32_s1  = 0.82277
```

The sink subspace holds **twenty times** a Haar twin's teacher activation energy, and about twenty
times the per-element mean of the entire hidden state. A Haar draw is not big anywhere, so these
runs cannot separate *"the sink is where the teacher keeps what matters"* from *"any 32 high-energy
coordinates would do"*. M-G met exactly this question one arm earlier and answered it
uncomfortably: its top-energy control fitted nearly as well as the core, and `core32` tied
`anti32`.

So the top-32 coordinates by mean squared teacher activation now enter as a first-class objective
with their own gate, per the standing house rule that a structured control is not optional. It is
recorded **beside** the pre-logged twin comparison, not folded into it: the twin gate is what M-E2
registered, and this is an addition rather than a reinterpretation. If `topenergy32` matches
`sink32`, the arm's practical claim survives (32 floats per token still beat 2048) and its
*mechanistic* claim does not.

### Three more defects, one per failing arm

- **M-D62 (M-C7)** — the N ladder samples telemetry every N steps, so at 400 steps the N=64 rung
  yields 7 samples against a detector needing 8, and the sweep aborted with three rungs already
  measured. Sample count follows from (steps, N) alone, so it is now checked at second zero with a
  message naming the number to set. Requeued at 1024 rather than the bare minimum 512.
- **M-D63 (M-A5)** — the suite filter matches "spatial"/"object" against each episode's task
  string, but LIBERO task strings are instructions ("pick up the black bowl…") and the suite lives
  in the environment. It matched nothing. M-A5 never needed the discovery/confirmation split —
  that is CTRLIFACE's firewall — so it now runs unfiltered and says so.
- **M-D64 (M-D2)** — `dictionary_learning` imports `wandb` at module top even with
  `use_wandb=False`; the first run died on it having already harvested 33,023 training and 8,256
  evaluation activations. The existing `ensure_wandb()` shim now runs at second zero.

---

## M-E2's structured control: the sink survives the harder test

`mercator_e2e` ran the top-energy control specified before it. The result is the strictly harder
comparison and the sink still wins:

| objective | teacher energy | residual | student ppl |
|---|---|---|---|
| logits | — | 0.334 | **632.7** |
| **sink32** | 16.56 | **0.053** | **182,000** |
| topenergy32 | **30.22** | 0.133 | 196,001 |
| hidden | 0.849 | 0.384 | 206,441 |
| twin32_s0 | 0.795 | 0.356 | 235,101 |
| twin32_s1 | 0.823 | 0.375 | 236,730 |

The top-energy control carries **nearly twice the sink's teacher energy** (30.22 against 16.56) —
it is a *bigger* subspace by the very quantity that made the Haar comparison suspect — and it still
fits 2.5× worse (0.133 against 0.053) and teaches worse (196,001 against 182,000). **Energy alone
does not explain the result.** The dense 2048-dimensional hidden state also loses to both 32-dim
structured subspaces, so the bottleneck helps and *which* bottleneck matters.

Status, stated precisely: the pre-logged refuter (sink ≤ twins) did not fire. The top-energy gate
was **specified before the run that tested it** but after seeing the twin comparison — an
out-of-sample test of an added control, which is stronger than a post-hoc reading and weaker than a
pre-registration. And the absolute caveat is unchanged: 182,000 against a teacher at 27.84. This is
an ordering among objectives that do not teach.

One thing not to conflate: M-G's `topsigma32` is a WEIGHT-space bank (top singular directions of
the base matrix); M-E2's `topenergy32` is an ACTIVATION-space coordinate set. They are different
controls and the two arms disagree — M-G's structured control nearly matched the core, M-E2's does
not. Whether that is a weight-vs-activation distinction or an arm-specific artifact is open.

---

## M-2: crystallization does not replicate, and that is the result

M-2 asked whether W0-9's crystallization finding — measured on **one suite at one size** — holds
across families. The pre-registered gate recorded COVERAGE-IMPOSSIBLE, correctly: cross-family
variance needs at least two families to produce a fraction, and only one did. But the coverage
literal undersells what was measured. The banked per-layer curves:

| suite | layer 0 | mid layer | last layer |
|---|---|---|---|
| pythia-1b | **0.9368** ✓ | 0.5366 | 0.6962 |
| pythia-410m | 0.8524 | 0.6586 | 0.3164 |
| OLMo-2-0425-1B | **0.1307** | 0.4005 | 0.2197 |
| OLMo-2-1124-7B | **0.0242** | 0.4588 | 0.3213 |

Max self-agreement reached, against a frozen threshold of 0.9. **One cell of twelve crosses it.**
This is not a near miss that a finer frame grid would rescue: the OLMo cells top out between 0.02
and 0.46, and the layer that crystallizes in pythia-1b (layer 0, 0.94) is the *worst* cell in both
OLMo suites (0.13 and 0.02).

So the honest statement is stronger and less comfortable than "coverage impossible": under W0-9's
own definition, at W0-9's own threshold, **crystallization is a property of the suite it was found
in.** The threshold stays frozen — lowering it after seeing which way the cells fell is the move
this program does not make — and the near-miss diagnostic is what turns the coverage verdict into a
finding rather than a shrug.

This has teeth beyond M-2. M-A4 and M-12b time an induction clock against a *crystallization*
curve, and their refinement run is in flight on OLMo-2-0425-1B — the suite whose layer-0 agreement
tops out at 0.13. Whatever those clocks separate, it is not the thing pythia-1b layer 0 does. That
is a successor question the ontogeny arms now inherit, and it was invisible until a second family
was measured. Premature unification is the house failure mode, and crystallization was an elegant
finding from a single suite.

---

## M-A4 / M-12b refined: the clocks separate, and the separation is not about the sink

The refinement pass did exactly what it was built to do. Grid resolution at the crossing fell from
248,074 steps to **25,000**, and the separation went from 0.76 grid units to **12.15**:

| | coarse run | refined run |
|---|---|---|
| induction onset | 658 | **651** steps |
| crystallization onset | 189,003 | **304,476** steps |
| grid resolution there | 248,074 | **25,000** |
| separation in grid units | 0.76 → VOID | **12.15 → PASS** |

`ontogeny_clocks_are_separable` and `ontogeny_clock_a_predates_crystallization` both PASS on M-A4
and on M-12b. Induction precedes the agreement rise by a factor of about 470, and it is now
resolved by twelve grid steps rather than three quarters of one. The first pass located, the second
resolved, and the frozen gate adjudicated both times without being touched.

**And then the structured control killed the interesting reading.**

```
a4_timing_is_not_shared_with_top_energy_coordinates:  FAIL
    core_separation      303825.1332250992
    topenergy_separation 303819.7835085364
    grid_resolution      25000.0
```

The two head starts differ by **5.35 steps out of 303,825** — 0.0018%, on a grid that cannot
resolve anything finer than 25,000. The sink's head start and the plain top-energy coordinates'
head start are the same number. Whatever the induction clock is timing, it is not specific to the
consensus subspace.

The traffic gate says the same thing from the other side. It passes — core 0.1044 against Haar
twins at 0.0145–0.0162 — but the structured control sits at **0.3076**, three times the core. The
Haar comparison certifies only that the sink is not an arbitrary subspace; the top-energy control
carries more traffic and shares its timing exactly.

### A pattern across arms, and the one arm that resists it

Stated because it is now visible in three places, and flagged as a *hypothesis* rather than banked,
because premature unification is this program's named failure mode:

| arm | structured control | result |
|---|---|---|
| M-A4 | top-energy coordinates | timing identical to 0.002%; traffic 3x the core |
| M-G | `topsigma32` weight bank | reader fit 16.53 against core 14.11 — and `anti32` ties the core at 14.53 |
| M-2 | (second family) | crystallization reaches threshold in 1 of 12 cells |
| **M-E2** | top-energy coordinates | **control has 1.8x the energy and still fits 2.5x worse** |

Three arms say the sink results reduce to "high-activation-energy coordinates" once a control that
is *also big* is present. M-E2 is the counterexample and it is not a weak one: its control carries
nearly twice the sink's energy and loses on both fitting and teaching.

The distinction that might reconcile them is that M-E2 asks a *functional* question — can a student
learn from this subspace — while M-A4 and M-G ask *when does energy arrive* and *how well can a
low-rank update fit here*. It is also possible M-E2 is the artifact. Either way it is a successor
question, not a conclusion, and the arms that fired their structured controls fired them the way
the refuters were written.

---

## M-D2: three gates pass, and the numbers underneath point the other way

M-D2 (SAE feature drift by frame) completed with all three gates PASS — the dictionary
reconstructs (FVU 0.4372 against a 0.5 threshold), and the core frame sits outside the matched
random band on both readings. The per-bank drift shares:

| frame | drift share |
|---|---|
| **anti32** | **0.2127** |
| core32 | 0.1818 |
| topsigma32 | 0.1585 |
| bottomsigma32 | 0.1272 |
| haar32_s0 | 0.1177 |
| haar32_s1 | 0.1165 |
| complement32 | 0.1150 |
| haar32_s2 | 0.1149 |

The core beats every Haar twin and beats the top-σ structured control — and **`anti32` beats the
core**, by more than the core beats `topsigma32`. `anti32` is the opposite end of the same
spectrum. That is the third arm in which the core's own mirror image scores at least as well as the
core (M-G's reader losses had `core32` 14.11 against `anti32` 14.53; here it is 0.1818 against
0.2127, and the mirror wins).

**And the energy-normalised reading points down, not up.** Per unit of energy the core sits at
**3.83 against a twin band of [7.25, 7.27]** — outside the band, on the LOW side. Per unit of
activation change it holds, the core accounts for *less* feature drift than a random frame of the
same dimension. The gate is two-sided by design and its note says so, but the boolean alone reads
as support for whichever direction the reader came in expecting, so the direction is now a recorded
field (M-D69, the same shape as M-D34's magnitude-only correlation gate).

Read together with M-A4, M-G and M-2, the account that fits the data so far is not "the consensus
core is special". It is closer to: **the extreme ends of the consensus spectrum — both of them —
are where the activation energy and the change live, and the bottom end is not privileged over the
top.** That is a hypothesis with three supporting arms and one live counterexample (M-E2), written
down here so a successor tests it rather than rediscovering it.

---

## Wave 2 completed all five switches, and three of them measured nothing

`mercator_w2b4` ran M-B2 through M-B6 to completion. The log says the same thing ten times:

```
[M-B2] reference s1337: loss=2.3394 sink coords [0, 0, 0, 0]
[M-B3] reference s1337: loss=2.3141 sink coords [0, 0, 0, 0]
[M-B4] reference s1338: loss=2.2755 sink coords [0, 0, 0, 0]
...
```

**No coordinate, in any layer, of any seed, of any arm, exceeded the spike criterion.** The Wave-2
substrate is a 4-layer, 256-wide model trained a few thousand steps, and it grows no spiky sink at
all.

M-B2 (evict the core), M-B3 (distillation inheritance) and M-B4 (core transplant) all compare SETS
of sink coordinates. Comparing two empty sets gives a Jaccard of 0.0 against a chance level of
0.0 — and all three recorded that as their refuter **firing**:

| arm | reported | actually |
|---|---|---|
| M-B2 | FAIL — eviction does not move the sink | empty vs empty |
| M-B3 | FAIL — student does not inherit coordinates | empty vs empty |
| M-B4 | FAIL — transplant does not persist | empty vs empty |

A decided negative where nothing was measured is worse than a crash, because a crash does not enter
the ledger. There is now a substrate gate before any coordinate-set comparison, and the three arms
record VOID-INSTRUMENT instead (M-D71).

That the substrate grows no sink is itself worth having. It is consistent with M-2 — crystallization
reaching threshold in 1 of 12 cells across two families — and it says every sink-INTERVENTION arm
in Wave 2 is untestable at this scale. That is a coverage fact about the wave, not a null about the
hypotheses, and scaling the substrate is the successor question.

**Two arms do not depend on sink coordinates and stand:**

- **M-B5 PASSES with a large effect.** Curriculum order changes the loss: quality-late reaches
  **1.283 / 1.098** against quality-early's **2.318 / 2.194** across two seeds. Roughly half the
  loss, from reordering the same tokens.
- **M-B6 sits at chance.** Per-batch gradient-sink attribution gives shares of 0.0654–0.0667 for
  both batch classes, p = 0.193 and 0.401. No batch class drives the sink more than the shuffled
  null — measured on the subspace rather than on coordinates, so this one is a real null.

### Three more instrument defects, same family

- **M-D72** — the re-census cleared a 15/15 census of Qwen2.5-3B and then died on
  `recensus_verticality: NaN`. `shared_coordinate_fraction` correctly returns NaN when a layer has
  no spiky coordinates; `verticality` averaged the NaNs in. Undefined pairs are now counted and
  excluded, exactly as M-D71 handles an empty sink set.
- **M-D73** — the re-census positive control's gate was `bool(per_type)`: a non-empty dict. It
  could not fail, on the one base where failing is the point. It now requires a defined verticality.
- **M-D74** — M-A5 reached torch inductor, which shells out to gcc for `cuda_utils.c` and needs
  `Python.h` the AMI does not carry. Installing headers would be wrong twice over: this arm
  measures realized motion, and a compiled kernel may reassociate the arithmetic that produces it.
  It runs eager now, like the rest of the program.

---

## M-A5 ran, and both its gates matter

Six iterations to get the regime probe onto real data (M-D63 suite filter, M-D68 loader tuple,
M-D70 pre-processor, M-D74 inductor). It then ran:

```
supervised reference: 600 steps, motion 3.0282; target = 3.0282
flow_matching  600 steps motion 1.9633 (target 3.0282, reached False) core=0.00812 anti=0.11660
reinforce      281 steps motion 3.0610 (target 3.0282, reached True)  core=0.00635 anti=0.13596
```

`a5_regimes_reached_matched_motion` is **VOID-INSTRUMENT**: flow-matching moved 1.96 against a
target of 3.03 inside its 600-step cap, so the three regimes did not move the same distance.
Requeued at 2000 steps.

The second gate reported PASS — and it was reading the runs the first gate had just invalidated. A
share comparison across regimes that moved different distances is not a matched comparison, and the
verdict now propagates onto the comparison gate rather than sitting two rows away for a reader to
join up (M-D75).

**What the shares say, subject to that caveat.** Core share by regime: flow-matching 0.00812,
reinforce 0.00635, supervised 0.00707 — against the supervised twin band of **[0.01521, 0.01601]**.
Every regime, including supervised itself, puts LESS of its motion in the core than a random
32-dim subspace does. And `anti` takes 0.117–0.136, an order of magnitude above core.

That is the fourth arm in which the bottom end of the consensus spectrum comes in below its
matched-random control while the top end runs far above it:

| arm | core vs twins | anti / top-end |
|---|---|---|
| M-D2 (per unit energy) | 3.83 vs band [7.25, 7.27] — **below** | anti32 0.213 > core32 0.182 |
| M-A4 | passes vs Haar (0.104 vs 0.015) | top-energy 0.308, 3x core; timing identical |
| M-G | core 14.11 ≈ anti 14.53 | topsigma 16.53 close behind |
| M-A5 | 0.0071 vs band [0.0152, 0.0160] — **below** | anti 0.117–0.136 |

Read plainly, the bottom-of-spectrum subspace is not where the motion, the drift, or the energy
concentrates — its mirror is. The one arm pushing the other way remains M-E2, where a control with
1.8x the sink's energy still fits 2.5x worse. Recorded as the standing tension, not resolved.

---

## Wave P: four practical arms, and the clearest diagnostic-vs-practical split yet

`mercator_wpa4` and `mercator_wpb4` both completed their measurements and then crashed writing
them down (M-D76, M-D77 — a one-element control sample and a key I renamed in M-D40 and missed in
a closeout line). The science is in the logs and is worth having.

### M-5 — the concentration is real and exploiting it makes things worse

| gate | result |
|---|---|
| `m5_sink_energy_share_is_elevated` | **PASS** — sink energy ratio **11.46, 11.84, 13.98, 12.71** against a flat expectation of 1.0 |
| `m5_index_cost_is_amortised` | PASS — index payload 669 ints, 6.6e-05 to 0.013 steps |
| `m5_sink_exclusion_beats_naive_and_random_at_some_bandwidth` | **FAIL at every bandwidth** |

Gradient energy really is 11–14× concentrated in the sink columns. And excluding those columns
from the compressed payload makes the result **worse than naive top-k and worse than excluding a
random column set of the same size**: at keep=0.001, task loss 3.0934 (sink-excluded) against
3.0798 (random-excluded) and 3.0697 (naive). Every bandwidth, same ordering.

This is the cleanest statement the program has produced of a distinction it keeps running into: a
diagnostic quantity can be strongly, reproducibly elevated and carry no practical lever. The
concentration is not in dispute — it is 11–14× — and the compression scheme built on it loses to
doing nothing clever.

### M-C7 — the detector does not discriminate

`c7_sampled_telemetry_detects_the_drift` FAILS, and the reason is in the false-positive column, not
the power column: at N=1 power is 1.00 and the **false-positive rate is also 1.00** — it fires on
every control run too. Excess power over the whole ladder is 0.00–0.25, and
`cheapest_usable_n` is null. A detector that fires on everything detects nothing.

### M-6 — the format wins the byte-matched comparison, on a ladder the gate voids

`m6_format_is_cheaper_at_matched_capability` **PASSES**: capability gain positive at every rank
(0.0244–0.0253 lower task loss than the byte-matched incumbent). That is the comparison M-D40 was
built to make honest, and the format wins it.

But `m6_ladder_reaches_the_true_finetune` is **VOID-INSTRUMENT** with a relative gap of **-0.394** —
the decoded model at r=128 is *better* on the task than the fine-tune it is supposed to be
reconstructing. The ladder does not bracket the thing it prices, so the frozen gate voids the run
regardless of the byte comparison passing. Recorded as void; the overshoot is its own question.

### M-C3 — VOID-readout, and the byte-matched incumbent bites

Both readout-validity gates fail, and on power rather than on effect: vqav2 base 0.578
[0.464, 0.698] against fine-tune 0.667 [0.557, 0.771]; coco base 0.388 [0.293, 0.470] against
0.579 [0.457, 0.667]. The fine-tunes are ahead on the point estimate both times and the intervals
overlap at **n_eval = 64**. VOID-readout is the correct record at this n; the arm is underpowered,
not refuted, and a re-run at larger n is a power fix rather than a rule change.

Where the curve was computed, M-D40's incumbent does exactly what it was built to do:

```
r=  8  coco 0.4132  incumbent(r=312) 0.5114   gain -0.098
r= 32  coco 0.5143  incumbent(r=336) 0.5106   gain +0.004
r=128  coco 0.5503  incumbent(r=432) 0.5057   gain +0.045
```

At r=8 the format's bytes buy the incumbent **rank 312**, and the incumbent wins by a wide margin.
The format only pulls ahead from r=32. Against the old fp16 incumbent every one of these rows would
have read as a win at ratio ~0.55.

---

## M-B1's distinctness half: the aggregate passes and one type fails it

`mercator_b1d4` measured all 72 attention cells and recorded its gate before dying on the same
placeholder surprise control as M-C1 (M-D79 — there were exactly two and I fixed one). The gate:

```
b1_row_side_is_distinct_from_input_side: PASS   n_cells=72
  per_type:  k_proj -0.1620   q_proj +0.4407   o_proj +0.5769   v_proj +0.9484
```

The overall correlation was cut off mid-print when the process died and comes back with the re-run.
But the per-type spread is the part worth having, and it is not uniform in the way a single number
would suggest. The arm's own frozen threshold for "these two are the same object under a transpose"
is **0.8**. `v_proj` is at **0.948** — above it. For v_proj the row-side avoidance IS the input
spectrum re-read; for k_proj the two are mildly *anti*-correlated.

So the aggregate verdict "distinct" is carried by three types out of four, and reporting only the
aggregate would hide that the claim fails outright on one of them. The re-run banks the overall
number and a 200-draw permutation null beside it; the per-type breakdown is what a successor should
read first.

---

## M-A5, valid at last — and its comparison gate could not fail

With the chase budget separated from the reference's (M-D78), all three regimes reached the same
realized motion:

| regime | steps to target | motion | core share | anti share |
|---|---|---|---|---|
| supervised | 600 (sets the target) | 3.0282 | 0.00707 | — |
| flow_matching | **1421** | 3.0337 | 0.00830 | 0.1084 |
| reinforce | **281** | 3.0610 | 0.00635 | 0.1360 |

`a5_regimes_reached_matched_motion` PASSES. Flow-matching needs 2.4× the reference's steps to move
the same distance and reinforce needs 0.47× — which is exactly why an equal budget could never work
and why two runs at 600 and 2000 steps both stalled at 65–67%.

**Then the comparison gate passed, and it could not have done otherwise.** It asks whether a
regime's core share falls outside the *supervised twin band* [0.01521, 0.01601]. Supervised's own
core share is **0.00707 — already outside that band**. The band sits where the twins are, not where
supervised is, so any regime landing anywhere near supervised satisfies it. Every regime,
supervised included, is below its own twin band, and the gate reads that as "differs from
supervised".

The pre-logged gate stays exactly as written. The comparison its refuter actually describes —
distance from supervised, judged against the twin spread as a *width* — is recorded beside it, and
on this run it discriminates instead of waving both through:

```
flow_matching  |core - core_sup| = 0.00123  vs twin spread 0.00080  -> differs
reinforce      |core - core_sup| = 0.00072  vs twin spread 0.00080  -> does NOT differ
```

So the honest reading is narrower than the gate's: flow-matching puts measurably more of its motion
in the core than supervised does at matched distance; REINFORCE does not differ from supervised at
all. And the fact that dwarfs both — every regime, including the reference, puts **less** of its
motion in the core than a random 32-dim subspace does, while `anti` takes 15–21× the core's share.

---

## Wave P-a, clean: the damage linter works, and the sink is not why

`mercator_wpa5` completed both steps.

### M-C1 — the linter forecasts damage, and drops the sink feature without losing anything

| gate | result |
|---|---|
| `c1_forecast_beats_no_model_baseline` | **PASS** — MAE **0.03492** against no-model **0.05639**, factor **1.61** (required 1.25), n=23 |
| `c1_sink_feature_carries_forecast_value` | **FAIL** — MAE without the sink feature **0.03441**, *better* than the 0.03492 with it |

The practical instrument works: leave-one-out, it predicts a fine-tune's damage 1.6× better than
knowing nothing. And removing the core32 share — the program's central object — makes the forecast
**slightly better, not worse**. The linter is real and the sink is not carrying it.

This is the same shape as M-5, one step further along. M-5 found a 14× diagnostic concentration
with no exploitable lever; M-C1 finds a working practical tool that does not need the object the
program is about.

### M-C2 — beat the rival baseline, lost to the null

| gate | result |
|---|---|
| `c2_any_model_beats_knowing_nothing` | **FAIL** — MAE 0.005041 against **0.004725** for predicting the mean |
| `c2_collision_profile_beats_norm_product` | PASS — 0.005041 against 0.005049 |

The second number is a **0.16% margin on 20 pairs**, and it is a comparison between two models that
both lose to predicting the mean. A model that loses to knowing nothing has not earned a comparison
with a rival model, so the rival gate now carries `beats_no_model_baseline` and goes
VOID-INSTRUMENT when the null wins (M-D83) — the same dependency stamp M-A5 and M-G needed.

The arm also flags `leave_one_out_is_optimistic: true` in its own note, because merge pairs share
parents. Both arms are therefore upper bounds, and the upper bound loses to the mean.

---

## Taking stock: 48 arms, and four defects in the layer that decides what gets claimed

Reconciling the arm ledger against S3 — six arms were still marked `running` after finishing —
turned up four defects in the **report**, which is worth separating from the arm defects above.
An arm defect costs a run; a report defect costs a *claim*.

| id | defect |
|---|---|
| M-D84 | the verdict came from the UNION of every prefix an arm ever wrote, so a void from a superseded run outranked a clean re-run. M-A4, M-12 and M-A5 all read VOID-INSTRUMENT while their re-runs had passed |
| M-D88 | my own fix, corrected: "latest prefix decides" is right for a re-run and wrong for an arm whose stages live in different prefixes. Each gate now resolves to its own most recent occurrence |
| M-D86 | a duplicate `"M-12"` key in the gate registry — Python keeps the last binding, so its ontogeny refuter was silently overridden by its m12c refuter. The source is now checked, and the check caught my own duplicate on the very next edit |
| M-D89 | M-3's roster read `n_params=0` for all six Muon bases, so `size_feasible` was False everywhere and "no Muon base is censusable" would have been a **failed probe** wearing a coverage verdict |

**Current state: 48 arms, 53 queue items, 0 uncovered.**

```
REFUTER-DID-NOT-FIRE      18      COVERAGE-IMPOSSIBLE        4
REFUTER-FIRED             12      VOID-readout               3
COMPLETE-NO-SINGLE-GATE    7      unmapped / incomplete      4
```

### A correction to my own ledger entry

I recorded that `mercator_m2m3` banked M-3's roster **and** census stages. It banked the roster
only — two gates, no census. The derivative counts it did read are the real constraint and they
are worth stating: Kimi-K2-Instruct **36** (but ~1T parameters), Moonlight-16B-A3B-Instruct **10**,
Moonlight-16B-A3B **8**, Pleias-350m **5**, Motif-2.6B **3**, rope-8b **0**, against a minimum of
**12**. Every Muon base small enough to census has too few derivatives; the only one with enough is
too large. That is the shape of M-3's answer, pending a roster re-run that can actually read sizes.

### Two infrastructure defects that cost wall-clock, not correctness

- **M-D90** — the M-D71 substrate gate fired correctly and then ASSERTED, aborting the five-step
  Wave-2 pipeline at step 1 and taking M-B5 and M-B6 with it. Neither touches sink coordinates;
  M-B5 had already produced a large effect. Fail-loud is for defects; VOID-INSTRUMENT is one of the
  program's own outcome literals. Those arms now write their artifact and exit 0.
- **M-D91** — the GPU lane sat idle with a single instance running while it re-attempted a prefix
  that already held a STATUS: 250 retries at 90 seconds, over six hours, on a refusal that is
  identical every time. The retry loop is for capacity contention, which clears; the launcher's
  refusals never do. The driver now reads its own REFUSED line and moves on.

---

## M-C3 powered: the format loses at low rank and wins at high, and the crossing is the result

The n_eval=256 re-run cleared both readout-validity gates — the fine-tunes now separate from the
base with non-overlapping intervals (vqav2 0.7135 [0.660, 0.764] against base 0.5573
[0.496, 0.617]; coco 0.5284 [0.466, 0.592] against 0.3509 [0.306, 0.397]). The arm is no longer
VOID-readout, and the byte-matched curve is readable:

| rank | vqav2 gain | coco gain |
|---|---|---|
| 4 | −0.0911 | −0.0748 |
| 8 | −0.0703 | −0.0508 |
| 16 | −0.0495 | −0.0166 |
| 32 | −0.0299 | **+0.0177** |
| 64 | −0.0182 | **+0.0265** |
| 128 | **+0.0013** | **+0.0177** |

**The format is worse than the byte-matched incumbent at every low rank and better at high rank**,
crossing at r=32 on coco and only at r=128 on vqav2. That crossing is the arm's actual content, and
it is invisible against the fp16 incumbent the arm shipped with, where every one of these twelve
cells reads as a win at ratio 0.55–0.60. M-D40 is what made the negative half of this curve
visible.

The practical reading is narrow and worth stating that way: at the ranks where a streaming format
is *interesting* — the first few bytes, r=4 to r=16 — spending the same bytes on a plain
quantized backbone with more motion rank beats it, by 5 to 9 accuracy points. The format's win
arrives only once the stream is long.

M-6 remains **VOID-INSTRUMENT** on the same reading as before: `m6_ladder_reaches_the_true_finetune`
fails with a relative gap of **−0.394**, the decoded model at r=128 being *better* on the task than
the fine-tune it reconstructs. Its byte comparison passes (capability gain +0.024 at every rank),
but a ladder that overshoots the thing it prices cannot price it.

### Two more, one layer under the last

- **M-D90** fixed the void path to exit 0 so the arms behind it run. **M-D92** is the line after:
  `to_parquet()` asserted "parquet column order drift: []" because an arm reaching a recorded
  outcome before adding a row leaves an empty file, and pandas gives an empty frame no columns.
  The clean exit became a pipeline abort again, one line later. The column check is about a schema
  that *changed*; an empty file has no schema to change.
- **M-D91** — the GPU lane spent hours re-attempting a prefix that already held a STATUS. The
  retry loop is for capacity contention, which clears; the launcher's refusals never do.

---

## Consolidated defect ledger, M-D37 – M-D92

The mechanical critic (C8) found the journal's defect numbering full of gaps and it was right:
nineteen defects existed only in commit messages. Commits are searchable but the journal is the
record, so the full ledger is here. Each line is the mechanism, not the symptom.

| id | arm / layer | what was wrong |
|---|---|---|
| M-D32 | M-11 | `scalar_adam` diverged (loss 163-272 against Adam's 2.3) and its emergent subspace was the geometry of divergence; a convergence gate now voids the instrument |
| M-D36 | M-G | the supervised target was guessed as `row["answer"]`, a key VQAv2 does not have, so the arm built zero batches after two task evaluations |
| M-D37 | 5 jobs | `darwin_census.resolve_key` is ambiguous on PaliGemma — SigLIP shares the decoder's key tail |
| M-D38 | launcher | `pg run` without `--detach`: the queue serialized on job completion, not launch |
| M-D39 | launcher | launches stamped `dirty`; `pg run` tars the tree, so the recorded commit lacked the shipped code |
| M-D40 | M-6, M-C3 | the format was priced against an fp16 backbone while quantizing its own to 4 bits — the gate could not fail |
| M-D41 | M-B1d | five matrix types at once needed 118 GB; arrived as a bare SIGKILL |
| M-D42 | M-G | a flat loss was read as damage without ever showing the objective could descend |
| M-D43 | M-5 | a dose grid that reads log-spaced and has ratios 10/5/4 |
| M-D44 | re-census | `complement_subspace` projected then QR'd, and QR undoes the projection |
| M-D45 | M-E2 | PaliGemma's trailing newline merges into the final token; the block anchor missed by one id |
| M-D46 | M-B2 | the corpus loop broke on the TOTAL, leaving one half 332 tokens short |
| M-D47 | M-A5 | `lerobot` imported 600 steps in, and it pins its own transformers |
| M-D48 | M-G | the ceiling trained at 1e-5 while the readers trained at 1e-3 — not a ceiling |
| M-D49 | M-E2 | KL between a 257216-wide teacher and a 257153-wide student |
| M-D50 | launcher | two instances in one prefix: the used-prefix check only saw STATUS, not a running job |
| M-D51 | M-D2 | the M-D45 newline fix was made in one job, not in the shared helper |
| M-D52 | M-C7 | a bank count globbed a cumulative cache dir and saw 126 + 90 |
| M-D53 | M-A4 | a 188k-step separation measured on a 248k-step grid |
| M-D54 | M-C1 | a checkpoint whose vision tower is 768-wide passed a decoder-only preflight |
| M-D55 | M-A5 | PaliGemma refuses a training forward without `token_type_ids` |
| M-D56 | M-B2 | a reversed eigenvector view cannot become a tensor — fixed at one of two call sites |
| M-D57 | M-B1d | the M-D54 preflight was wired into a different arm than the one that exposed it |
| M-D58 | M-E2 | **my error**: I called a loss-scale difference a confound without checking Adam absorbs it |
| M-D59 | M-G | forty cells at exactly 0.0000 is a readout floor; the reader losses were ordered |
| M-D60 | census | one NaN derivative poisoned every Gram; the failure surfaced far from the repo that caused it |
| M-D61 | census | the SigLIP tail again, at a call site I added while fixing M-D57 |
| M-D62 | M-C7 | the N ladder's top rung yielded 7 samples against a detector needing 8 |
| M-D63 | M-A5 | the LIBERO suite filter matches instructions; the suite lives in the environment |
| M-D64 | M-D2 | `wandb` imported at module top, discovered after 41k activations were harvested |
| M-D65 | M-B4 | the M-D56 stride fix applied to the evict site, not the transplant site |
| M-D66 | M-C1 | the M-D54 preflight still not wired into the arm that exposed it |
| M-D67 | M-D2 | a truncated checkpoint download after the dictionary had trained |
| M-D68 | M-A5 | `build_loader` returns a 3-tuple bound to one name |
| M-D69 | M-D2 | a two-sided band gate that never recorded which side it landed on |
| M-D70 | M-A5 | the raw LeRobot batch is not the policy's input; the pre-processor makes the language tokens |
| M-D71 | M-B2/3/4 | three arms recorded a fired refuter on a comparison of two empty sets |
| M-D72 | re-census | `verticality` averaged in the NaN that means "undefined" |
| M-D73 | re-census | the positive control's gate was `bool(dict)` — it could not fail |
| M-D74 | M-A5 | torch inductor needs `Python.h`; a compiled kernel may reassociate the motion being measured |
| M-D75 | M-A5 | a share comparison read the runs the matched-motion gate had just invalidated |
| M-D76 | M-C1 | `surprise()` given a one-element control, after all 23 fine-tunes were measured |
| M-D77 | M-C3 | a key renamed in M-D40 and missed in a closeout line |
| M-D78 | M-A5 | the reference sets the target BY running the cap, so an equal cap can never be matched |
| M-D79 | M-B1d | the second placeholder `surprise` control; I fixed one of two |
| M-D80 | queue | `while read < file` stops at the EOF it started with |
| M-D81 | M-A5 | the comparison gate tested the twins' LOCATION, so anything near supervised "differed" |
| M-D82 | queue | an empty pass is not the end either — a row appended after quiet still stranded |
| M-D83 | M-C2 | a declared win over the rival baseline while losing to the null |
| M-D84 | report | the verdict came from the union of every prefix, so a superseded void outranked a clean re-run |
| M-D85 | report | the ontogeny arms were absent from the refuter registry; the void had masked it |
| M-D86 | report | a duplicate dict key — Python keeps the last, silently |
| M-D87 | report | M-B1 had an artifact and no mapping |
| M-D88 | report | **my own M-D84 fix, corrected**: latest PREFIX is wrong for an arm whose stages span prefixes |
| M-D89 | M-3 | a size probe that returned 0 for every base would have made a failed probe look like a coverage verdict |
| M-D90 | M-B2 | a VOID is a result, not a crash — asserting it took four working arms down with it |
| M-D91 | queue | six hours retrying a refusal that is identical every time |
| M-D93 | M-3 | `probe()`'s early return built its record by listing keys, so a new field left it behind and one unresolvable repo crashed the roster at the gate |
| M-D94 | M-A4, M-12b | the frame picker pooled FOUR training trajectories — stage1 plus three stage-2 anneals, each restarting its step numbering — onto one axis |
| M-D95 | figures | the layer was missing from the series key, so three layers drew as one zig-zagging line and manufactured oscillation on top of a real discontinuity |
| M-D96 | M-C9 | the dependency gate asserted after recording itself; a recorded COVERAGE-IMPOSSIBLE is a result, fixed BEFORE launching rather than after a crash |
| M-D97 | **MY ERROR, not a defect** | I read a LOCAL-time `aws s3 ls` stamp against a UTC clock, called a 12-second-old log five hours stale, and killed a healthy census 11/16 through its base. The timeout added is defensible on its own terms; the incident was not real |
| M-D92 | atlas | an empty atlas read as column drift — and the guard exists in **three** copies, of which I fixed one |
| M-D98 | launcher | STATUS/job.log checks are time-of-check-to-time-of-use; two launches 37 s apart both passed. A CLAIM marker shrinks the window from minutes to one PUT — not a lock, and it says so |
| M-D99 | M-7, M-9b, M-C4 | the producer's S3 prefix was a consumer-side **constant**, so the launcher's own no-reuse rule made it stale by construction; an empty `s3 sync` exits 0 and three arms recorded COVERAGE-IMPOSSIBLE against banks that existed two prefixes over. Also: a reaped census streams half-written banks that look finished — completeness now comes from `recensus_partial.json` |
| M-D100 | report | a mapped refuter gate that matches nothing contributes silently; M-9b's three pre-registered cells are written through an f-string and only ONE was mapped, which would have flipped its verdict. Fixed: map all three, and WARN on every mapped gate that matched nothing |
| M-D101 | M-9b, M-C4 | `mercator_foreign` never built the two sigma twins the re-census explicitly delegated to it, so the battery ran without its STRUCTURED control. Fixed: derive `topsigma32`/`bottomsigma32` from each family's own base matrix via `H.sigma_subspaces`; verified orthonormal to 7e-15 at all three foreign shapes |
| M-D102 | launcher | the M-D98 CLAIM marker was never released when `pg run` itself failed, so one `VcpuLimitExceeded` bricked a prefix; `exec` made cleanup impossible. Fixed: a failed launch releases its own claim, a successful one keeps it |
| M-D103 | aws_pg | liveness was inferred from the job's stdout, which is silent inside a download or an eigendecomposition — a working job and a dead one produced identical silence. Fixed: `/proc` heartbeat from the supervisor, `pg liveness`, and `pg kill` REFUSING a demonstrably-working instance without `--force` |
| M-D104 | M-C4 | the gate passed on a readout invalid on 3 of 4 bases (gemma-7b at ppl 1.85e7; Qwen and Llama profiles constant to 1e-6). Fixed: recorded VOID-INSTRUMENT with a **mandatory** `void_reason`, gate arithmetic preserved as `gate_derived_verdict` |
| M-D105 | M-B1 | one unscoped gate name written once per matrix type, so two disagreeing answers tied under a single prefix and `max()` picked by dict order — the arm's verdict was drawn, not computed. Fixed: scope the gate name; report refuses to let one tied occurrence decide |
| M-D106 | aws_pg | **the M-D103 guard failed open.** `pgrep -f …/python \| head -1` matched the `timeout` wrapper, so `cpu_seconds` was pinned at 0 and a compute-bound job would classify NO-PROGRESS — the exact case the guard existed for. Fixed: select on `/proc/<pid>/comm`, and an unresolved pid classifies UNKNOWN, never NO-PROGRESS |

**The pattern worth carrying forward.** Six of these are the same mistake: M-D51, M-D56/65,
M-D57/66, M-D79, M-D80/82, M-D92 are all *"fixed the instance, missed the class"*. In each case the
mechanism was one grep away and I edited first. The habit that would have caught every one of them
is to search the tree for the symptom before writing the fix, not after the second failure.

M-D99 is the first one where I applied that habit *before* being forced to: the fix had two call
sites on the day it was written, so it went into `mercator_core` as one function rather than into
two files as two copies. That is the only reason it is not number seven.

**And a second pattern, which M-D99 is the clearest instance of.** M-D71 (three arms comparing two
empty coordinate sets), M-D90/92 (an empty atlas read as schema drift) and M-D99 (an empty sync read
as absent data) are all the same shape: **an empty result flowing into a gate that cannot tell
"nothing to measure" from "measured nothing."** In every case the artifact was well-formed, the job
exited 0, and the verdict read like a fact about the world. The check that catches this class is not
a better gate — it is requiring every gate to state its own N, and refusing to score at N=0.

Three more are worth separating because they are failures of *judgement* rather than of coverage:
M-D58 (I proposed a mechanism without checking the optimizer already cancelled it), M-D88 (I
over-corrected M-D84), and the M-3 ledger entry where I wrote that two stages had banked when one
had. Those are not caught by grep; they are caught by reading the artifact before writing the claim.

---

## M-3 answered: the Hub does not contain the natural experiment

M-3 asked whether the gradient sink appears at full strength in a **Muon-trained** base — a
natural experiment for TENANT-universality, since Muon has no per-coordinate second moment. The
answer is COVERAGE-IMPOSSIBLE, and the run that produced it can now be trusted, which took two
attempts to earn.

The first roster reported `censusable: [Kimi-K2-Instruct]` and passed its gate. Every base had
`n_params = 0` — the size probe returned nothing for all six — so the size filter was inert
(M-D89). Had that been read as an answer it would have routed the arm to census a **1-terabyte**
model. With a config fallback and an explicit unknown-size gate:

| Muon base | derivatives | parameters | censusable |
|---|---|---|---|
| moonshotai/Kimi-K2-Instruct | **36** | **1.026e12** | no — 85× the limit |
| moonshotai/Moonlight-16B-A3B-Instruct | 10 | 1.60e10 | no — too few *and* over |
| moonshotai/Moonlight-16B-A3B | 8 | 1.60e10 | no |
| PleIAs/Pleias-350m-Preview | 5 | 3.53e8 | no — too few |
| Motif-Technologies/Motif-2.6B | 3 | 2.60e9 | no — too few |
| essential-ai/rope-8b | 0 | — | repo does not resolve |

Threshold 12 derivatives, size limit 1.2e10. **The only Muon base with enough derivatives is
eighty-five times too large to census, and every base small enough has at most five.** The three
Adam references have 217–246.

`m3_no_qualifying_base_was_dropped_for_an_unknown_size` **PASSES** with real parameter counts —
which is the part that matters. It says the verdict is a fact about what the Hub contains, not a
measurement failure wearing a coverage verdict. That distinction is the whole reason M-D89 was
worth fixing rather than accepting the first roster's answer.

**M-D93**, found on the way: `probe()`'s early return for an unresolvable repo built its record by
listing keys, so adding a field to the full path left that literal behind and one nonexistent
candidate took the roster down at the gate after every base had been probed. Every derived key now
has a default at the top of the function. Same shape as the duplicate dict key in the report — a
literal kept in sync by hand, and not.

---

## M-B1's distinctness: the pooled statistic reverses its own components

The re-run banked all 72 attention cells plus the 200-draw permutation null (M-D79). The gate
PASSES — and the number it passes on should not be read as the arm's answer.

```
b1_row_side_is_distinct_from_input_side: PASS   distinct=true
  overall spearman  -0.6425
  per type:  v_proj +0.9484   o_proj +0.5769   q_proj +0.4407   k_proj -0.1620
```

**The pooled correlation is negative and three of its four components are positive.** That is a
sign reversal between the aggregate and the parts, and the cells show why:

| type | input avoidance | row avoidance |
|---|---|---|
| k_proj | 0.000 – 0.087 | 0.643 – 0.710 |
| v_proj | 0.000 – 0.080 | 0.609 – 0.757 |
| q_proj | 0.000 – 0.436 | 0.354 – 0.415 |
| o_proj | 0.124 – 0.425 | 0.378 – 0.428 |

`k_proj` and `v_proj` are the MQA types — 256×2048, rank-deficient on the input side by
construction — so they sit at *low input, high row*, while `q_proj` and `o_proj` sit at
*high input, low row*. Pooling four types whose shapes put them in opposite corners produces a
strong negative slope out of four weakly positive ones. Simpson's paradox, structural in origin.

So the arm's headline "distinct" rests on |−0.64| < 0.8, a threshold comparison against a
quantity that is an artifact of pooling. The per-type numbers are the interpretable ones, and they
say something more specific and less tidy than the gate: the row side is **distinct** from the
input side for k_proj, q_proj and o_proj, and for **v_proj it is essentially the same object**
(+0.948, above the arm's own 0.8 "same object under a transpose" threshold).

The frozen gate stays as written and its verdict stands as recorded. What goes in the ledger
beside it is that the statistic it reads is not interpretable across types of different shape, and
that the one type it would have flagged is invisible inside the pooled number. A successor should
read the per-type row first — and the figure `M-B1__input_row_avoidance_spearman.png` now draws
all four rather than the aggregate.

---

## M-B1's wide half: gate_proj's row side avoids far harder than the attention types

`mercator_b1_gate` banked all 18 gate_proj cells after about ten hours — the 16384-wide dense
eigendecomposition the instrument note warned costs O(n³) and has no cheaper path. All three gates
pass (`all_cells_banked`, `memory_budget` at 90 GB, `planted_rowspace_smoke`).

Row-side avoidance ratio by depth, where **1.0 is the null** (bottom-k energy over the flat
expectation k/m):

| L0 | L1 | L2 | L4 | L8 | L12 | L16 | **L17** |
|---|---|---|---|---|---|---|---|
| 0.061 | 0.073 | 0.072 | 0.065 | 0.054 | 0.045 | 0.041 | **0.013** |

Two things read straight off it.

**The avoidance is deep.** The bottom-32 of gate_proj's row Gram holds 1.3–7.3% of the energy a
flat spectrum would put there. Against the attention types measured in the same instrument
(`q_proj` 0.35–0.42, `o_proj` 0.38–0.43, `k_proj`/`v_proj` 0.61–0.76 on the row side), gate_proj
avoids five to fifty times harder.

**It deepens monotonically with depth**, 0.073 at L1 down to 0.041 at L16 — and then falls by a
further factor of three at **L17, the last layer, to 0.0129**. The last-layer discontinuity is not
part of the trend; it is a different regime, and it is the kind of endpoint anomaly PRAGNANZ
already logged once at rank-32.

Recorded as a measurement, not a claim. The comparison across types is between numbers produced by
one instrument on one cloud of 24 fine-tunes, which is the comparison the arm was built to make;
what it means that the MLP write path avoids its own bottom subspace this much harder than the
attention path is a successor question. `up_proj` is still running and is the check on whether this
is an MLP property or a gate_proj one.


### Correction to M-D94: it was four trajectories, not two

The re-run's own gate reports the families it dropped, and the count is worse than the entry above
says:

```
[M-A4] trajectory 'stage1-': kept 195 revisions, dropped 72 from other families
       {'stage1-': 195, 'stage2-ingredient1-': 24, 'stage2-ingredient2-': 24,
        'stage2-ingredient3-': 24}
```

OLMo-2 publishes **three** separate stage-2 anneals — ingredient1, ingredient2 and ingredient3 —
each with 24 checkpoints and each restarting its step numbering. The old axis pooled all four
families: 195 stage-1 revisions and 72 from three different annealing runs, sorted together by a
step number that means something different in each. I wrote "two families" from the frame list I
happened to look at, which showed only ingredient1; the gate that now reports every family shows
four.

That is the same error the gate was built to prevent, made one level up: I read the sample rather
than the population. The correction does not change the verdict — the axis was invalid either way,
and both clocks are already retracted pending this run — but the size of what was pooled belongs
on the record accurately.

---

## M-A4 on one trajectory: the ordering survives, the magnitude was a factor of 200 out

`mercator_ontogeny4` re-ran both clocks on `stage1-` alone (195 revisions kept, 72 dropped across
three stage-2 anneals). The verdicts hold. The numbers I reported do not.

| | contaminated axis (ontogeny3) | one trajectory (ontogeny4) |
|---|---|---|
| induction onset | **651** | **129,812** |
| crystallization onset | 304,476 | 318,747 |
| separation | 303,825 steps | 188,935 steps |
| grid resolution there | 25,000 | 80,000 |
| **separation in grid units** | **12.15** | **2.36** |

**The induction onset moved by a factor of 200.** It sat at step 651 because the early frames were
stage-2 checkpoints whose step numbering restarts — a checkpoint labelled `step1000` from a
mid-training anneal was being read as the thousandth step of pretraining. On the real trajectory
induction's half-rise is at ~130k steps.

So the claim I made two rounds ago — "induction precedes the agreement rise by a factor of about
470" — was an artifact end to end. The true ratio is **2.5** (129,812 against 318,747). The
*ordering* is unchanged and both separability gates still PASS, but at **2.36 grid units** rather
than 12.15: the contaminated axis inflated the resolution roughly fivefold on top of inflating the
onset two-hundredfold.

**The structured control still shares the timing**, which is the one conclusion the axis fix did
not touch:

```
a4_timing_is_not_shared_with_top_energy_coordinates: FAIL
    core_separation      188,935
    topenergy_separation 167,002
    grid_resolution       80,000
```

The two head starts now differ by 21,933 steps rather than by 5.35 — a real gap, and still well
inside one grid step, so the gate fails as it did before. Whatever the induction clock times, it is
not specific to the consensus subspace. `a4_core_traffic_exceeds_matched_random` also still passes
against the Haar twins (core 0.1044 against 0.0145–0.0162) while the top-energy control sits at
0.3076, three times the core.

The lesson for the ledger is not the arithmetic. Six gates passed on the contaminated axis,
including two I had just refined and reported as a clean resolution. What caught it was plotting
the sweep with every series separated and looking at the shape — the collapse at 1e4 and 6e4 that
no training curve makes. The figure was generated as a closeout deliverable, not as a check.

---

## Correction: M-D97 was my error. The re-census was not stalled and I killed a healthy job.

The entry above says the re-census "held a live instance with a frozen log for five hours". That
is false, and the mistake is entirely mine.

`aws s3 ls` renders timestamps in **LOCAL** time. This machine is CDT, UTC−5. I read

```
2026-08-16 07:25:02   job.log        <- aws s3 ls, LOCAL
2026-08-16 12:25:20 UTC (now)        <- date -u
```

and concluded a five-hour gap. The two numbers are the same instant. Confirmed against the API,
which returns UTC:

```
aws s3 ls        ->  2026-08-16 07:55:11
s3api head-object ->  2026-08-16T12:55:11+00:00
```

The log had been written **twelve seconds** before I called it five hours stale. The job was
working: 11 of 16 fine-tunes into the gemma-7b base, streaming normally, with about 1.5 hours of
budget left. **I killed it**, and threw away roughly five hours of census work — five bases
already complete — on a unit error.

What actually happened is the opposite of what I wrote: `pg reconcile` reported RUNNING for five
hours because the job *was* running. The registry was right and I overrode it.

**The code change stands; the reasoning for it does not.** `HF_HUB_DOWNLOAD_TIMEOUT=60` plus a
bounded retry is defensible on its own terms — a stalled shard genuinely can hang
`snapshot_download`, and a hang genuinely raises nothing for a retry to catch — but nothing in this
program has yet demonstrated that failure, and M-D97's evidence for it was a timezone mistake. The
ledger entry is corrected to say so rather than leaving a fabricated incident as the justification.

**The rule that would have caught it**, and which the next reader should take: never use
`aws s3 ls` timestamps to reason about staleness. Use `s3api head-object --query LastModified`,
which returns UTC, or compare against `date` in the same zone. A monitoring check that is wrong
about *when* is worse than no check, because it licenses destructive action.

The deeper error is one I have made before in this session and named at M-D58: I proposed a
mechanism and acted on it without verifying the observation underneath. There the optimizer
already cancelled the effect I claimed; here the clock never showed what I read off it. Both times
the artifact was one command away.

---

## Both ontogeny clocks, decided on one trajectory

`mercator_ontogeny4` finished. Both arms pass all their gates on `stage1-` alone, and the two
induction clocks are different objects that both precede crystallization:

| arm | induction object | onset | grid | crystallization | separation |
|---|---|---|---|---|---|
| M-12b | induction-head prefix matching | **5,159** | 9,700 | 318,747 | 313,588 = **7.84 grid units** |
| M-A4 | sink activation traffic | **129,812** | 80,000 | 318,747 | 188,935 = **2.36 grid units** |

Both `ontogeny_clocks_are_separable` and `ontogeny_clock_a_predates_crystallization` PASS on each,
and `ontogeny_frames_are_one_trajectory` PASSES on both. Induction-head formation is the earlier
and better-resolved of the two: prefix matching reaches half-rise at about 5k steps, sink traffic
at about 130k, and the subspace-agreement curve at about 319k.

**The structured control still refuses M-A4 its interpretation.** `a4_timing_is_not_shared_with_
top_energy_coordinates` FAILS on the clean axis as it did on the contaminated one: core separation
188,935 against top-energy 167,002, a gap of 21,933 well inside the 80,000-step grid, with
top-energy traffic at 0.3076 against the core's 0.1044. Whatever the sink-traffic clock times, the
plain top-energy coordinates do it at the same moment and three times harder.

That is the fifth arm where a structured control takes the result away from the core, and the
count now stands: M-A4, M-D2, M-G, M-A5 and M-2 against M-E2 alone the other way.

**Ledger: 48 arms, 53 queue items, 0 uncovered, 0 incomplete.** One arm in flight — M-B1, whose
`up_proj` row-Grams and `b1d5` wide steps are still computing.

---

## Correction: the cross-arm tally was wrong, and the largest effect in the program favours the core

I have written "five arms where a structured control takes the result away from the core, against
M-E2 alone the other way" four times. I never verified it against the artifacts — I assembled it
from the arms I had most recently read. A script that pulls every banked gate carrying BOTH a core
value and a structured control found the omission in seconds.

**M-A3's `a3b_scalar_denominator_releases_core`.** Replace Adam's per-coordinate denominator with
one scalar per matrix, and measure how much each bank's delivery changes:

| bank | delivery ratio |
|---|---|
| **core32** | **27.69** |
| bottomsigma32 | 2.18 |
| topsigma32 | 1.60 |
| anti32 | 1.18 |
| haar32_s0 | 1.05 |
| haar32_s2 | 0.95 |
| haar32_s1 | 0.94 |
| complement32 | 0.83 |

The core is released **27.7×** while every other bank in the battery — including both structured
controls — sits between 0.83 and 2.18. That is a 13–33× separation from its nearest control, and
the gate's own note names the confound it rules out: *"a rule that raises delivery everywhere has
not released the CORE, it has changed the step size."* It did not raise delivery everywhere.

This is the largest single effect MERCATOR has produced, it sits on the GRAD register rather than
ATLAS, and it is exactly the gradient-sink mechanism: the core is the subspace Adam's
per-coordinate second moment suppresses, and scalarising the denominator releases it.

### The corrected tally

| direction | arms |
|---|---|
| **core is specific** | **M-A3** (27.7× against a 0.83–2.18 battery), **M-E2** (sink beats a control carrying 1.8× its energy) |
| **control matches or beats the core** | M-A4 / M-12 (timing shared to within one grid step, top-energy traffic 3× the core), M-D2 (`anti32` 0.213 above `core32` 0.182; core below the twin band per unit energy), M-G (topsigma 16.53 near core 14.11, `anti32` ties it), M-A5 (core 0.0071 below its own twin band [0.0152, 0.0160]) |

Two for, four against — not one against five. I also miscounted M-2 as evidence in this tally: it
tests whether *crystallization* replicates across families, which is a different question from
whether the core is distinguishable from a structured control, and it does not belong in either
column.

The methodological point is the one that keeps recurring. This is the third time in this session I
have asserted something without taking it back to the artifact — M-D58 (a mechanism the optimizer
already cancelled), M-D97 (a stall that was a timezone error), and now a tally I never counted.
Each was one command away from being checked. The pattern is not carelessness about *facts*; it is
carelessness about *summaries*, which is harder to notice because a summary feels like something I
already verified when I first wrote it.

---

## M-B1's wide half complete: two MLP projections that disagree everywhere and agree at L17

`mercator_b1_up` banked all 18 up_proj cells (gates `all_cells_banked` and `memory_budget` both
PASS, 38.65 GB of Grams against a 90 GB budget). With gate_proj already done, the two 16384-wide
MLP write paths can be compared cell by cell. Row-side avoidance ratio, **null = 1.0**:

| layer | gate_proj | up_proj |
|---|---|---|
| L0 | 0.0611 | 0.0405 |
| L1 | 0.0728 | — |
| L6 | 0.0597 | **0.0231** |
| L14 | 0.045516 | 0.034453 |
| L15 | 0.046079 | 0.038019 |
| L16 | 0.041016 | 0.033137 |
| **L17** | **0.012912** | **0.012908** |

**The two disagree through the whole stack and land on the same number at the last layer.**
gate_proj falls monotonically from 0.073 at L1; up_proj dips to 0.023 at L6 and climbs back to
0.038 by L15. At L14–L16 they are 25–30% apart. At L17 they differ by **0.000004 — three parts in
ten thousand.**

These are two independently accumulated 16384×16384 row Grams, over the same 24-fine-tune cloud but
on different matrices, each reduced by its own dense eigendecomposition. Agreement to four decimal
places at exactly one layer is not a rounding artifact and not a floor — 0.0129 is the *lowest*
value either profile reaches, so nothing is clipping.

Two readings, and I do not have the evidence to choose:

* **A shared constraint at the output boundary.** The last decoder layer writes into a residual
  stream that goes straight to the final norm and the unembedding. If that coupling dominates both
  matrices' row structure at L17, the avoidance it produces would be a property of the boundary
  rather than of either projection.
* **A shared artifact.** If one derivative's ΔW dominates the L17 Gram for both — a fine-tune that
  moved the last layer far more than the rest — both would inherit its spectrum, and the agreement
  would say nothing about the model.

The discriminator is cheap and stated here so it is not lost: recompute L17 for both types with
each derivative held out in turn. If the agreement survives leave-one-out it is structural; if one
repo carries it, it is that repo. Recorded as a successor question, not a finding. Premature
unification is this program's named failure mode, and "two different matrices agree to four
decimals" is exactly the kind of elegance that has been wrong here before.

---

## M-D99 — three arms recorded COVERAGE-IMPOSSIBLE against a dependency that existed

M-7, M-9b and M-C4 each ran a job, synced their re-census banks, found **zero files**, and recorded
`COVERAGE-IMPOSSIBLE` with the honest-sounding reason *"no re-census banks for this base."* All
three were reading `results/mercator_recensus/out/banks`. The banks they wanted were being written,
at that moment, to `results/mercator_recensus6/out/banks`.

The prefix was a module constant in two files:

```python
RECENSUS_S3 = "results/mercator_recensus/out/banks"   # mercator_foreign.py, mercator_m7.py
```

**The constant does not merely go stale — it goes stale by construction, and the launcher's own
safety rule is the mechanism.** `mercator_launch.sh` refuses to relaunch into a prefix that already
holds a `STATUS` (the M-D20 data-loss rule, and it is right). So a dependency that has to be retried
*cannot* reuse its name: recensus → recensus2 → … → recensus6. Every retry moves the producer, and
nothing moves the consumer. A rule that protects the producer's artifacts silently invalidates every
consumer that spells the producer's location.

The failure mode is the bad kind. `aws s3 sync` of a prefix with no objects **succeeds**, exit 0,
zero files. There is no error anywhere. The arm then writes a verdict that reads like a finding
about the world — *this base could not be censused* — when it is a fact about a string.

Fixed:

* `--banks-s3` on both consumers, a comma-list, defaulting to the old constant.
* The logic lives **once**, in `M.load_recensus_banks()`. Two copies is how the six
  fixed-the-instance-missed-the-class repeats this session happened; this one had two call sites on
  the day it was written, so it went into `mercator_core` immediately.
* Each prefix syncs into its own subdirectory and a filename found in two prefixes is **asserted**,
  not resolved by precedence. These files are not interchangeable across runs: the census roster is
  a live Hub query, so two re-census runs of one base can sum over different derivative sets and
  write different eigenvectors under identical names. Last-sync-wins would mix two Grams.

### The second defect, found while fixing the first

A census that the reaper kills leaves banks on S3 that **look complete**. `run_job.sh` streams `out/`
every 30 s, so the `.npy` files of a base that was half-processed are already uploaded, and nothing
in the file listing distinguishes them from a finished base. A consumer reading bare file presence
would report a result for a base whose Gram was never finished.

`recensus_partial.json` is written only *after* `census_one` returns, so it — not the files — is the
completeness signal. Both consumers now read it and drop any base that is not in it. This is not
hypothetical: `mercator_recensus6` has a 600-minute budget, five bases, and is on base 2 at 5.1 h. It
**will** be reaped mid-base.

### What this cost, and what it does not change

Three arms carry a verdict produced by a string bug. They are re-runnable and are being re-run. The
verdict distribution in the completion report changes only if the re-runs land, and the re-runs are
recorded as superseding, not as corrections to a number.

Worth stating plainly: the coverage table said **0 uncovered** the whole time. It was counting
whether every queue item had a recorded outcome, which was true. "Every item has an outcome" and
"no outcome is an artifact of the harness" are different claims, and only the first one was ever
checked mechanically.

## M-C4's answerability is decided by census ORDER, not census budget

While re-running the three arms I checked what M-C4 actually needs, and the gate reduces to one
line in `mercator_foreign.py`:

```python
def fam(b):
    return b.split("/")[0]          # the HF org
```

The census roster is `google/gemma-2b`, `meta-llama/Llama-3.2-3B`, `Qwen/Qwen2.5-3B`,
`mistralai/Mistral-7B-v0.3`, `google/gemma-7b` — so the **only** within-family pair in the entire
roster is `gemma-2b` + `gemma-7b`, which are bases **1 and 5**. The census walks its bases in order
under a wall-clock budget. The one pair that makes the arm answerable at all is the pair a truncated
census is guaranteed to miss.

With bases 1–3 banked, `within` is empty, `across` has three pairs, and the gate records
COVERAGE-IMPOSSIBLE — correctly, and for a reason that has nothing to do with the science. The arm
would have looked budget-limited when it was **order**-limited.

So `mercator_recensus7` was launched on `google/gemma-7b` alone (`r7i.2xlarge`, CPU — the re-census
touches no CUDA — which also keeps the G quota free for the GPU arms). One base, chosen because it
is the one that changes what can be asked. It cannot collide with `recensus6`, which will never
reach base 5.

Note on the positive control: `recensus7` does not run `google/gemma-2b`, so its
`POSITIVE_CONTROL` block is skipped. `recensus6` runs that control on the same commit and the same
code path, and that is what licenses `recensus7`'s output. Stated here rather than left implicit,
because a skipped control that nobody writes down is a control that was never run.

I am not changing `fam()`. Splitting on the HF org is a weak proxy for a model family — same-family
repos under different orgs would be misread — but it is the frozen definition, it is correct for
this particular roster, and rewriting an instrument's rule while its arm is undecided is the
post-unblind rule swap this program does not do.

### The re-run plan, written down before the dependencies land

M-7 and M-9b need only bases 1–3 (`gemma-2b` ✓ banked, `Llama-3.2-3B`, `Qwen2.5-3B`), all from
`recensus6`. M-C4 additionally needs `gemma-7b` from `recensus7`, and it must be launched with that
base named explicitly — the module's default `--bases` is the three foreign bases, which contain no
within-family pair, so accepting the default would reproduce the COVERAGE-IMPOSSIBLE for a third
time from a different cause:

```
M-7    --banks-s3 results/mercator_recensus6/out/banks
M-9b   --banks-s3 results/mercator_recensus6/out/banks
M-C4   --banks-s3 results/mercator_recensus6/out/banks,results/mercator_recensus7/out/banks
       --bases meta-llama/Llama-3.2-3B,Qwen/Qwen2.5-3B,google/gemma-2b,google/gemma-7b
```

Each arm drops, on its own, any base whose census did not return. So an arm launched before its
census finishes does not produce a wrong answer — it produces a narrower one, and says which bases
it dropped and why.

### Preflight on the M-D99 fix, against the real prefix rather than a mock

The fix that matters is the one whose failure mode is silence, so `load_recensus_banks` was run
against live S3 before it could cost a GPU run:

```
[banks] results/mercator_recensus6/out/banks: 133 files indexed,
        complete bases ['google/gemma-2b', 'meta-llama/Llama-3.2-3B']
    google/gemma-2b          63 files   =  9 cells x 7
    meta-llama/Llama-3.2-3B  70 files   = 10 cells x 7
```

Seven files per cell is the full battery (`core32`, `anti32`, `complement32`, three Haar draws) plus
`spike_coords`, and the counts divide exactly, so no cell is half-written. The layer counts are the
census's own stride — `range(0, n_layers, n_layers // 8)` gives 9 for gemma-2b's 18 and 10 for
Llama's 28. Both bases appear in `recensus_partial.json`, which is what makes them usable rather
than merely present.

The three launch argument strings were also parsed through each module's real `main()`, because a
comma-list that silently arrives as one string is exactly the class of bug that put these arms here
in the first place. All three resolve as intended, including M-C4's two-prefix `--banks-s3` and its
four-base roster.

This is the check the original defect never got: the old constant was never exercised against S3
until an arm ran on a GPU and reported a scientific verdict.

### The class sweep for M-D99, run before being forced to

The stated habit is to search the tree for the symptom *before* writing the fix. Every MERCATOR
module that reads another run's prefix:

| module | dependency | status |
|---|---|---|
| `mercator_foreign.py` | `results/mercator_recensus/out/banks` | **broken** — the M-D99 instance |
| `mercator_m7.py` | `results/mercator_recensus/out/banks` | **broken** — the M-D99 instance |
| `mercator_c9.py` | `results/mercator_gb/out/M-G_result.json` | clean |
| `mercator_a2.py` | `results/mercator_preflight3/…/anchors.json` | clean |
| `mercator_anchors.py` | `darwin/darwin_figs2/atlas.parquet` | clean |

`mercator_c9`'s constant is the more alarming-looking of the three: `results/mercator_gb` holds only
a STATUS, a log and a **zero-byte** atlas — it is an aborted run, and `out/M-G_result.json` does not
exist there. It did not matter, because `--mg-result` is a CLI argument and the queue row overrides
it with `results/mercator_gf`, M-G's actual deciding prefix. Same for `mercator_a2`, whose
`--anchors-s3` default does resolve (21 KB of anchors on `preflight3`).

**So the pattern was already right in three modules out of five, and the two that departed from it
are exactly the two that failed.** The fix was not a new idea; it was a regression back to a
convention this codebase already had.

The sharper difference is what each does with nothing:

```python
mercator_anchors.py:  assert len(df) > 0, f"{ATLAS_S3} is empty"
mercator_anchors.py:  assert len(d), f"no rows for arm={arm} statistic={statistic}"
mercator_foreign.py:  # (no assertion — zero files became a scientific verdict)
```

The three clean modules all **assert** on an empty dependency. The two broken ones treated an empty
dependency as an observation about the world. That is the whole of M-D99, and it is the same
sentence as critic check C9: *a gate that looked at nothing must say so, not score.*

### C9 will keep reporting six findings, and that is correct

`scripts/mercator_critic.py` returns non-zero for as long as those six gate rows exist, because the
rows are **banked** — the recording sites are fixed, but a `gates.json` already on S3 cannot change
without re-running the arm, and re-running five arms to enrich gate provenance is not worth the GPU.

I deliberately did not add a suppression list. A "known and accepted" file is how a check stops
being read, and the finding is true: those six artifacts cannot state what they looked at. The right
resolution is that the next run of each arm clears it by itself.

`C9_gates_with_a_boolean` moves (325 → 329) as the report cache pulls new prefixes; the count of
findings is the number to watch, not the denominator.

### The b1d5 reaper race, and why the answer was a launch and not a kill

`mercator_b1d5` is a four-step pipeline — distinctness for the attention types, then `down_proj`,
`gate_proj`, `up_proj`, 23 fine-tunes each. Steps 1 and 2 are `ok`; step 3 is running at 18/23; step
4 has not started.

The arithmetic, with both clocks in UTC because that is the mistake this session already made
(M-D97):

```
launch                 2026-08-16T06:56:52Z    (budget 900 min)
reaper                 2026-08-16T22:06:52Z
now                    2026-08-16T19:39:08Z    -> 2.45 h left
step 3 remaining        5 fine-tunes
step 4 total           23 fine-tunes
```

Even on the optimistic rate — total units done divided by elapsed, about 5.6 min per (type,
fine-tune) — step 3 needs ~28 min and step 4 needs ~2.1 h, which is 2.6 h against 2.45 h available.
On the rate actually observed between the last two polls (one fine-tune per ~50 min) step 4 is not
close. **Step 4 will be reaped.**

There were three options and only one of them is allowed. Killing the job to relaunch it wider is
what cost a healthy census five hours earlier today. Extending the budget is not possible after
launch; the reaper schedule is already written. So the third: leave `b1d5` alone to finish whatever
it finishes, and launch step 4's work *separately, now*, as `mercator_b1dup`
(`--types up_proj --n-fts 24`, 900 min). Nothing is killed, nothing is lost, and the two jobs cannot
collide because they write to different prefixes.

This is worth the run rather than an accepted gap: `up_proj` is exactly where M-B1's open question
lives — the L17 agreement between `gate_proj` and `up_proj` to three parts in ten thousand. Leaving
`up_proj` unmeasured on the distinctness axis would leave that question with less evidence on
precisely the matrix it concerns.

If step 3 is also reaped, `gate_proj` distinctness gets the same treatment. The reaper ending a job
is the designed path; the response to it is another launch, not an intervention in a running one.

### The first M-D99 re-run is in flight

`Qwen/Qwen2.5-3B` returned at 9 cells, so the re-census now has three completed bases and both
M-9b's and M-7's dependencies are fully satisfied:

```
google/gemma-2b           cells=9    (base 1)
meta-llama/Llama-3.2-3B   cells=10   (base 2)
Qwen/Qwen2.5-3B           cells=9    (base 3)
```

`recensus6` has moved on to Mistral (base 4) and will be reaped part-way through it. That costs
nothing: the four bases M-7, M-9b and M-C4 actually name are 1, 2, 3 and 5, and base 5 is
`recensus7`'s whole job. Base 4 was never on the critical path — which is only true because the
census order was examined rather than assumed.

M-9b launched as `mercator_9b2` against all three bases. The G bucket is now at 32/32 vCPU
(`b1d5`, `recensus6`, `b1dup`, `9b2` — `recensus7` is on r7i and sits in the Standard bucket
instead), so **M-7 waits for capacity** rather than racing for it. `b1d5` reaps at 22:06Z and
`recensus6` at 22:37Z, so the slot opens on its own within the hour.

I did not put the M-7 launch inside the background timer that is watching for that slot. A timer
that launches is a second launcher running concurrently with me, which is precisely the
time-of-check-to-time-of-use race that put two instances on one prefix in M-D98. The timer polls;
launching stays in one place.

## M-D100 — a mapped refuter gate that matches nothing decides the arm without saying so

Preflighting the re-runs (checking that the report would actually *read* their gates) turned up a
third instance of the class M-D99 and critic C9 both belong to.

`mercator_report.REFUTER_GATES` maps each arm to the gate names that decide it, and the lookup is
`mine.get(name)` — an exact match. A map entry naming a gate the job never writes therefore
contributes **nothing, silently**: `fired` stays `None`, the arm is decided by whatever else is
mapped, and no output anywhere says a gate was expected and missing.

Two live consequences:

* **M-9b has three pre-registered cells and the map carried one.** Its refuter reads *"per cell:
  ablation within matched-random band; energy at chance; search fails to beat twin-search"*, and the
  job writes one gate per cell through an f-string, `m9b_{cellname}_transfers`. A grep for literal
  gate names does not see f-strings, which is exactly how two of the three went unmapped. The arm
  would have been decided on a third of its own evidence.
* **M-C9's map can never match.** It names `c9_core_readers_beat_twins`; the job writes
  `c9_core_readers_beat_twins__<repo>`, one per wild model. No literal name can address the arm.

Both were fixed *before* any re-run produced a number. Changing a gate map after seeing results is
the post-unblind rule swap this program does not do, and the only reason that was available here is
that the check was run while the jobs were still in flight.

The structural fix is the one that generalises: the report now prints a WARNING for every mapped
gate name that matched nothing in an arm that produced artifacts, and records it in the arm's
evidence as `mapped_gates_not_found`. Five fire today, and the distinction between them matters:

| arm | mapped gate not found | why |
|---|---|---|
| M-7, M-9b, M-C4 | their refuter gates | the M-D99 runs never reached them; the re-runs will |
| M-3 | `m3_muon_base_has_a_full_strength_sink` | genuinely never reached — no base had enough derivatives to census |
| M-C9 | `c9_core_readers_beat_twins` | **a name mismatch** — now fixed with an arm-level rollup |

Four are benign and one was a latent wrong-verdict waiting for the arm to unblock. Without the
warning they were indistinguishable, and all five were invisible.

M-C9's fix is the same shape as the five C9 findings: an arm-level rollup carrying its inputs
(`per_repo`, `n_repos`), with `any` rather than `all` because the refuter is that the core beats no
twin *anywhere* in the wild.

**Three defects, one sentence.** M-D99 (an empty `s3 sync` read as absent data), critic C9 (a gate
scoring with no N), and M-D100 (a gate lookup that found nothing) are the same failure: *an empty
result reaching a verdict without announcing that it was empty.* Every one exited 0, produced a
well-formed artifact, and read as a fact about the world. The fix is never a smarter gate — it is
making emptiness loud at the point it occurs.

## M-D101 — the re-census said who would build the sigma twins, and that arm did not

`mercator_9b2` exited 1. The good half first: **the M-D99 fix worked.** The log shows
`m9b_any_foreign_base_had_banks: PASS` with all three bases present, so the banks that three arms
had been recorded COVERAGE-IMPOSSIBLE against loaded correctly on the first attempt.

Then it aborted:

```
AssertionError: M-9b: per-statistic control battery incomplete:
  {'foreign_ablation_damage':   ['bottomsigma32', 'topsigma32'],
   'foreign_activation_share':  ['bottomsigma32', 'topsigma32'],
   'foreign_addressability':    ['bottomsigma32', 'topsigma32']}
```

The re-census banks **six** of the eight standing banks, deliberately, and says so in its own result
blob: *"the two sigma twins need each family's own base matrix and are added by the arm that
consumes them."* `mercator_foreign` is the consuming arm. It loads the base model anyway. It simply
never held up that end — its `BANKS` tuple was the six file-backed banks and nothing else.

So the contract was written down, in the producer, in the artifact, and the consumer still did not
honour it. A note in a result blob is not an interface.

**This is not a cosmetic gap.** `topsigma32` is the *structured* control — big somewhere by
construction. The house rule exists precisely because a Haar twin is big *nowhere*, so a battery of
core + anti + complement + three Haar draws is missing the one control that actually competes with
the core. M-9b would have measured its three cells against twins alone.

Fixed: `BANKS = RECENSUS_BANKS (6, from files) + SIGMA_BANKS (2, derived here)`, using
`H.sigma_subspaces` — the same house derivation DARWIN's W0-0 gated against HUMBOLDT's banked
`bottomsigma32` — reused rather than re-spelled, so a foreign base's structured control means what
PG1's means. These checkpoints are natively bf16, so reading the weights off the loaded model is the
checkpoint's own precision and not a downgrade; the fp64 cast happens inside `sigma_subspaces`
before the SVD.

Verified offline at all three foreign `q_proj` shapes before relaunching:

| base | shape | orthonormality | topsigma energy | bottomsigma | Haar ref |
|---|---|---|---|---|---|
| Llama-3.2-3B | 3072×3072 | 7.1e-15 | 0.03961 | 0.00000 | 0.01042 |
| gemma-2b | 2048×2048 | 5.1e-15 | 0.05846 | 0.00000 | 0.01562 |
| Qwen2.5-3B | 2048×2048 | 4.0e-15 | 0.05855 | 0.00000 | 0.01562 |

`topsigma32` carries about four times the Haar reference and `bottomsigma32` essentially none, which
is the "big somewhere by construction" property that makes the pair a control rather than another
twin.

M-7 needs no equivalent change, and it is worth saying why rather than assuming: its contrast is
between protection **lists** (`none`, `sink`, `outlier`, `random`, `sink+outlier`), not between bank
treatments. `outlier` is its structured control — the field's own selection rule — and `random` is
its twin, so the eight-bank battery is not the right instrument there and its absence is not a gap.

Relaunched as `mercator_9b3`. M-C4's resonance profile also becomes eight-dimensional rather than
six, which changes the cosine the C4 gate reads — permissible only because C4 has never produced a
profile (its prior run was the M-D99 COVERAGE-IMPOSSIBLE), so this is a change to an instrument
before it has a result, not after.

### recensus7 shows a stall signature; the rule is written before the action

`mercator_recensus7` (the `gemma-7b` census, the base M-C4's within-family pair depends on) has held
a **byte-identical** `job.log` at 10311 B for over an hour. Its `LastModified` keeps advancing —
21:32:03Z, 21:33:37Z — but that means nothing: `run_job.sh` re-uploads the log every 30 s whether or
not it changed. Size is the signal, and size is pinned.

The content ends mid-download:

```
[census] li-muyang/zephyr-7b-gemma-sft (11/16)
Fetching 8 files:  25%|██▌  | 2/8 [05:14<13:13, ...]
```

Thirteen minutes of ETA, then an hour of nothing. Models 1–10 averaged ~21 min each.

Both house mitigations are already applied — `hf_setup()` sets `HF_HUB_DISABLE_XET=1` and
`HF_HUB_DOWNLOAD_TIMEOUT=60`, and the comment there documents the M-D97 hang that motivated them —
so this is not the known Xet wedge, and the download timeout is a per-read socket timeout that a
trickling connection never trips.

**What I am not doing is killing it.** That is the M-D97 mistake exactly, and the reaper (05:53Z,
about 8 h out) is the mechanism that ends jobs.

**And a blind duplicate would not help either**, which is the part worth writing down: the census
roster is a deterministic Hub query, so a second `gemma-7b` census selects the same 16 repos in the
same order and wedges on the same one at position 11. "Launch another" is only a hedge when the
second attempt differs from the first.

So the rule, fixed now rather than improvised later:

* Re-check the log SIZE at ~22:15Z.
* **Grown** → healthy, merely slow; do nothing.
* **Still 10311 B** → the wedge is real and repo-specific. Add an `--exclude-repos` flag to the
  re-census (small, clean, and useful to any future census), and launch a hedge that skips
  `li-muyang/zephyr-7b-gemma-sft`. `MIN_FTS_FOR_CENSUS` still has to be met by the remaining
  roster, or the honest outcome is a recorded census-impossible rather than a thinned census.

Writing the branch down before the evidence arrives is the point: the alternative is deciding what
counts as "stalled" *after* seeing whether I want to relaunch.

## M-9b landed: REFUTER FIRED, and both of today's fixes changed what it says

`mercator_9b3` exit=0 — the first of the three M-D99 arms to produce data. Three pre-registered
cells on three foreign bases, full eight-bank battery.

```
m9b_ablation_transfers        ok=True    passing: Llama-3.2-3B, gemma-2b
m9b_activation_transfers      ok=True    passing: Llama-3.2-3B
m9b_addressability_transfers  ok=False   passing: (none)
```

Verdict **REFUTER-FIRED**, on the addressability cell.

### The M-D100 fix flipped this verdict

Before today the report mapped exactly one of the three gates, `m9b_ablation_transfers`, whose
`ok=True` means the refuter did *not* fire. Had that map stood, M-9b would have been recorded
**REFUTER-DID-NOT-FIRE** — the opposite verdict — from one third of its own evidence. The gap was
found by checking that the report could read the re-runs' gates *before* they produced numbers,
which is the only reason fixing it was legitimate rather than a post-hoc rule swap.

### The M-D101 fix changed what the table shows

Ablation damage (perplexity ratio; 1.0 = no damage), with the Haar twin band the gate actually uses:

| base | core32 | twin band | anti32 | topsigma32 | gate |
|---|---|---|---|---|---|
| Llama-3.2-3B | 1.0006 | [0.9992, 1.0003] | 9.50 | **107.92** | outside |
| gemma-2b | 1.0034 | [0.9641, 0.9927] | 6.87 | 6.01 | outside |
| Qwen2.5-3B | 0.9998 | [1.0016, 1.0041] | 1.12 | 1.14 | inside |

Activation share (chance = k/n):

| base | chance | core32 | anti32 | topsigma32 |
|---|---|---|---|---|
| Llama-3.2-3B | 0.01042 | 0.0154 (1.48×) | 0.0374 | **0.1073 (10.3×)** |
| gemma-2b | 0.01563 | 0.0116 (0.74×) | 0.1459 | 0.0731 |
| Qwen2.5-3B | 0.01563 | 0.0054 (0.35×) | 0.1548 | 0.0497 |

**`topsigma32` and `bottomsigma32` are in these tables only because of the M-D101 fix.** Without
them the Llama ablation row reads `core32 = 1.0006` against a twin band topping out at `1.0003` —
a clean "the core transfers", decided in the fourth decimal place. With the structured control
present, the same row says the core does 1.0006× damage where the top singular subspace does
**107.92×**. That is the entire reason the house rule demands a control that is big *somewhere*: a
Haar twin is big nowhere, so beating it is not evidence of much.

### What I am recording, and what I am not

The frozen gates compare `core32` against the **Haar twin band only**. By that rule: ablation
transfers on two bases, activation on one, addressability on none, refuter fired. That is the
verdict, and it stands as written.

Separately, and as an observation rather than a gate: **against the structured controls the core is
inert on every base in every cell.** Its ablation damage is within 0.4% of doing nothing while
`anti32` and `topsigma32` are 6×–108×; its activation share is *below chance* on two of three bases;
its addressability sits inside the twin band everywhere.

I am not folding that into the gate. Noticing after unblinding that a different comparator would
have been more informative, and then adjudicating on it, is precisely the post-unblind rule swap
this program forbids — and the temptation is strongest exactly here, because the observation is more
interesting than the verdict. It goes to the successor spec as a named question: *should the
per-cell refuters adjudicate against the structured control rather than the Haar band?* On this
evidence the two rules disagree about two of three cells.

### The 22:15Z check fired, and the hedge is running

`recensus7`'s log was still **10311 B** at 22:14:56Z — byte-identical for two and a half hours,
content still ending at "Fetching 8 files: 2/8". The pre-committed branch was "still 10311 → launch
a hedge that skips the wedged repo", so that is what happened. `recensus7` was **not** killed; its
reaper has it at 05:53Z.

`mercator_recensus8` is running with the exclusion, and it is constituted as intended:

```
[recensus] google/gemma-7b: excluded 1 of 16 (['li-muyang/zephyr-7b-gemma-sft'])
[recensus] google/gemma-7b: 15 accepted of 138 candidates
recensus_roster_excluded = 1.0  {"matched": ["li-muyang/zephyr-7b-gemma-sft"], "n_before": 16,
  "why": "operator exclusion: the census is over a hand-trimmed cloud, not the selected one"}
```

15 ≥ `MIN_FTS_FOR_CENSUS` (12), so the thinned roster clears the frozen threshold on its own terms
rather than by my say-so, and `matched` confirms the exclusion hit the intended repo rather than
silently matching nothing — which is the same empty-lookup failure as M-D99 and M-D100, so it is
recorded rather than assumed.

Two launch defects surfaced while doing this:

* **M-D102 — a CLAIM that is never released bricks a prefix.** The r7i launch failed with
  `VcpuLimitExceeded` (another project's `m7i` held half the Standard bucket), and because the
  launcher ended in `exec`, the claim marker written just before it survived a launch that never
  happened. The retry on g6e was then refused by the corpse of the failed attempt. A failed launch
  now releases its own claim; a successful one keeps it.
* The Standard bucket being full is not a MERCATOR problem to solve — `shackleton-builder-v1-14b`
  is someone else's running work and is left alone. The hedge went to the G bucket instead, where
  the census runs identically (it touches no CUDA; `recensus6` is already on that shape).

## M-7 landed: the gate says the refuter did not fire, and the table says the claim is dead

`mercator_m7b` exit=0, on Llama-3.2-3B and Qwen2.5-3B, 4-bit, 196 bank files, both bases confirmed
complete by `recensus_partial.json`.

The frozen gate `m7_protection_list_beats_outlier_selection` is **ok=True** (Llama only, 1 of 2
bases), so by the pre-registered rule the refuter **did not fire**. That is the verdict and it
stands.

Now the full table, which the gate does not look at. Perplexity, lower is better:

| base | none | sink | outlier | random | sink+outlier |
|---|---|---|---|---|---|
| Llama-3.2-3B | **11.8558** | 11.8571 | 11.8605 | 11.8665 | 11.8691 |
| Qwen2.5-3B | 12.0568 | 12.0487 | 12.0464 | **12.0427** | 12.0453 |

Two things the gate cannot see, because it compares `sink` against `outlier` and nothing else:

* **On Llama, protecting nothing is best.** Every protection list is worse than `none`, and the
  arm's own `recovery` field says so in sign: outlier −0.0573, sink −0.0158, sink+outlier −0.1631,
  all negative. "Sink beats outlier" there means only that it is the *less harmful* of two things
  that both lose to doing nothing.
* **On Qwen, the null wins.** Protection does help — every list beats `none` — but `random` is the
  best of them. The sink list loses to its own matched control.

The margins are ~0.03% of perplexity in both directions.

This is the same shape as M-G's floor gate (`g_readers_beat_the_floor_*`), which exists precisely
because a treatment-vs-treatment comparison can pass while both treatments lose to doing nothing.
M-7 has no floor gate and no null gate. **I am not adding one now.** The numbers are on the row,
the observation is recorded here, and the successor spec gets it as a named question:
*a selection-rule arm needs `none` and `random` in its gate, not only the rival rule.*

### The composition mechanism is refuted, and that is the more interesting half

`m7_composition_shortfall_is_positive` is ok=True on both bases — protecting both lists recovers
less than the sum of protecting each:

| base | mean list Jaccard | additive prediction | measured | shortfall |
|---|---|---|---|---|
| Qwen2.5-3B | **0.000** | 0.2700 | 0.1683 | 0.1016 |
| Llama-3.2-3B | 0.173 | −0.0732 | −0.1631 | 0.0900 |

The arm proposed a mechanism for the shortfall: *the two lists share coordinates, so the second
list's marginal contribution is only its non-shared part.* **Qwen has a mean list Jaccard of exactly
zero — the two lists are disjoint at every layer — and still shows a shortfall of 0.1016**, which is
the larger of the two. `shortfall_over_overlap` is literally `NaN` there because the denominator is
zero.

Shared coordinates cannot explain a shortfall that appears when nothing is shared. The mechanism
this arm was built to demonstrate is refuted by its own measurement, on the base where the test is
cleanest. Composition fails for some other reason.

That is a proper result and it belongs to the record, not to me. It is also the second time today
that the pre-registered gate and the artifact point in different directions (M-9b was the first),
which is worth saying plainly: **this program's gates are mostly written to catch a specific
refuter, and a gate that fires correctly can still sit next to a table that says the practical
claim is dead.** Reporting only the verdict would have been true and useless.

### Correcting my own description of the M-D99 completeness hazard

`recensus6` was reaped (exit=137) part-way through its fourth base, which is the case I built the
`recensus_partial.json` completeness gate for. What it actually left:

```
recensus_partial.json:  gemma-2b cells=9,  Llama-3.2-3B cells=10,  Qwen2.5-3B cells=9
banks/ on S3:           gemma-2b 63,       Llama-3.2-3B 70,        Qwen2.5-3B 63
                        (Mistral-7B: nothing at all)
```

I described the hazard as *"a census killed part-way leaves banks on S3 that are indistinguishable
from finished ones on the file listing."* On the evidence, the reaped base left **zero** banks, not
partial ones — because `census_one` accumulates every Gram first and only then writes the nine
cells, so a reaper landing during accumulation (which is nearly all of a base's wall-clock) writes
nothing at all.

The gate is still correct and still necessary: the bank-writing loop is a real window, just a narrow
one, and a reaper can land inside it. But the sentence I wrote overstated what had been observed,
and the artifact says so. Recording the correction rather than leaving the stronger claim standing,
since it was the justification I gave for the gate and the gate deserves its true justification.

Incidentally this is also why M-C4's two-prefix load cannot collide: `recensus6` holds three bases,
`recensus8` holds only `gemma-7b`, and the reaped fourth base contributed no filenames to argue over.

## Correction: recensus7 was not wedged. It finished.

`mercator_recensus7` — the job I diagnosed as stuck, wrote a pre-committed branch around, and
launched a hedge against — **exited 0 with all 70 gemma-7b bank files.** It recovered on its own.

```
mercator_recensus7   STATUS exit=0   log 35104 B   banks 70   (google/gemma-7b, 16-repo roster)
mercator_recensus8   STATUS exit=0   log 35250 B   banks 70   (google/gemma-7b, 15-repo roster)
```

The evidence I acted on was real: the log held byte-identical at 10311 B for two and a half hours,
content frozen mid-download at "Fetching 8 files: 2/8", against a ~21 min average for the ten
models before it. The inference from that evidence — *the download is wedged and will not recover* —
was wrong. It was slow, on one repo's shards, and then it finished.

**This is the M-D97 error shape again: reading a stall out of a monitoring signal.** The difference,
and it is the only thing that makes this an acceptable outcome rather than a repeat, is what I did
with the inference. In M-D97 I killed a healthy job and destroyed five hours of work. Here I killed
nothing. `recensus7` ran to completion untouched, and the cost of being wrong was one `g6e.xlarge`
for two hours. **The rule "never kill on a monitoring inference" did its job precisely on the
occasion when my judgement did not.** That is what the rule is for; it is not there for the cases
where I turn out to be right.

I am not revising the "wedge" language in the earlier entries to look better in hindsight. The
diagnosis is on the record, and so is this.

### Which census M-C4 should read, and why it is not the hedge

Having both is now a decision rather than a convenience, and my own comment in
`mercator_recensus.py` settles it:

> the census is over a hand-trimmed cloud, not the selected one

`recensus7` censuses the **full selected roster** (16 accepted, the estimand §4 defines).
`recensus8` censuses 15, because I removed a repo. Using the trimmed one when the canonical one
exists would deviate from the frozen estimand for no reason other than the order I happened to
receive the results in.

So `mercator_c4c` is launched against `recensus6 + recensus7` and is the **deciding** run.
`mercator_c4b` (already in flight against `recensus6 + recensus8`) is left to finish rather than
killed — it costs nothing more, and it turns my mistake into a free **roster-sensitivity check**:
the same arm, same code, same four bases, over two censuses of gemma-7b that differ by one
derivative. If the C4 within-family verdict is stable across those, that is worth more than the
hedge cost.

The duplicate-name assertion in `load_recensus_banks` is what makes this safe to reason about at
all: `recensus7` and `recensus8` both hold `google__gemma-7b__q_proj__L*` files, so passing both
prefixes to one job would abort rather than silently mix two Grams over different rosters. Each run
gets exactly one gemma-7b census.

## M-D104 / M-C4: the gate passes, the instrument is broken, and the arm is VOID

M-C4 finally ran. Both runs finished — `mercator_c4c` (deciding, `recensus6+recensus7`, the full
16-repo gemma-7b census) and `mercator_c4b` (`recensus6+recensus8`, the 15-repo hedge) — and both
report:

```
c4_profiles_more_stable_within_family: PASS
  within  [0.9403]                                  n=1
  across  [0.9659, 0.8763, 1.0000, 0.9659, 0.8767]  n=5
```

`mean(within)=0.94030 > mean(across)=0.93696`. That is a pass on arithmetic. **It is not a result**,
and I am recording the arm VOID-INSTRUMENT.

### The readout is invalid on three of four bases

| base | base_ppl | profile spread | usable |
|---|---|---|---|
| meta-llama/Llama-3.2-3B | 11.77 | 0.0046 | near-constant profile |
| Qwen/Qwen2.5-3B | 11.99 | **0.000001** | constant profile |
| google/gemma-2b | 57.82 | 0.737 | differentiated |
| google/gemma-7b | **18,503,440** | 0.978 | model is not predicting text |

* **gemma-7b evaluates at a perplexity of 18.5 million.** Whatever that load is doing, it is not
  language modelling, and every ratio computed against it is a property of the failure. It is also
  the base that *makes the only within-family pair exist* — the entire reason this arm was
  unanswerable until tonight.
* **Qwen's profile is a constant vector**: all eight banks read 1.0000, spread 1e-6. The resonance
  probe moved nothing. Llama is nearly the same (spread 4.6e-3). A constant vector is not a
  fingerprint of anything.
* **The Qwen|Llama cosine of exactly 1.0000** — the single highest similarity in the table, and a
  *cross-family* pair — is therefore two flat vectors agreeing, not two families resembling each
  other. It enters `across` at the maximum.

### And the margin was never there anyway

```
margin        = 0.00334        (n_within = 1: one pair, no spread, no error bar)
across spread = 0.12370        = 37x the margin
```

Ranking all six pairs, the only within-family pair comes **fourth of six**:

```
1. Qwen|Llama                 1.0000   (cross — two degenerate profiles)
2. Qwen|gemma-2b              0.9659   (cross)
3. gemma-2b|Llama             0.9659   (cross)
4. gemma-2b|gemma-7b          0.9403   <- the WITHIN-family pair
5. gemma-7b|Llama             0.8767   (cross)
6. Qwen|gemma-7b              0.8763   (cross)
```

Three cross-family pairs are *more* similar than the within-family pair. The gate passes only
because the mean of `across` is dragged down by the two pairs containing the broken gemma-7b. Stated
plainly: **the arm's headline would have been "resonance profiles are more stable within a family",
and its own table says the opposite.**

### Two things I will not let this look like

**The two runs agreeing to four decimals is determinism, not corroboration.** I set `c4b` up as a
roster-sensitivity check and said at the time it would be worth something if the verdict held across
both censuses. It held — and it means nothing here, because two runs of a broken instrument agree
with each other. A reproducibility check validates the pipeline, never the readout. I am not
allowed to spend it as evidence now just because it came out convenient.

**This is not a post-unblind rule swap.** The gate's arithmetic is left exactly as banked and is
carried in the report as `gate_derived_verdict: REFUTER-DID-NOT-FIRE`. What the ledger asserts is
the program's standing instrument-validity requirement, which sits *upstream* of every gate: a
readout that cannot see the thing it measures makes any number through it a property of the
instrument. The report now supports `status: void-instrument` with a **mandatory** `void_reason`,
asserted — an override that does not state its evidence is indistinguishable from discarding a
result you dislike, and this program has exactly one defence against that, which is writing the
reason down where it can be checked.

Successor work, named: fix the gemma-7b readout (ppl 1.85e7 is a load/config defect, not a model
property), and give the resonance probe a **positive control that must produce a non-constant
profile before the arm is allowed to score**. M-C4 is answerable now — the within-family pair exists
— and it is the instrument, not the coverage, that stands in the way.

## M-D105 — M-B1's verdict was being decided by dictionary ordering

`mercator_b1_distinct` runs once per matrix type and wrote **one unscoped gate name** every time.
Under a single prefix, `mercator_b1d5` banks the same gate twice, with opposite answers:

```
b1d_attn/gates.json   ok=True    spearman = -0.6425   72 cells   q,k,v,o
b1d_down/gates.json   ok=False   spearman = +0.9773   18 cells   down_proj
```

The report resolves each gate to its latest occurrence with `max(..., key=when[prefix])`. Both share
a prefix, so the sort key **ties**, and `max` returns whichever the iteration reached first. M-B1's
verdict was not being computed — it was being drawn. And `mercator_b1dup` was about to write a third
occurrence under a newer prefix, which would have won on recency and decided a six-type arm on
`up_proj` alone.

Fixed at both ends: the gate name now carries its scope
(`b1_row_side_is_distinct_from_input_side__q_k_v_o`), and the report detects a tie, refuses to let
one occurrence decide, and carries all tied occurrences in evidence as `AMBIGUOUS`.

### The first version of the detector was wrong and would have broken two correct verdicts

It flagged four arms. Three of them were fine:

| arm | occurrences | reading |
|---|---|---|
| M-8 | `w0gpu3` True → `w0gpu4` False | a re-run superseding an earlier answer |
| M-A4, M-12 | `ontogeny` T, `ontogeny2` F, `ontogeny3` T, `ontogeny4` T | three re-runs, latest wins |
| M-B1 | `b1d5` True **and** `b1d5` False | a genuine tie — no rule is being applied |

Disagreement *across* prefixes is the ordinary supersession case that latest-per-gate exists to
handle. Only a **tie for latest** is unresolvable. Had I taken the check's first output at face
value, M-8 would have lost REFUTER-FIRED and M-A4 REFUTER-DID-NOT-FIRE — two correct verdicts
destroyed by a checker written to protect verdicts. Caught by opening the occurrences instead of
believing the tool I had just written.

### What this does to M-B1's science

The attention gate's `ok=True` rests on a **pooled** ρ = −0.6425, and its own `per_type` payload
disagrees with the pooled number:

```
v_proj  +0.948     o_proj  +0.577     q_proj  +0.441     k_proj  −0.162
down_proj  +0.977
```

Four of the five types measured so far show a *high positive* rank correlation — the row side
tracking the input side, which is the refuter's condition. The arm-level `True` came from pooling
MQA types (k, v) against q/o, the artifact recorded earlier in this journal, and the unscoped gate
name then let that one pooled boolean stand for the whole arm.

`gate_proj` is missing entirely: `b1d5`'s third step was reaped at 22/23 and, like the census, this
job writes its result only at the end, so it left nothing. That is the one type where M-B1's open
L17 question lives, so `mercator_b1dgate` is launched to fill it rather than shipping a per-type
table with a hole in the interesting column.

When `b1dup` (up_proj) and `b1dgate` land, M-B1 is recorded **COMPLETE-NO-SINGLE-GATE** with the
per-type table as its evidence. Not as a dodge: the arm's answer genuinely depends on the matrix
type, one boolean cannot carry it, and the disposition already exists for exactly that.

### M-D105 class check: how far the defect reaches

Scanned every banked `gates.json` for the precondition — the same gate name written more than once
under a single prefix, where the resolver has no timestamp to separate the copies:

```
gate names banked >1x within one prefix : 14
   ...of those, with DISAGREEING ok      : 1

  DISAGREE  mercator_b1d5 :: b1_row_side_is_distinct_from_input_side
      ok=True   b1d_attn/gates.json
      ok=False  b1d_down/gates.json
```

The blast radius is exactly one arm — M-B1, the one already caught. The other thirteen repeat a
gate 2–5 times within a prefix and **agree** every time (`mq_bisect`'s three folds, the four
`ontogeny` prefixes, `w2b8`'s five substrate cells), so the resolver's arbitrary pick happened to be
harmless there.

Harmless, not safe. Those thirteen sit on the same broken precondition and would produce the same
silent coin-flip the first time a re-run made two copies disagree. That is why the fix went into the
**report** as well as into `mercator_b1_distinct`: the scoped gate name closes the one job that
demonstrably had the problem, and the tie detector closes the class for every arm that still could.

## The heartbeat's first real reading is the exact case it was built for

`mercator_b1dgate` is the first job launched after M-D103, so it carries `heartbeat.jsonl`. Its
first classified reading:

```
state       DOWNLOADING
delta       cpu_seconds  0
            net_rx_bytes 2,089,759,195      (2.09 GB in 32 seconds)
            read_bytes   0
            write_bytes  0
log_bytes   14488  (unchanged)
n_samples   108
```

**Zero CPU. A frozen log. Two gigabytes of network in half a minute.**

That is `recensus7` exactly — the job I diagnosed as wedged, wrote a pre-committed branch around,
and launched a redundant hedge against, which then finished on its own. Under the old regime the
observable state was "log has not grown", and the only two hypotheses available were *slow* and
*dead*. With the sensor there is no inference to make: the process is pulling 65 MB/s and saying
nothing, because a `snapshot_download` has nothing to print.

The root-cause claim was that liveness was being read off an application channel and the fix was a
sensor rather than a discipline. This is that claim tested against reality rather than argued: the
very next job produced the ambiguous signature, and the ambiguity is gone.

`pg kill` would now also refuse to terminate this instance without `--force`, printing those deltas
as its reason. The failure mode that destroyed five hours of census work in M-D97 is no longer
reachable by the reasoning that caused it.

## M-B1: up_proj lands

`mercator_b1dup` exit=0 — the step the reaper took from `b1d5`, re-run standalone.

```
b1_row_side_is_distinct_from_input_side   ok=True   spearman=+0.4572   18 cells   up_proj
```

Per-type rank correlations across all six decoder matrices, five measured:

| type | rho | vs threshold 0.8 |
|---|---|---|
| k_proj | −0.162 | distinct |
| q_proj | +0.441 | distinct |
| up_proj | **+0.457** | distinct |
| o_proj | +0.577 | distinct |
| v_proj | +0.948 | **not distinct** |
| down_proj | +0.977 | **not distinct** |
| gate_proj | pending (`mercator_b1dgate`) | — |

The spread runs from −0.16 to +0.98 across matrix types of one model. No single number describes
this, which is what the NO_SINGLE_GATE disposition — entered before these two types reported —
was recording.

## M-D106 — the heartbeat was reading the wrapper, and my first reading of it was half wrong

Two entries above I wrote that `b1dgate`'s first classified heartbeat was the vindication of M-D103:

> **Zero CPU. A frozen log. Two gigabytes of network in half a minute.**

The conclusion (the process was downloading) was right. **Half the evidence I cited for it was not.**

Pulling the raw samples during the per-layer measurement phase showed counters that cannot be true
of a working PyTorch job:

```
cpu_seconds  0        frozen
rss_kb       1900     1.9 MB
read_bytes   40960    frozen
```

— while `log_bytes` grew and per-layer lines kept appearing. The job runs as

```
timeout --signal=KILL <n>s /opt/pg/venv/bin/python -m <module>
```

so `pgrep -f '/opt/pg/venv/bin/python'` matches **both** the interpreter and the `timeout` parent,
whose command line contains that same path, and `head -1` returns the lowest pid — the parent. Every
per-process counter I have quoted from that job is the wrapper's.

`net_rx_bytes` comes from `/proc/net/dev`, which is **system-wide**, so it moved regardless of which
pid was sampled. That is why the reading looked coherent: the one counter that was still valid
carried the classification, and the two that were broken read as a plausible "not computing, just
downloading". **A plausible answer masked a broken sensor**, which is exactly the failure this whole
sensor was built to stop, reproduced one level down.

### Why this was the dangerous kind of bug

With `cpu_seconds` pinned at 0, a **compute-bound job with no network traffic** classifies
`NO-PROGRESS`. That is the M-D97 case verbatim — a census sitting in a long eigendecomposition,
printing nothing, pulling nothing. `pg kill` would not have refused it. The guard I built to make
that failure unreachable was, for its main scenario, decorative.

Fixed: select the pid whose `/proc/<pid>/comm` starts with `python` (the wrapper's comm is
`timeout`, so they separate cleanly), and classify an unresolved pid as `UNKNOWN` rather than
`NO-PROGRESS` — *"I could not find the process"* is not *"the process is stuck"*. That is the same
measured-nothing / nothing-to-measure conflation as M-D71, M-D99 and M-D100, and here it is what
made the guard fail open.

Tests are now 9, including the M-D97 case stated directly: CPU climbing, network flat, log frozen →
`COMPUTING`.

### The correction to the record

The earlier entry stands as written — I am not editing it to look better — but its claim is amended
here: `b1dgate`'s DOWNLOADING classification was **correct in outcome and partly invalid in
evidence**, and the 2.09 GB figure is a whole-instance number rather than the job's. The design
claim of M-D103 is unaffected in principle and was *not* actually demonstrated by that reading. It
will be demonstrated by the next job launched after this fix, and not before.

---

# M-B1 closes, and with it the runbook

`mercator_b1dgate` exit=0, writing `b1_row_side_is_distinct_from_input_side__gate` — the first gate
banked under the scoped name, so the M-D105 fix is confirmed in production and not just in a test.

All seven decoder matrix types, computed by `scripts/mercator_b1_types.py` from banked gates and at
no point transcribed by hand:

| type | spearman | threshold | verdict |
|---|---|---|---|
| gate_proj | **−0.0052** | 0.8 | distinct |
| k_proj | −0.1620 | 0.8 | distinct |
| q_proj | +0.4407 | 0.8 | distinct |
| up_proj | +0.4572 | 0.8 | distinct |
| o_proj | +0.5769 | 0.8 | distinct |
| v_proj | +0.9484 | 0.8 | **NOT distinct** |
| down_proj | +0.9773 | 0.8 | **NOT distinct** |

Recorded **COMPLETE-NO-SINGLE-GATE**, the disposition entered *before* the last two types reported.
The reason is on the row: the answer ranges from ρ ≈ 0 to ρ ≈ +0.98 across matrices of one model,
and the arm-level boolean the attention run gated on is a pooled ρ of −0.6425 that disagrees in sign
with three of the four types it pools. One number cannot carry this.

Two types — `v_proj` and `down_proj` — have a row side that IS the input spectrum re-read. Five do
not, and `gate_proj` is uncorrelated to four decimal places. That is a per-type structure the arm
was never going to see through a single pooled statistic, and it is handed forward as measured
rather than resolved here.

## §8 runbook: COMPLETE

```
[DONE]  1. worktree + queue-file copy + spec-fork diff
[DONE]  2. Wave K: DARWIN stage-1 critic + fold + amendments
[DONE]  3. reuse-ledger verification + weight-free dry-runs + ceq 8/8
[DONE]  4. freeze: tag+SHA+UTC, coverage table, expected-pattern rows
[DONE]  5. Wave 0                       13/13 arms decided
[DONE]  6. battery/base_ppl preflights + offline gates
[DONE]  7. Waves 1 -> 2 -> P            34/34 arms decided
[DONE]  8. figures + coverage + surprise log + defect ledger
[DONE]  9. critic pass -> completion report
[DONE] 10. closeout propagation draft
RUNBOOK COMPLETE — every step resolves to an artifact.     exit 0
```

48 arms · 53 queue items · **0 uncovered** · 0 in flight · fleet empty, $0 GPU spend.

| verdict | n |
|---|---|
| REFUTER-DID-NOT-FIRE | 19 |
| VOID-INSTRUMENT | 8 |
| REFUTER-FIRED | 8 |
| COMPLETE-NO-SINGLE-GATE | 8 |
| COVERAGE-IMPOSSIBLE | 4 |
| COMPLETE-DOCUMENT | 1 |

106 defects in the ledger, dense, each naming its fix. The mechanical critic is down to its six
standing C9 findings, which are banked artifacts that cannot change without re-running five arms and
are documented as permanent rather than suppressed.

## What the last stretch actually cost, stated plainly

Of the eight defects found after the program was first called complete, **three were mine, made
while fixing the others**: a checker that would have destroyed two correct verdicts (M-8, M-A4) had
I trusted its first output; a heartbeat that measured the `timeout` wrapper and so failed open in
precisely the scenario it was built for (M-D106); and a per-type table that printed "6 of 6" while
listing a missing type. Each was caught the same way — by reading the artifact the tool produced
instead of the exit code it returned.

The one that matters most is M-D106, because it is the shape this whole session kept circling: a
plausible answer masking a broken instrument. `DOWNLOADING` was the right classification, arrived at
from one valid counter and two invalid ones, and it looked completely coherent. The reason to pull
raw samples from a sensor that has just told you what you wanted to hear is that coherence is not
correctness, and this program has now paid for that lesson at four separate levels — the arm, the
gate, the report, and the monitor watching all three.

**The one thing still outstanding is not mine to do.** `mercator_critic_packet.json` holds the
non-mechanical half of §8 step 9 — whether each refuter was the right refuter, whether each control
was the right control, whether any two arms report one measurement twice — and the house rule
requires a *different model* to run it. The mechanical half passes; that is not the same as the
pass being done, and it is recorded as outstanding rather than quietly counted as complete.
