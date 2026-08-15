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
