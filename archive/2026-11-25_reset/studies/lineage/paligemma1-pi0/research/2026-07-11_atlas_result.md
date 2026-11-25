# ATLAS — results: the exact symmetries verify, the max-ent and boundary hypotheses die, and

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.
# per-token energy survives its adversarial kill-test as the predictive law

**Status:** COMPLETE. Every number below is recomputed from its `metrics.json` and cited inline.
Spec `2026-07-10_atlas_spec.md` (+ §0.5.1 amendments AM-1..6); journal
`2026-07-10_atlas_journal.md` (E0–E15); branch `science/atlas`, based on `science/bispec`
@ `96de843`. Freeze tags `atlas-freeze-{gate0,d0}-2026-07-10` @ `e6c7257b`,
`atlas-freeze-{t,b,w,x,m-fit,m-sealed}-2026-07-10` @ `530d07cc`. Spec sha256 `0e2a439ce0de…`
asserted by every driver. Critic pass: PASS-WITH-CORRECTIONS (journal E14).

*Edition note (E15): this document was expanded with a pedagogical layer at the director's
request — every result now carries a "what's underneath" section that builds the needed
math/ML/stats from an engineering baseline. **No number, verdict, caveat, or disclosure changed**
from the critic-verified closeout; the confirmatory content is a strict superset.*

Model: PaliGemma-1 (`google/paligemma-3b-pt-224`, 18 layers, hidden width d = 2048, multi-query
attention with 1 KV head of dimension 256, rotary base θ = 10⁴), **eager attention**, weights sha
`35e4f464…`. Primary site: the residual entering `layers[0]`; L14/L8 where stated. Readouts:
blank-image wikitext Δppl at n_seq = 120 scored as log(1+Δppl) (primary), VQA soft-accuracy
effect on the dead-floor convention (secondary). Items re-salted `atlas|` (1168 reassigned vs
`bispec|`; the sealed half touched by exactly one job). Realized compute: ≈ 6–8 L40S
instance-hours (estimated from artifact upload spans; per-stage GPU-h logging was not
implemented — disclosed) + ≈ 1.5 CPU-instance-hours across 12 result prefixes — far under the
≈ 46 H100-h budget; the arms are capture/eval-dominated, not train-dominated.

---

## The question

Take a frozen vision-language model. Poke its internal activations in a controlled way — add a
little vector here, delete a little subspace there — and measure how much its behaviour degrades.
Call one such (poke → damage) measurement a **cell**. Previous studies in this lineage ran
hundreds of cells one at a time. ATLAS asks the synthesis question:

> **Is the damage organized by a law we can write down — specifically, by the architecture's
> exact symmetries composed with one estimable quadratic form — and is that written-down object
> PREDICTIVE of cells that have never been run?**

Three hypotheses made opposite predictions on a single sealed readout:

- **H_gauge** — the symmetries + a banded metric predict unseen cells better than "how big was
  the poke" alone;
- **H_energy** — the incumbent: per-token perturbation energy is a sufficient statistic at this
  grain (REGRAIN's R1b law);
- **H_local** — nothing transfers; earlier regularities were family-specific coincidences.

## The answer, in one paragraph

The symmetries are real — two of them verify LIVE as exact invariances of the forward pass
(Results 1, 2), and the transport connection they imply closes 95 % of a previously measured
identity gap (Result 3). But composing them with a banded quadratic metric does **not** buy
sealed predictive power: on 20 never-run cells **chosen adversarially to maximize the gauge
model's disagreement with energy-only**, the energy model ranks damage at ρ_S = 0.70 while the
gauge-quotient model reads 0.18 (Δρ = −0.52, CI [−0.99, −0.09]) — **`H_energy-sufficient`**, the
strongest form of the energy law this lineage has measured (Result 7). The informative failure
is *where* the gauge model loses: banked band-grain sensitivities do not distribute over the
band's interior energy shells (Result 8). Two proposed mechanisms — the one-sided boundary as
⟨δ̄,v₁⟩₊ and its dormant-gate substrate — are refuted cleanly (Results 5, 6), and the coherence
transport factor turns out to be neither √n_eff nor a site constant across depth, while being
pooling-ordered within a site (Result 4).

## What to care about most, and why

If you read only four things, read these:

1. **Result 7 + Result 8 (the headline pair).** Not because energy "won" — but because of *how*
   it won. The gauge model was given every advantage a theory can be given: its symmetries were
   verified exactly on the live model before it was asked to predict anything. It still lost, and
   it lost for a *localizable* reason (R8): the damage-carrying structure inside a variance band
   is finer than any energy-shell decomposition can express. This converts a vague "our model
   underfits" into a named object for the next study. The deep lesson: **verified mechanism does
   not imply predictive power at a coarser grain** — you can know exactly what the architecture
   ignores, and still not know what it cares about.
2. **Result 1's inversion boundary.** A disclosed, non-adjudicated row (ε = 0.4) found an exact,
   sign-asymmetric nonlinearity nobody registered: pushing a token's vector *outward* along
   itself is free at any tested amplitude, while pulling it *inward* past its own length flips
   the token's direction and annihilates the model. This is a sharp, geometric, checkable fact
   about how the residual stream stores information — radius is disposable, orientation is not.
3. **Result 3 (the transport tool).** The one unambiguous engineering win: a closed-form way to
   carry an intervention across a normalization layer that actually works (95.4 % gap closure).
   Every "ablate the same subspace at a different site" experiment in this program was silently
   wrong before this; now it has a licensed operator.
4. **Result 10's site-stability.** Two internal sites with visibly different spectra produce
   *the same* level-set dispersion curve to 1.4 %. Nothing we wrote down predicts that. Unexplained
   regularities of this sharpness are rare, and they are exactly where the next law hides.

---

## Part I — the world this study lives in, from the top down

*You can skip this part if you have read the BISPEC/REGRAIN closeouts. Each concept is defined
once, before it is used; every result in Part II names the concepts it stands on.*

### I.1 The residual stream, the "site", and what a cell is

A transformer keeps, for every token, a vector of d = 2048 numbers — the **residual stream**.
Each layer reads this vector, computes something, and *adds* its output back into it. So the
stream at layer L is a running sum of everything layers 0..L−1 wanted to say, plus the token's
embedding. Because everything is additive, there is a clean intervention point: a *hook* that
edits the vector as it *enters* a layer.

A **cell** is one fully specified intervention plus one behavioural measurement:

    x_t  ←  x_t + δ_t      (an "add" cell: inject a vector at every token position t)
    x_t  ←  x_t − c·QQᵀ(x_t − h̄)   (a "delete" cell: remove the component in subspace span(Q))

run on the frozen model, scored by the two readouts below. Everything in this program is built
from cells. The site "L0" means the residual entering layer 0 — the earliest editable point.

### I.2 The two readouts, and why log(1+Δppl)

**Perplexity (ppl)** measures how surprised the language model is, per token, on held-out text
(here: wikitext, with a blank image in the visual slot so the multimodal forward is
in-distribution). Baseline is 22.4258. If an intervention raises ppl to 30, the model got
measurably worse at language; if it raises it to 10¹⁶⁵, the model is destroyed. Damage spans
*eleven-plus orders of magnitude*, so we score cells as **log(1+Δppl)** — on this scale "no
damage" is 0, "doubled the surprise" is ≈ 3.1, and "destroyed" is a few hundred, and *rank
comparisons become meaningful*. Raw Δppl is always reported beside it.

**VQA effect** measures visual question answering accuracy, rescaled so that 0 = the intact
model and 1 = a model looking at scrambled images (the "dead floor" — the score you get when the
image is informationally useless). Rescaling to a measured floor matters: raw accuracy drops are
uninterpretable without knowing where "blind" sits.

### I.3 Σ, eigendirections, bands: "where the data varies"

Collect a million residual vectors at a site and compute their covariance matrix Σ (after
subtracting the mean; the special BOS token is excluded because its vector is ~10× larger than
everyone else's and would masquerade as structure). Diagonalizing Σ gives orthogonal
**eigendirections** ordered by how much variance the data expresses along each — exactly PCA.

The lineage's frozen convention groups these directions into 5 **bands** cut at cumulative-energy
quantiles {50, 80, 95, 99, 100}%. At L0 the result is striking and worth memorizing: the band
ranks are **[1, 10, 575, 880, 582]** — a *single direction* carries 70.2 % of the variance
(band0), the next ten carry 10 % (band1), and the remaining ~2000 directions share the rest.
ATLAS refines the 5 bands into 16 **sub-bands** (again equal-energy splits within each band) —
that refinement is exactly what Result 8 stress-tests.

### I.4 "Energy", and why cells are energy-matched

The **per-token energy** of an injection δ_t is its squared length, expressed relative to the
typical activation size (rms ≈ 2.98 per coordinate at L0, so a token vector has length
≈ √d·rms ≈ 135). An amplitude "ε = 0.2" means every injected δ_t has length exactly
0.2·√d·rms — about 20 % of a typical token vector. For deletions, energy is the fraction of the
data's variance that the removed subspace carried: E(Q) = tr(QᵀΣQ)/tr(Σ).

Why obsess over matching energy? Because *size is the trivial explanation*. Any claim of the form
"perturbations of type A hurt more than type B" is empty unless A and B inject or remove the same
energy. Every contrast in this study is energy-matched by construction, and the realized energy
is measured and banked per cell rather than assumed — a lineage discipline bought with several
prior retractions.

### I.5 The exact symmetries — the small math behind T1 and T2

**T1, the RMSNorm radial gauge.** Every read of the residual stream inside a layer goes through
RMSNorm first:

    RMSNorm(x) = (x / rms(x)) ⊙ (1 + γ),   rms(x) = √(mean(x²))

Dividing by rms(x) erases the vector's overall length. So if you decompose any perturbation into
a **radial** part (along x̂ = x/‖x‖, "same direction, longer/shorter") and a **tangential** part
(perpendicular to x̂, "same length, rotated"), the radial part is *invisible to every normed
read*. Formally: the Jacobian of RMSNorm is (1/rms)·D_{1+γ}·(I − x̂x̂ᵀ), and (I − x̂x̂ᵀ)
annihilates x̂. The only path a radial change can take into the computation is the raw skip
connection (it shifts the mixing ratio between the carried stream and each block's output). A
compass is the right picture: it reports direction, never magnitude. This is a theorem of the
architecture, not a hypothesis — what is testable is whether it is *load-bearing*: does the
model's behaviour actually not care about radial pokes? That is Result 1.

**T2, the softmax key gauge, graded by RoPE.** Attention computes logits qᵀk_j between a query
and every key, then softmaxes over j. Softmax has a shift symmetry: adding the same constant to
every logit in a row changes nothing (softmax(z + c) = softmax(z)). Now suppose you add the same
vector δ to every key k_j. Then every logit shifts by qᵀδ — constant across j — and **no
attention pattern moves, exactly**. That is the key gauge.

RoPE complicates it beautifully. Before attention, each key is rotated in 128 independent 2-D
planes, plane i by angle (position × ω_i), with rates ω_i spanning 1.0 down to 10⁻⁴ per token
(caution: in the HF layout, plane *index* runs opposite to frequency — plane 0 is the fastest).
If you inject a constant vector *before* RoPE, each position rotates it differently — the
injection becomes a position-helix. Decompose that helix, as an attention row sees it, into its
mean across positions (the "retained" part — a constant, hence *gauge*, hence harmless) and the
rest (live). The retained fraction is the Dirichlet kernel |sin(Tω/2)/(T·sin(ω/2))| — near 1 for
slow planes, near 0 for fast ones. So the theory predicts: **pre-RoPE coherent key noise should
hurt more the faster its plane rotates**, because less of it hides in the gauge direction. That
is Result 2's ladder. And a *post*-RoPE constant shift should do exactly nothing — a prediction
so sharp we wired it as an instrument check that is *designed to be able to fail*.

One implementation gem worth knowing: you don't need to modify attention internals to inject
post-RoPE. Injecting the *counter-rotated* vector pre-RoPE (rotate δ backwards by each position's
angle) lands as an exactly position-independent post-RoPE shift, since rotations compose. Exact
by construction, one hook on `k_proj`, certified once against the live model (Gate-0d).

### I.6 n_eff — how many tokens attention really averages

An attention row w (the softmax weights over positions) mixes value vectors. If the row is
one-hot it mixes 1 token; if uniform over n, it mixes n. The graded version is the inverse
participation ratio **n_eff = 1/Σ_j w_j²**. Why care: averaging n *independent* noise vectors
shrinks their amplitude by √n. So if you inject iid noise at every position, attention pools it
down by √n_eff, while a *coherent* injection (same vector everywhere) passes at full strength.
This predicts coherent/iid damage ratio = √n_eff — the "transport law" T3 that Result 4 tests.
Measured fact you need: PG1's attention is dominated by an attention sink, so n_eff is small —
pooled median **3.93** at L0, **2.30** at L14. There is not much averaging to hide behind.

### I.7 Sealed prediction, and why adversarial selection is the strongest test

The failure mode of "fit a model, report its accuracy" is that the model gets graded on the same
distribution it memorized. The lineage's antidote has two parts:

- **Sealed split**: the evaluation items (and here, the evaluation *cells*) are chosen by a hash
  with a fresh salt, never touched during any fitting, and exposed to exactly one scoring run.
  The freeze is mechanical: model parameters and *per-cell numeric predictions* are written to a
  hashed file before any sealed forward exists; the sealed job refuses to run against any other
  bytes. (The critic later verified the scored predictions were bit-identical to the freeze.)
- **Adversarial selection**: among all runnable never-run cells, we selected the 30 where the two
  competing models *disagree most*. Think of grading two students only on the questions where
  their answers differ — agreement questions carry no information about who is right. This
  removes the most common way a fancy model "wins": by riding the easy cells where every model
  agrees.

A model that survives this is not "not yet refuted"; it is *strengthened*, because the test was
built to break it. That is why Result 7's `H_energy-sufficient` is the strongest form of the
energy law the lineage has produced.

### I.8 The model ladder M0 → M3 — four nested guesses about what organizes damage

Each model maps a cell's **descriptor** — numbers computable from the cell's construction plus
banked statistics, *never from a forward pass* — to predicted log-damage:

- **M0 (energy only):** damage = a monotone curve of per-token energy, fit by **isotonic
  regression** — the most general non-decreasing step function. Intuition: sort cells by energy;
  find the best staircase through their damages that never steps down. No parametric form
  assumed; the only belief encoded is "more energy never predicts less damage."
- **M1 (banded metric):** M0 plus a 16-number sensitivity vector — each sub-band's energy share
  of the perturbation gets its own learned weight (fit by least squares on M0's residuals, with a
  small **ridge** penalty: add λ to the normal equations' diagonal so a feature seen in only one
  cell cannot get an arbitrarily large weight — the leash that a degenerate first fit taught us
  to need, see Reporting notes).
- **M2 (gauge quotient):** M1, but the descriptor is first passed through the verified
  symmetries: the radial share of the energy is discounted (T1 says normed reads can't see it),
  K-channel energy is multiplied by (1 − retention²) (T2 says the retained part is gauge), iid
  value-path energy is divided by n_eff (T3's pooling), and the mean-shift size becomes an
  explicit regressor. M2 is the theory block, operationalized.
- **M3:** M2 plus one term c·⟨δ̄, v₁⟩₊² — the "one-sided boundary" candidate direction from the
  parent study (v₁ is a specific direction found by earlier steering experiments; ⟨·⟩₊ means
  only positive overlap counts — the hypothesized boundary only hurts from one side).

All four freeze after fitting; all four stake sealed predictions. Model selection is *not*
performed on fit quality — winner's-curse mitigation is structural, not statistical.

### I.9 The statistics toolbox (all of it, in five paragraphs)

**Spearman ρ** is correlation on *ranks*: replace each list by its ranks, then compute ordinary
correlation. ρ = 1 means the model orders the cells perfectly, even if its scale is nonsense;
ρ = 0 means its ordering is uninformative. We score models on ρ because a susceptibility model's
job here is triage — "which perturbation hurts more" — not calibrated magnitudes.

**Bootstrap confidence intervals**: resample the 20 sealed cells *with replacement* 10 000 times,
recompute Δρ each time, and take the 2.5th and 97.5th percentiles. This gives an honest error bar
that respects the fact that we have 20 cells, not infinitely many, without assuming any
distributional form. "CI-hi < 0.1" then reads: even in the luckiest resamples, M2 essentially
never beats M0.

**Permutation tests**: to ask "could this ordering be chance?", shuffle one variable's labels
many times (or enumerate all shuffles when feasible — for 9 items, all 362 880) and count how
often the shuffled statistic beats the observed one. That count/total is the p-value, exact, with
no model assumed. **Kendall τ** is the rank statistic we permute for tiny samples: the fraction
of item *pairs* the two lists order the same way minus the fraction they order oppositely (the
τ-b variant handles ties).

**Multiple comparisons (Benjamini–Hochberg)**: when a rule family contains several tests, BH at
q = 0.10 sorts the p-values and admits the largest prefix consistent with a 10 % false-discovery
rate. Disclosure from this study: the R-M clauses adjudicate on CIs as frozen and never emitted
per-comparison p-values, so the BH discipline is satisfied vacuously rather than computed — and
no verdict is sensitive to it (see Reporting notes).

**d_eff = 2/CV²** — the dispersion dimension, the cleverest small tool here. Suppose damage is a
quadratic form D(v) = vᵀMv probed with random unit vectors v. If M is effectively 1-dimensional,
different draws land wildly differently (you either hit the direction or you don't) — the
coefficient of variation is large, CV² = 2. If M is spread over m dimensions, draws average and
CV² ≈ 2/m. Invert: **the draw-to-draw variability of a damage family reveals the dimensionality
of whatever form produced it, with zero extra forward passes.** At n = 3 draws the estimate is
ordinal-only (calibrated interval ≈ ±3×); at n = 8 it is good to a factor of 2 (Result 12).

---

## Part II — Results

Each result is stated first (the quotable claim, with its artifact), then **why it is
interesting**, then **what's underneath** — the drill-down to first principles.

---

**R1 — The RMSNorm radial gauge is load-bearing at the residual site, with a sign-asymmetric
boundary at large inward amplitude.** (`results/atlas_t/out/metrics.json`, F-T1.)

Radial-outward injection (δ_t = +ε√d·rms·x̂_t, per-token length matched exactly to every twin) is
inert at EVERY amplitude probed: Δppl = −0.23 / −0.26 / **+0.21** at ε = 0.1 / 0.2 / 0.4, while
the coherence-matched tangential twin does +0.25…+6.8 Δppl at ε ≤ 0.2 and saturates
(+21…+649) at 0.4. Radial-INWARD tracks outward at ε ≤ 0.2 (+0.44 / +0.88) and obliterates at
ε = 0.4 (Δppl ~10¹⁶⁵). The frozen R-T1 verdict of record is `VOID-no-range` — its range guard
measured the tangential draws' direction-spread (1.37→6.83 Δppl across seeds) as "noise" and
missed its own 3× floor by 0.0244. Both readings are reported under the no-swap discipline; the
disclosed second reading (damage ratio 0.100 / 0.115 at ε = 0.1 / 0.2, with every tangential draw
out-damaging every radial cell) sits in the pre-registered `H_radial-gauge` region.

*Why this is interesting.* Two reasons. First, the gauge is not just a theorem about one
sub-module — it holds for the whole 18-layer behavioural pipeline: you can stretch every token
vector by 40 % and the model shrugs (+0.21 Δppl!). The stream's length at a site is, verifiably,
not where information lives. Second, the ε = 0.4 row — included only as a disclosed,
non-adjudicated extreme — found something the theory block never mentioned: **an exact inversion
boundary**. Look at the arithmetic: the inward injection subtracts ε√d·rms from each token's
length. Tokens longer than that just shrink (harmless — the gauge!). Tokens *shorter* than that
get dragged through zero and come out pointing the *opposite way* — same axis, flipped
orientation, which every normed read sees as a different direction entirely. Radius is
disposable; orientation is sacred; and the boundary between them is the token's own norm.

*What's underneath.* (i) The construction: "radial" is per-token (each token moves along its own
x̂_t), so the radial field inherits the data's coherence — mean(x̂_t) aligns 0.82 with the mean
direction. A naive iid tangential control would therefore differ in *two* ways at once (radiality
AND coherence), and the parent study proved coherence alone can be worth 174×. The adjudicated
twin is thus **coherence-matched**: one shared random direction, re-orthogonalized against each
token (amendment AM-6). Single-variable contrasts or nothing. (ii) The VOID: the frozen rule
demanded tangential damage ≥ 3× "seed noise" before adjudicating — but with 3 seeds, the standard
deviation across draws *is* the direction-to-direction physics, not measurement noise (the
identity-hook cell pins true instrument noise at exactly 0). A range guard built on the wrong
noise estimate can spuriously VOID precisely when the twin arm shows interesting direction
variance. The verdict of record stands (rules are never swapped after the fact); the mis-shape is
documented; the data are unambiguous either way.

---

**R2 — The softmax key gauge is exact on the live forward; the RoPE ladder is graded.**
(Same artifact; theorem check designed to be able to fail.)

A coherent post-RoPE key shift — injected exactly, as the counter-rotated pre-RoPE vector,
licensed by Gate-0d's convention certification (attention-pattern reproduction max err
0.0158 < 0.02; cos-table exact at bf16 ULP) — moves the readout by ≈ 0. The pre-RoPE frequency
ladder lands `H_graded`: ρ_S(ω, damage) = 0.408 — damage rises with plane frequency as the
live-energy fraction ε²(1−retention²) predicts, but not monotonically enough to clear the frozen
0.8 bar. Caveat after the claim: at the channel amplitude (κ = 0.2·rms_ch) K and Q sit within
±0.01 Δppl of zero and V's three seeds read +0.14/+0.32/−0.05 — inside its own seed band — so the
K/V/Q ordering (V ≥ Q > K) is a no-range observation; only the K ≈ 0 theorem check is
load-bearing at this amplitude.

*Why this is interesting.* This is what it looks like when a theorem is *checked against the
running system rather than trusted*. The K-gauge prediction is exact math (softmax shift
invariance, §I.5) — but the instrument stack between the math and the measurement (hook placement,
rotation conventions, dtype casts) is not. So the check was wired to be able to fail loudly: had
the counter-rotated injection moved anything beyond noise, that would have meant *our hook is not
where the theorem applies*, and every downstream channel cell would have been wrong. It passed on
the live forward. The graded ladder is the honest middle: the frequency structure is there
(ρ = 0.41 with the predicted sign) but the zero-parameter kernel curve is not the whole story of
how attention reads decohering keys.

*What's underneath.* The one non-obvious accounting step: a pre-RoPE coherent injection's
*harmless* part is its post-RoPE row-mean (that's the gauge direction), so the damage-relevant
energy is ε²(1 − retention(ω)²), rising with ω — the sign of the ladder follows from the gauge,
not from "fast oscillations are destructive" hand-waving. And a trap for reproducers: HF's plane
*index* inverts frequency order (plane 0 is ω = 1.0; plane 127 is ω ≈ 10⁻⁴), so any ladder
statistic must be computed against ω, never against the index. The physical control is 8
Haar-random plane-pairs (random 2-D subspaces, not rotary planes) at identical energies — they
cannot carry a frequency ladder, and didn't.

---

**R3 — Interventions transport by conjugation: 95.4 % of the V1r identity gap closes.**
(`results/atlas_x/out/metrics.json`, F-X1; grid P10 HIT.)

The parent event reproduces exactly (frame-carry gap 0.35503 live vs 0.35503 banked; native
pos-corr 0.1173, baseline 0.9329). The closed-form constrained-least-squares carry through the
RMSNorm Jacobian (Δ = argmin_{Δ⊥x̂}‖J(x)Δ + UUᵀφ(x)‖ per token, two Newton refinements) lands at
pos-corr 0.1009 — **gap 0.0163 ≤ 0.10, closure 0.954** — while removing span(U) at the post-norm
point to 7×10⁻⁴ residual energy and costing +123 Δppl where the frame deletion cost +95 337. The
per-token off-manifold residual (0.13 mean relative) is disclosed: (I−P)φ(x) leaves the RMSNorm
image manifold, so the carry reaches its projection, and that sufficed.

*Why this is interesting.* This is the study's tool win, and it repairs a silent flaw in a whole
genre of interpretability experiment. The genre: "we found an important subspace U at site A; now
ablate it at site B." The parent study proved the natural way to do this — map the *subspace*
through the norm's scaling and delete it — transports the subspace **exactly** yet fails to
transport the *intervention* (0.355 disagreement on a downstream probe). Here is the resolution,
stated so it sticks: **an intervention is an operator, not a subspace.** Carrying the frame
answers "which directions?"; it does not answer "to which point does each activation move?" The
conjugated carry targets the native operator's *output* — solve, per token, for the residual-side
edit whose image under the norm's local linearization equals the post-norm deletion. Result: same
probe effect as the native operation (gap 0.016) at ~1/800th the collateral perplexity damage —
because it stops deleting a superset of the intended object.

*What's underneath.* Three pieces. (i) A **Jacobian** is a function's local linear map: for
RMSNorm, J = (1/rms)·D_{1+γ}·(I − x̂x̂ᵀ), analytic — no autograd needed (and the dry-run checks it
against autograd anyway). (ii) The **constrained least squares**: we want J·Δ = −UUᵀφ(x) with Δ
perpendicular to x̂ (the radial direction is J's null space — putting anything there is wasted).
With J's factored structure the minimizer has a closed form per token: Δ = (1/c)[D⁻¹w − μ·D⁻²x̂],
μ = (x̂ᵀD⁻¹w)/(x̂ᵀD⁻²x̂) — two elementwise ops and two dot products. (iii) Why exactness is
impossible and why that's fine: the norm's outputs live on a curved set (every output has
rms-norm fixed by construction), and the target point (I−P)φ(x) generally steps *off* that set —
no input maps to it. The carry reaches the closest reachable point; the 0.13 disclosed residual
is the price, and closure 0.954 says the price was affordable. Two **Newton refinements** —
re-linearize at the corrected point and re-solve — clean up the curvature error.

---

**R4 — The coherence transport factor is not √n_eff and not a site constant; within a site it is
pooling-ordered.** (F-T4; grid P4 MISS, P5 HIT.)

With n_eff(L14) = 2.30 measured and both predictions journaled *before* any L14 cell ran (§9.3):
the L14 shared-vs-per-token rank-128 removal ratio is **0.981** (window-bootstrap CI
0.965–0.998), excluding both √n_eff = 1.517 and the L0 sealed constant 2.028 — the coherence
premium vanishes at L14. Yet within L0, the per-window shared-minus-iid gap is ordered by the
window's own n_eff (ρ_S = 0.283, permutation p = 0.0011, n = 120; amendment AM-2's statistic —
the spec's 3-tercile ordering test had minimum attainable p = 1/6 and could not fire). What sets
the cross-site factor is the named open question.

*Why this is interesting.* This is a textbook "both rivals lose" outcome, which is more
informative than either winning. The setup: removing the *same* random subspace at every token
("coherent") hurts about 2× more than removing an *independent* random subspace per token
("iid") — at L0. Two candidate laws for that factor: attention pooling (ratio = √n_eff, §I.6) or
"it's just a constant of the site." The experiment that separates them is one number measured at
a second site — and the measured ratio at L14, 0.981 with a tight CI, excludes *both*. The
premium doesn't shrink to the new √n_eff; it disappears. Meanwhile the within-site test says
pooling is *not* irrelevant: text windows whose attention pools over more tokens show reliably
bigger coherence gaps (p = 0.001). So attention pooling shapes the effect where it exists, and
something else — unnamed — switches it off entirely by mid-stack.

*What's underneath.* (i) The paired design: both arms remove rank-128 random subspaces with
matched per-token removed energy; the *only* difference is whether positions share the subspace.
Whatever separates the arms is, by construction, about cross-position arrangement. (ii) The
amendment: the spec froze "order 3 terciles, exact permutation p ≤ 0.05" — but 3 items have only
3! = 6 orderings, so the smallest achievable p is 1/6 ≈ 0.167. **A rule that cannot reach its own
significance threshold can never fire** — this lineage's signature failure mode, caught here
pre-freeze and replaced (AM-2) by a per-window statistic with n = 120, which can. (iii) The CI:
per-window paired bootstrap — resample the 120 text windows, recompute the ratio from window-level
sums — so the error bar reflects text variety, not just 3 seeds.

---

**R5 — The one-sided boundary is not ⟨δ̄,v₁⟩₊ on the banked draws.** (`results/atlas_d0`, F-B1;
grid P6 MISS; zero forwards.)

All nine banked fully-coherent draws (AM-3; regenerated from the seed formula and verified
against the banked realized-R² to < 10⁻⁶ on the parent's own fp64 row path) land with
⟨δ̄,v₁⟩₊ = 0 — every draw is on the boundary's dead side — so the boundary term cannot carry
Arm K's 110× spread; |⟨δ̄,e₁⟩| does not order it either (τ = −0.15). The spread's carrier is
outside both candidate directions; the residual decomposition is banked for the successor. Two
evidence-scope disclosures: the nine pairs are effectively SIX on the ppl readout (the three
sealed-pass rows re-measure the same wikitext windows and are bit-identical to their
discovery-mid twins — AM-3's "independent measurements" holds only on the VQA readout); and a
parent inconsistency is documented — `bispec_k`'s hook injected the fp32 draw of each seed while
its realized-R² row used the fp64 draw, Δr² up to 8.5×10⁻³ (mid draw 2; benign max 2.1×10⁻³).

*Why this is interesting.* The backstory: the parent study found that three *coherent* random
injections of identical size produced damages spanning 110× (2624 / 24 / 52 Δppl) — direction
matters enormously *within* the coherent family, and nobody knows which direction property
carries it. ATLAS's tidiest hypothesis (T5a) said: it's the overlap with v₁, the one direction
already known to have a sign-asymmetric cliff — one mechanism instead of two. The test cost
**zero forward passes**: the injected vectors are reproducible bit-for-bit from their random
seeds, so you can just *recompute* each draw's overlap with v₁ and rank-correlate against the
banked damages. The answer is as clean as a kill gets: the one-sided regressor is *identically
zero* on all nine draws — random directions in d = 2048 essentially never overlap a fixed
direction positively enough to matter — so the term predicts "no differential damage," and cannot
explain a 110× spread. Elegant unification proposed, elegantly dead. The carrier remains the
program's most important unnamed object (it reappears as Result 8).

*What's underneath.* (i) "Zero forwards" science: because every stochastic cell in this lineage
is seeded and its construction code is frozen, banked measurements can be re-analyzed against
*new* hypotheses forever. The regeneration check (recomputed realized-R² equals the banked value
to 10⁻⁹) is what makes that trustworthy. (ii) The degenerate-regressor landing: Kendall τ is
undefined against an all-tied regressor — an early run crashed on exactly this. The frozen rule
now treats "fully-tied one-sided regressor" as a *reachable, informative* outcome (the boundary
term orders nothing), not an error. (iii) The disclosed parent wobble (fp32 vs fp64 draws from
the same seed produce different vectors of the same law) matters only at the 10⁻³ level of
realized R², and is exactly the kind of thing you can only catch because everything is seeded.

---

**R6 — The dormant-gate reservoir exists, v₁ flips it, and it is NOT the boundary's substrate.**
(`results/atlas_b/out/metrics.json`, F-B2; grid P7 MISS.)

Census over the full eval set (54 280 rows/layer): **450/96/27/109** strictly-dormant GeGLU gates
at L0–L3, of which **125/12/6/10 flip under +3σ₁·v₁** (the VOIDed 13 008-row run-1 census read
947/…/372/… — a smaller census sees fewer positives and over-counts "dormant"; run-1 numbers are
audit-only). Capping the flipped population at zero — identity-at-α=0 exact (dev 0.000) after the
pre-specified census repair, random-clamp control ≈ 0.04 — recovers only **0.107** of the
collapse: `H_elsewhere`. The substrate hypothesis is refuted by the clamp built to confirm it;
the reservoir map is the deliverable.

*Why this is interesting.* This is the difference between a *correlate* and a *cause*, done
properly. The hypothesis (T5b) was mechanistically lovely: the MLP's gates (GeGLU pre-activations)
include a population that is silent on all normal inputs; pushing the stream along +v₁ switches
them on; their sudden activation is the collapse; and their finite number even predicts the
observed saturation shape. Step one confirmed the *anatomy*: the silent population exists, and the
traversal genuinely flips 125 gates at L0. Step two asked the only question that matters — **are
the flips doing the damage?** — by capping exactly those gates so they cannot fire during the
traversal. If they were the mechanism, damage should mostly vanish. It barely moved (10.7 %
recovered). A correlate this photogenic failing its causal test is precisely why the causal test
exists.

*What's underneath.* The clamp's integrity pair, which is the craft here. (i) Why cap-at-zero
instead of forcing gates hard off: GELU(x) is *not* zero for mildly negative x (GELU(−0.5) ≈
−0.15), so overwriting a dormant gate's value would itself change the clean forward — the control
would be confounded by its own instrument. Capping at zero is a no-op whenever the gate would
have been ≤ 0 anyway — which is the *definition* of the population being clamped. (ii) Why the
census must run on the evaluation items: run 1 built its "dormant" list from 48 items; the eval
set's tokens activated some of those "dormant" gates, so the clamp had a footprint at zero
traversal (identity deviation 0.056) and the frozen guard VOIDed the run. The pre-specified
re-run censuses the full eval set — after which identity-at-α=0 is exact (0.000) *by
construction*, and the causal reading is clean. (iii) The random-clamp control (cap an equal
number of never-flipping dormant gates) confirms that "any clamping helps" is not what's
happening (≈ 0.04).

---

**R7 — THE HEADLINE. Energy-only survives 20 adversarially-chosen never-run cells; the gauge
metric does not add predictive power at this grain.** (`results/atlas_m_sealed/out/metrics.json`,
F-M1; grid P12 MISS on the author's favourite.)

All four models frozen (`m_freeze.json` sha256 `a053151b…`) with per-cell numeric predictions
before any sealed forward; selection maximized |M2−M0| under coverage caps; 21 cells run once on
the sealed half, 1 VOID replaced, 20 scored. ppl readout: **ρ_S(M0) = 0.695, ρ_S(M1) = 0.161,
ρ_S(M2) = 0.179, ρ_S(M3) = 0.179; Δρ(M2−M0) = −0.517, 10k pair-bootstrap CI [−0.994, −0.090] →
`H_energy-sufficient`.** VQA readout: `H_neither` (ρ 0.24/0.29) — at these amplitudes the sealed
VQA effects sit near the readout's floor (intact 0.575, scrambled floor 0.515), a range
disclosure, not a model claim. M3's sealed predictions differ from M2's by ≤ 0.031 log-damage per
cell — identical in RANK, so Δρ(M3−M2) = 0.000 with bootstrap CI [0, 0] — the P13 coupled
prediction, frozen pre-unblind, hits on the registered statistic. Disclosure: the single VOIDed
cell (rank 0, dead/saturated) was M2's highest-predicted cell (11.43); its 11 sibling cells with
M2 ≈ 10–11 measured ≤ 1.81, so the verdict is robust to the replacement, and the direction of the
one saturation is noted.

*Why this is the most important result.* Hold the two facts side by side. Fact one: the
symmetries inside M2 are *true* — verified live, on this exact model, in this exact study
(Results 1–3). Fact two: the model built from them predicts *worse than knowing nothing but the
poke's size*. Both facts survive scrutiny (the critic recomputed every ρ by hand). The resolution
is not that the theory is wrong — it is that the theory answers a different question than the
one prediction needs. The symmetries tell you what the architecture provably *ignores* (radial
motion, retained key shifts). Prediction needs to know what the architecture *cares about within*
what remains — and there, our 16-sub-band refinement of "where the variance lives" was the wrong
coordinate system entirely (see R8). Meanwhile the humble monotone-in-energy staircase, which
encodes one nearly-unfalsifiable belief, keeps ranking cells respectably — because at fixed
grain, size genuinely is the dominant ordering variable. There is a general lesson for
interpretability here, worth stating plainly: **a verified mechanism buys you exclusions, not
predictions.** The falsification table anticipated exactly this branch and its reading: energy
surviving adversarial selection is *strengthened*, and the gauge structure is scoped to the
theorems themselves.

*What's underneath.* Re-read §I.7–§I.9 and then check the audit trail, because for a sealed claim
the audit trail *is* the result: predictions frozen and hashed before exposure (bit-identical at
scoring, per the critic); the sealed half touched by one job; the VOID handled by the frozen
intercurrent rule (next backup cell in the pre-registered order); the CI a 10k pair bootstrap
over cells; and the coupled P13 prediction — "M3 adds nothing iff R5 killed the boundary term" —
written down *before* unblinding and landing exactly (all sealed cells have v₁-overlap 0, so M3's
extra term contributes ~0 and cannot change any rank).

---

**R8 — Where the gauge model loses is the finding: band sensitivity does not distribute over a
band's interior energy shells.** (Same artifact, per-cell table.)

M2 carried band1's banked catastrophe (white-noise full-band cells at +2236 Δppl — itself the
mean of three draws spanning 6685/23/1) onto band1's interior sub-bands, predicting log-damage
≈ 10–11 where the measured cells do −0.02–1.81. The banked band-grain effect is carried by
structure *finer than* an energy-shell refinement — direction-specific within the band, the same
phenomenon as Arm K's 110× coherent-draw spread and R5's un-ordered carrier. The 20 sealed cells
with all four models' residuals are banked as the lineage's best-characterized anomaly set, each
tagged by descriptor.

*Why this is interesting.* This is the autopsy of R7, and it points somewhere specific. Follow
the reasoning chain M2 executed, because each step *looks* sound: (1) the banked data says
noise confined to band1 — ten directions carrying 10 % of the variance — can be catastrophic
(+2236 Δppl); (2) sub-bands are just band1 split into finer equal-energy shells; (3) so noise in
a band1 sub-band should be roughly as catastrophic. Measured: nearly harmless. The inference
fails at step (3), and the *way* it fails is diagnostic: the band-level catastrophe must be
concentrated on specific directions (or direction combinations) inside the band that an
energy-quantile split does not isolate — a fine, anisotropic structure sitting inside a shell
that variance-accounting treats as homogeneous. Notice this is the *third independent sighting*
of the same ghost: the 110× coherent-draw spread (direction-dependence at full-space grain, R5's
un-ordered carrier) and now shell-interior anisotropy at band grain. One unnamed object, three
fingerprints. Naming it — with a direction-resolved rather than shell-resolved instrument — is
the successor's job, and this study hands it 20 adversarial cells with full descriptors and
residuals as a starting anomaly set.

*What's underneath.* Why did the *fit* believe step (3)? Because the training corpus contained
band-grain cells (where the whole band moves together) and only ~30 sub-band-grain fill-in cells
(one per stratum); with thin sub-band support, least squares distributes the band-level signal
smoothly across its sub-band features — the smoothest story consistent with the data, and the
adversarial selector then bet the sealed battery precisely on the cells where that smooth story
diverges most from M0. Which is the adversarial design *working as intended*: it hunted down the
model's strongest interpolation assumption and broke it in one battery.

---

**R9 — The write law's mechanism premise verifies while the law itself adds nothing.**
(`results/atlas_w/out/metrics.json`, F-W1; grid P8 MISS with its premise confirmed.)

The top data mode's error-coefficient correlation is ρ₁ ∈ [2×10⁻⁶, 1.8×10⁻³] across all 5 layers
× {q_proj, gate_proj} × both proxy losses — the batch-mean gradient starvation T6 derived,
measured directly. But λρ fits the banked Ω profiles no better than λ (Δfit = −0.021 ppl-proxy /
−0.027 vqa-proxy; shuffled-ρ control +0.09/+0.06), and both correlations are *negative*
(ρ_S ≈ −0.72): the write's ordering anti-tracks data variance — the H_offset displacement, now
measured against the gradient's own visibility. Scope: ρ from proxy losses on the frozen base
(disclosed in the estimand). Ω/λ is the named residual object; the per-mode ρ map
(`rho_bank.pt`) is the first task-visibility map of PG1's input modes.

*Why this is interesting.* The background puzzle: across 24 real fine-tunes of this model, the
weight updates put almost *no* energy on the data's dominant direction — the opposite of what
lazy-training/NTK theory predicts (updates ∝ input covariance). T6 offered a beautiful one-line
mechanism: a weight-gradient is Σ_t g_t·y_tᵀ (error signal times input); the top data mode is
nearly constant across tokens ("DC"); so its gradient coefficient is the *batch-mean* error —
which is ≈ 0 for any calibrated model. Prediction one: measure that correlation, it should
vanish. **It does, spectacularly** — ρ₁ never exceeds 0.002 anywhere. Prediction two: correcting
the theory curve by this visibility factor (λ·ρ instead of λ) should explain the *full* write
profile. It doesn't — no better than λ alone. So the mechanism is real and correctly explains why
the top mode is starved, but the rest of the profile's shape (what fine-tuning does across the
*other* 2047 modes) is governed by something the visibility factor doesn't capture. A premise
confirmed and a law killed in the same battery is the cleanest possible outcome for a
hypothesis-to-kill.

*What's underneath.* (i) What ρ_i is: for input-eigendirection u_i, ρ_i = ‖∇W·u_i‖² divided by
its Cauchy–Schwarz ceiling (Σ‖g_t‖²·Σ(y_tᵀu_i)²) — "of the write this mode *could* have
received given the gradient traffic, what fraction did it receive coherently?" Always in [0,1] —
**but only if the gradient, the g-norms, and the input coefficients come from the same tokens.**
An earlier run normalized the VQA-proxy gradient by wikitext-pass statistics and ρ exploded to
10²⁷⁴; the accounting assert caught it, and the repair (accumulate the input Gram inside the same
backward pass) is the reusable lesson: *Cauchy–Schwarz is a same-sample statement.* (ii) The
shuffled-ρ control: permute ρ across modes and refit — if λρ's (non-)improvement came from
pairing information, shuffling would destroy it; the control confirms there was ~none to destroy.

---

**R10 — The max-entropy ensemble does not reproduce the house level-set sampler; mid-stack
dispersion curves are site-stable.** (`results/atlas_d0`, F-N1; grid P9 MISS.)

The Bingham prediction of L8's dispersion curve — journaled and uploaded before L8's curve was
sampled — misses by 0.302 (> 0.10) while the "null's null" constant baseline (L0/L14
site-average) lands at 0.030. The measured surprise behind the constant's win: **L8's house curve
is within 0.0144 of L14's everywhere** (L8 harvested fresh: 1M rows, band ranks
[57, 264, 654, 686, 387], top-1 share 0.165 — spectrally between L0 and L14, yet its curve is
L14's). The per-site level-set geometry appears mid-stack stable, sharpening BISPEC R5's site-leg
question. Caveats after the claim: 3 of the 6 rungs on each of the L8 and L14 legs are
tilt-uncertified (flagged and excluded from the gap statistics, with counts); near-ceiling rungs
are where the MH-within-Gibbs chain mixes slowest (sweep-doubling guard passed at D-suite scale);
the verification legs at L0/L14 show gaps of the same order, so `H_deviates` is not an
L8-specific artifact. The exact sampler (projected-ACG Metropolis-within-Gibbs, moment-checked
two independent ways) upgrades every future em-null regardless.

*Why this is interesting.* Two things, one negative and one positive. The negative: "maximum
entropy" is the physicist's default guess for any constrained ensemble — the most random
distribution of rank-25 subspaces at a fixed removed-energy budget, the Grassmannian analogue of
a gas at fixed temperature. It was a principled candidate closed form for the dispersion curves
the lineage keeps measuring, and it is now dead on a held-out prediction (registered before
sampling, with timestamps). The positive is what beat it: a *constant*. Two sites with clearly
different spectra (top-direction share 0.165 vs 0.103; different band ranks) produce level-set
geometry identical to 1.4 %. No object in our current vocabulary — not the spectrum, not the
max-ent family — explains why mid-stack sites should share this curve. A sharp, unexplained
invariance is a gift: it is precisely the shape of thing that, once named, becomes a law.

*What's underneath.* (i) The dispersion curve: fix a removed-energy target E, sample many rank-25
subspaces achieving exactly E, and measure how *different* their removed-energy operators are
from each other (1 = the constraint leaves them free, 0 = the constraint pins them to one
subspace). Sweeping E from loose to near-ceiling traces how the "level set" of the constraint
closes. (ii) The Bingham family: p(V) ∝ exp(θ·tr(VᵀΣV)) — the unique max-ent tilt at fixed
expected energy; θ is tuned so the ensemble's mean energy hits each rung. (iii) The sampler
craft, because exactness matters when the *claim* is about an ensemble's shape: textbook
rejection sampling (Kent's ACG envelope) measurably starves at strong tilt — we measured the log
rejection constant at ≈ 42, i.e. acceptance e⁻⁴² — so columns are updated by
Metropolis-within-Gibbs instead (any kernel preserving the conditional keeps the Gibbs sweep
exact), validated against quadrature and importance sampling at k = 1 and by sweep-doubling at
strong tilt. Rungs whose tilt could not be certified are flagged and *counted, never scored* —
the one-sided-threshold lesson applied to a sampler.

---

**R11 — A9's mechanism class: fine-grained error–token dependence, not lattice landing.**
(`results/atlas_b`, F-C1; curiosity slice; grid P14 MISS on its registered reading.)

At Δ = 0.8·rms: true quantization error e(x) 0.519, sign-flipped −e(x) 0.915, within-⟨x⟩-quantile
shuffle 2.680, fully permuted 2.204 (log(1+Δppl)). −e(x) is generically OFF the quantization
lattice yet stays 2.4× more benign than permuted — the lattice-landing reading dies; the quantile
shuffle is as bad as full permutation — coarse-marginal alignment dies. What protects the forward
is the perturbation being a fine-grained function of its own token.

*Why this is interesting.* The parent's strangest observation: take a model's quantization error
(the rounding residual each activation would incur) and *deal the error vectors to the wrong
tokens* — identical bytes, identical marginal statistics — and the damage jumps 4.6×. Something
about an error *belonging to its token* is protective. Two candidate mechanisms, separated by two
cheap cells: (a) lattice landing — x + e(x) sits exactly on the quantizer's grid, a structured
point; (b) statistical dependence — the error is a *function of* its token, and that functional
relationship is what the forward tolerates. The sign-flip cell is the scalpel: x − e(x) preserves
the functional dependence but lands *off* the grid. It stays benign (0.92 vs permuted's 2.20) —
so the grid is not the protection. The quantile-shuffle cell sharpens it further: even errors
swapped only among tokens with similar mean activation are as bad as fully-shuffled — so the
dependence that matters is *fine-grained*, not "roughly the right size for this kind of token."
This was the protected curiosity slice: two nearly-free cells that adjudicated a mechanism
question the registered branch table had guessed wrong.

---

**R12 — Susceptibility dimensionality by mechanism, at zero forwards.** (`results/atlas_d0`,
F-D1; grid P11 HIT on the calibration.)

d_eff = 2/CV² calibrates within factor 2 at n = 8 draws for PR ∈ {1, 4, 32, 256} (n = 3 is
ordinal-only, interval ≈ ±3×, as designed). The banked-family map (ordinal, n = 3 families):
P1_mid_coherent 0.73, R1b union-matched **2.66**, P1_benign_coherent 4.60, P3 families
intermediate, R1b marginal-matched **65.9**. Two of the spec's banked motivating reads do not
survive the calibrated instrument: the union-matched family reads LOW, not the 25–37 of spec T4
(that number came from an uncalibrated CV² on a different damage convention), and only the
mid-amplitude coherent family reads ≈ 1. The map is reported as measured; at n = 3 every value is
ordinal.

*Why this is interesting.* Mostly as a lens (see §I.9 for the mechanism: draw-to-draw variability
reveals the dimensionality of the underlying damage form). The mid-amplitude coherent family
reading d_eff ≈ 0.7–1 is a quantitative restatement of the program's ghost: at that amplitude,
coherent damage behaves as if *one direction* carries it — whichever draw happens to overlap that
direction gets the catastrophe. And the calibration table is the honest part: it is the reason
the map's n = 3 entries are labeled ordinal instead of being over-read, and the reason two of the
spec's own motivating numbers were retired on contact with the calibrated instrument.

---

### Instrument results (transferable beyond ATLAS)

1. **Post-RoPE injection as counter-rotated pre-RoPE injection** — exact, no attention surgery,
   certified by one live convention check (Gate-0d).
2. **The conjugated-transport operator** (R3) — closed-form per-token; replaces frame-carry for
   every cross-site ablation move.
3. **An exact Grassmann–Bingham sampler at d = 2048** (projected-ACG MH-within-Gibbs; the Kent
   rejection constant measurably explodes at strong tilt — log M ≈ 42 — itself a usable fact
   about that estimator's regime).
4. **Five instrument defects caught by the D-suite before any GPU spend** (journal E4; plus one
   performance repair) and four more by in-run guards (E9–E12): the ρ-accounting Cauchy–Schwarz
   violation, the census undersampling footprint, the degenerate-LS e⁸⁸⁷ freeze (killed by the
   prediction-sanity guard before exposure), and the §5 parenthetical that contradicted its own
   source artifact (damage-per-unit-energy from the banked S6 cells is band4 338 > band3 114 >
   band1 57 ≈ band2 55 > band0 8.9).

---

## What we do not know

* What carries the coherent-draw spread (R5's open carrier) and equivalently the within-band
  direction structure that broke M2 (R8) — the residual regressions are banked; a
  direction-resolved (not shell-resolved) metric is the successor's object. *This is the
  program's most valuable open question: three independent fingerprints, no name.*
* What sets the cross-site coherence transport factor (R4): 2.03 at L0, 0.98 at L14,
  pooling-ordered within L0, and neither √n_eff nor constant across depth.
* Whether the T-3 channel ordering (V vs Q) holds at amplitudes where the channels have range —
  the theorem check consumed the safe amplitude budget; a κ-ladder re-run is a one-job successor.
* Why mid-stack level-set dispersion curves coincide (R10) — L8 ≈ L14 to 0.0144 despite different
  spectra; the max-ent family does not explain it, and whatever does is a new invariant candidate.
* Whether the sealed VQA readout has any range at grammar amplitudes (R7's `H_neither` is a range
  statement at readout scope).

## Reporting notes

Verdicts of record are never swapped: R-T1 stands as VOID-no-range with the second reading
disclosed (E8; the frozen floor was missed by 0.0244); the §5 control's parenthetical correction
is documented with the artifact numbers (E12); every VOID and every excluded corpus cell is
counted (37 exclusions with reasons in `atlas_corpus.json`; 3 of 6 Bingham rungs
tilt-uncertified on each of the L8 and L14 legs, flagged and excluded from the gap statistics).
Multiplicity: the R-M clauses adjudicate on 95 % bootstrap CIs as frozen; per-comparison
p-values were not emitted, so the BH q = 0.10 family discipline is satisfied vacuously rather
than computed — no verdict is sensitive to it (the ppl clause clears its CI with margin; the
VQA branch uses point-ρ only). Compute: 12 `atlas_*` result prefixes; realized GPU time ≈ 6–8
L40S instance-hours estimated from artifact upload spans — the spec's per-stage GPU-h logging
was not implemented (disclosed as a spec-promise miss). The Arm-X carry used two Newton
refinements after the closed-form step. This document was corrected under an adversarial
artifact-verification pass (critic verdict PASS-WITH-CORRECTIONS; the confirmatory spine —
headline recomputation, frozen-rule adjudication, freeze-hash chain, bit-identical sealed
predictions, pre-unblind timestamps — verified clean; corrections journaled at E14), then
expanded with the pedagogical layer (E15) with no change to any number, verdict, caveat, or
disclosure.

Figures: F-T1..F-T4, F-B1, F-B2, F-N1, F-D1, F-W1, F-X1, F-C1, F-M1 + geometry panels
F-G1/F-G2 at `results/atlas_figs_final/out/` (PNG + PDF, nulls overlaid, provenance footers,
full-sweep rule; regenerated after the critic pass). Registry updates:
`studies/lineage/RESEARCH_INDEX.md` + `studies/lineage/README.md`, committed with the corrected
document.
