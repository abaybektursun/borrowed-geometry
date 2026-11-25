# Chapter 15 — What "re-weighting" actually is

> *We know the change is featureless (Ch 13), full-rank (Ch 13), located in a privileged subspace
> (Ch 14), and unreachable by matching outputs (Ch 14). One question is left: **inside** that
> full-rank weight change, what is mere rescaling, what is genuine re-wiring, what reaches outside the
> old space — and which part carries the function? Answering it requires a measurement the prior
> literature skipped: a **null that counts dimensions.** With it, we find that the most anomalous part
> of the change is functionally inert, and the function lives in two other places. This is the book's
> sharpest discovery, and we label it as one.*

---

## Splitting the change into kinds

Take the full-rank weight change `ΔW` and read it in the base model's own SVD basis (Chapter 3):
form `M = Uᵀ ΔW V`, where `U`, `V` are the base model's singular directions. Then every entry of `M`
has a meaning (Chapter 3, Chapter 16):

- the **diagonal** of `M` is **gain** — rescaling each existing direction's *existing* input→output
  pairing (make direction `i` stronger or weaker, *same* pairing).
- the **off-diagonal** of `M` is **routing** — sending what comes in along direction `j` out along a
  *different* direction `i` (a *new* pairing; Chapter 4's re-addressing).
- whatever `ΔW` does *outside* the span captured by this basis is **out-of-span** — writing toward
  directions the base model's output side didn't use (Chapter 5's `δ` pointing somewhere new; this is
  meaningful only relative to a truncation — Chapter 3's buried body).

> **The question this chapter earns.** Of these three — gain, routing, out-of-span — which is *real*
> structure (not what you'd get by chance), which holds the *energy*, and which does the *work*? The
> naive guess is that these three rankings coincide. They don't, and that's the discovery.

---

## The measurement the field skipped: count the dimensions

Here is the methodological heart of the chapter — the move that separates our reading from the prior
literature's.

If you just compare *raw energy* (Chapter 3: `Σσ²` in each part), routing wins overwhelmingly — it
holds about **half** the in-span energy, the diagonal holds a sliver. Prior work that split weight
changes this way (magnitude-vs-direction analyses, diagonal-vs-off-diagonal analyses) looked at raw
energy, saw off-diagonal dominate, and concluded "it's mostly routing." But that comparison is
**rigged by counting.**

Why rigged? In an `r×r` matrix `M`, the diagonal has `r` entries; the off-diagonal has `r² − r ≈ r²`.
There are vastly more off-diagonal slots. So even a *completely random* change — structureless noise —
would put almost all its energy off-diagonal, simply because that's where almost all the entries are.
A random matrix gives the diagonal only about `1/r` of the energy by pure dimension-counting. Reporting
"off-diagonal holds more energy" is, to first order, reporting "there are more off-diagonal entries."
It tells you nothing about *structure.*

> **Idea box — the dimension-counting null.** Don't ask "how much energy is in this part?" Ask "how
> much energy is in this part *compared to what pure chance would put there*?" Build a matched-random
> baseline — a change with the same size but no structure — and measure each component's energy *as a
> multiple of its random expectation.* A component at 1× is exactly what chance predicts (no
> structure). A component at 18× is genuinely, anomalously concentrated. **Enrichment over the null,
> not raw energy, is the measure of structure.** This null is what the prior literature omitted, and
> it changes the conclusion.

> **Convince yourself.** A diagonal holds 0.5% of the total energy. Is it negligible? *(You can't say
> yet — you need the null. Dimension-counting predicts the diagonal should hold ~`1/r` of the energy by
> chance; if `r` is large, `1/r` is tiny, so 0.5% could be **far above** chance. Raw energy says
> "negligible"; the null might say "the single most anomalous part." Same number, opposite verdicts.)*

---

## The result: enrichment ≠ energy ≠ function

Run it properly — the frozen pre-registration (`w12-gain-routing-prereg` @ `0f4d81b`; base→pt language
model, 182 decoder matrices, against the matched-random null). Three components, and they rank
*differently* on three different questions. That triple disagreement is the finding.

**By enrichment (structure over the null):**

> **Exact-gain is 18× its matched-random baseline** — the single most anomalous component of the whole
> weight change. The diagonal is wildly more concentrated than chance. *This is the thing the
> raw-rotation literature missed entirely*, because without the null it's buried under routing's energy.

**By energy (raw magnitude):**

> **Routing holds ≈50% of the in-span energy**; gain holds only **~0.5%**. By magnitude, routing
> dominates and gain is a rounding error. (And routing's energy is only ~1.37× its null — i.e. routing
> is *large* but barely *enriched*: it has lots of energy mostly because it has lots of entries.)

**By function (causal role — the does-side test, Chapter 8):**

> - **Routing carries the text-forgetting.** Reconstruct `ΔW` from the routing component alone and the
>   forgetting reproduces (R_cap 0.98); from gain alone, it largely doesn't (0.30). The function that
>   *broke* text-QA lives in routing.
> - **Out-of-span carries the vision install.** Reconstruct from the in-span part only and it recovers
>   **0/300** RefCOCO; the full change recovers 0.33. The out-of-span component is *causally necessary*
>   to install vision — even though by magnitude it sits right at the null. (*But necessity is not
>   privilege:* a random `ΔW` of equal norm also has an out-of-span part. Necessary ≠ special.)
> - **Gain — the most enriched component — is functionally inert.** The thing that is statistically
>   most anomalous does the least.

```
                       gain (diag)   routing (off-diag)   out-of-span
   enrichment vs null     18×  ◄──HIGH    1.37×              ~1× (at null)
   energy (magnitude)    ~0.5%           ~50%  ◄──HIGH       at null
   function (causal)     inert           forgetting ◄         install ◄
   ─────────────────────────────────────────────────────────────────────
   winner differs on every row  →  enrichment ≠ energy ≠ function
```

> **Numbers, sourced.** All figures: W12, frozen `w12-gain-routing-prereg` @ `0f4d81b` (conceptual note
> §7 / App. D). DISCOVERY-grade, n=1 (one model, one fine-tune) — see the honesty note below.

Three questions — *what's structured? what's big? what does the work?* — and **three different
answers.** The most enriched part (gain) is inert; the biggest part (routing) carries the forgetting;
the part at the null in magnitude (out-of-span) carries the install. These three notions, which one
would casually assume travel together, are **independent.**

> **Idea box — the triple dissociation.** *Enrichment ≠ energy ≠ function.* "Most anomalous," "most
> energy," and "most important" point at three different components. You cannot read function off
> magnitude (routing is big *and* functional, but out-of-span is small *and* functional). You cannot
> read function off enrichment (gain is most enriched *and* inert). Structure, size, and role are
> three axes, not one. This is the chapter's whole lesson, and it generalizes far past this model.

---

## Show the discovery: what three papers were missing

> **Discovery aside.** Prior work split weight changes into magnitude-vs-direction and
> diagonal-vs-off-diagonal — same `M = UᵀΔWV` decomposition we used. Why did they miss the gain
> enrichment? Because they compared **raw energy** and stopped. Raw energy says "routing dominates,
> diagonal is negligible," full stop — a true statement about magnitude that is *silent about
> structure.* The one move that surfaced the finding was adding the **dimension-counting null**: once
> you ask "compared to chance," the negligible-by-energy diagonal becomes the most-anomalous-by-structure
> component. The discovery wasn't a new model or a new probe — it was *the right denominator.* You could
> have made it yourself, on their data, by dividing by the random baseline. That's the most useful kind
> of discovery to show a reader: not "we had better equipment," but "we asked the measurement to be
> honest about chance."

---

## The buried body: "re-weighting" is a mixed bag, and magnitude lies

> **Buried body.** The single hardest thing here is to *not* collapse the three axes. "Re-weighting"
> sounds like one thing; it is at least three (gain, routing, out-of-span) that disagree on every
> measure. And the deepest trap is **magnitude**: the component with the most energy (routing) is *a*
> functional carrier, which tempts you to conclude "energy = importance" — but the out-of-span carrier
> sits at the null in magnitude and is *also* necessary, and the most enriched component (gain) has
> almost no energy and does nothing. **Energy is not importance; enrichment is not importance;
> importance is a separate, causal question** (Chapter 8). The only way to know what a component does
> is to reconstruct from it and test the behavior. Inspection of magnitude — even clever,
> SVD-basis magnitude — cannot substitute for the causal test. (This is the green dashboard's lesson,
> one level deeper: even *inside* the weight change, the measure is not the mechanism.)

---

## Honesty note: this is a discovery, n=1

This chapter reports a **discovery**, not a confirmation, and the distinction matters (Chapter 21).
The triple dissociation was found on **one** model and **one** fine-tune (n=1). We frame it exactly as
an existence result deserves: it shows that enrichment, energy, and function *can* come apart — which
is enough to refute "they're the same thing" — but it does **not** establish how general the specific
pattern is. The pre-registration was frozen before unblinding (`@ 0f4d81b`), so the *interpretation*
wasn't fitted to the result; but the *generalization* beyond this case is explicitly marked as
conjecture, not finding. Saying so is not hedging — it's the difference between "we proved X is
possible" (true, n=1 suffices) and "we proved X is typical" (not claimed).

> **Spine callback.** Even within the weight change — the *mechanism* itself — the measures (energy,
> enrichment) do not track the function. The most anomalous part is inert; the function hides in a big
> part (routing → forgetting) and a null-magnitude part (out-of-span → install). *The measure is not
> the mechanism* holds recursively: it's true of the model, and it's true of the change inside the
> model. To find the mechanism, you always have to do the causal test.

> **Spine callback (closing).** "Re-weighting" decomposed: gain (enriched, inert), routing (big,
> carries forgetting), out-of-span (at the null, carries the install) — three axes that disagree,
> surfaced only by counting dimensions. We've now fully autopsied `ΔW`. The last move of Part III is to
> step back and ask *why* it had to take this shape — and that's already done: Chapter 16 derived every
> piece from `ΔW = δxᵀ`. Chapter 17 closes the loop: why the instruments were *structurally* doomed to
> miss all of it.
