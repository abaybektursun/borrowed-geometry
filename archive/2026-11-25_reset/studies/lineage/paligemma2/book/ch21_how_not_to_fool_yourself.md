# Chapter 21 — How not to fool yourself

> *Feynman's rule: "The first principle is that you must not fool yourself — and you are the easiest
> person to fool." This book is, underneath the PaliGemma findings, a manual for one specific way of
> not fooling yourself: the way that catches a green dashboard before you publish it. The findings will
> age; the method won't. This final chapter distills it into a handful of rules you can carry to any
> model, any claim, any field.*

---

## The one rule, and why everything else serves it

If you forget the whole book, keep this:

> **If you want to know what a model can do, make it do the thing.**

Every error in Part III's cautionary tales — the green dashboard (Ch 12), the 58%/0% graft (Ch 14), the
energy-dominant-but-inert routing read (Ch 15) — is the same mistake: trusting a *measure* (a proxy,
read at rest, on the holds side) as if it were the *mechanism* (capability, read by acting, on the does
side). The one rule cuts straight to the mechanism: don't measure a shadow of the ability, *exercise the
ability.* The rest of this chapter is the supporting cast of habits that make the one rule hard to evade
— including evading it *accidentally*, which is the dangerous way.

---

## Rule 1 — Cross the fault line: causal beats correlational, always

Holds-side instruments (features, geometry, distribution) read what the model *holds*; they correlate
with capability and come apart from it exactly when you intervene — which is exactly when you care (Ch
7–9, 17). So:

> Never certify a *does*-side claim (capability, "it uses X," "the skill is installed") with a *holds*-side
> instrument (a probe, CKA, a KL gap). For a does-side claim, use a does-side test: behavioral eval, and
> when the locus matters, a **causal swap/patch** (Ch 8, Ch 12).

> **Idea box.** Inspection finds correlations; intervention finds causes. The green dashboard is what a
> pile of correlations looks like when the cause has moved out from under them. The cure is one
> intervention. One swap that restores the capability (Ch 12) outweighs a hundred green probes.

> **Convince yourself.** You're reviewing a claim: "fine-tuning preserved the model's reasoning,
> shown by 0.95 representational similarity." What single experiment do you demand? *(A behavioral eval
> of the reasoning task — and ideally a swap localizing any change. Similarity is holds-side; the claim
> is does-side.)*

---

## Rule 2 — Freeze the bet before you look (pre-registration)

With enough instruments you can always find a number that flatters the story you wanted. The defense is
to commit, in version control, to *which* measurement and *what it will mean* — **before** unblinding
(Ch 10).

> Write down the comparison, the threshold, and the interpretation; commit it (timestamp + hash); *then*
> compute. Bind yourself to the meaning you chose before you saw the answer. (Our sharpest result, Ch 15,
> is believable precisely because its interpretation was frozen at `0f4d81b` before the data spoke.)

> **Margin voice.** Pre-registration feels like it slows you down. It speeds up the only thing that
> matters — *being right* — by making "fit the story to the data after the fact" structurally impossible.
> The timestamp is doing the trusting so the reader doesn't have to trust you.

---

## Rule 3 — Always ask "compared to chance?" (the right denominator)

The discovery of Chapter 15 came from one move: dividing by a **dimension-counting null** instead of
reading raw magnitude. The most anomalous component was invisible until we asked "how much energy is here
*versus what chance would put here?*"

> For any "this part is big / important / special" claim, build a matched-random baseline and report the
> ratio to it, not the raw number. Raw magnitude conflates *structure* with *how many slots there are*
> (Ch 15). A number without its null is half a measurement.

> **Trap box.** "Component A holds 50% of the energy, so it's the important one." Maybe A just has the
> most *entries* (dimension-counting). Without the null, you can't tell structure from counting — and
> you'll miss the 18×-enriched, 0.5%-energy component that's doing something genuinely anomalous (or, as
> it happened, genuinely *nothing* — Ch 15's gain). The null is what lets you separate big-by-chance from
> big-by-structure.

---

## Rule 4 — Trace every number to a committed computation

A number copied from prose, memory, or a previous paper is a number you can no longer audit — and small
inconsistencies (a final-step mean vs a best-checkpoint mean) drift just enough to flip a conclusion on a
tight margin. This is not hypothetical; it caused real retractions in this very project.

> Every number you report must trace to a *committed computation at a named stage* (App. D) — recomputed
> from the canonical source, never transcribed. Cite the source file and the commit. If you can't trace
> it, you can't claim it.

> **Idea box.** "Where did this number come from?" should have a one-word answer: *recomputed* (with a
> path and a hash). If the answer is "a paper said" or "I remember," it's not a measurement yet — it's a
> rumor with a decimal point.

---

## Rule 5 — Label the strength of every claim: ours / consistent-with / predicted-by

The same sentence can be a discovery, a corroboration, or a deduction, and conflating them is how
over-claiming happens (Ch 19, Ch 20).

> Tag each claim:
> - **ours** — a finding/definition we introduced (e.g. the fault-width metric, the triple
>   dissociation). Owned, with its n and its untested generalizations stated.
> - **consistent-with** — agrees with prior work without being entailed by it (e.g. the second witness;
>   a rotation signature matching another group's). Corroboration, not proof.
> - **predicted-by** — strictly entailed by an established result or our own math (e.g. "no new features"
>   from `ΔW = δxᵀ`). The strongest tag; use it only when the entailment is real.
>
> Never inflate *consistent-with* into *predicted-by*, or *ours-at-n=1* into *established*.

---

## Rule 6 — Verify citations at the level of the claim

An arXiv ID is not a verification. A real reference can be cited for something it doesn't say. (We caught
ourselves over-claiming the literature *twice* — once a fabricated mapping, once an inverted one.)

> Before a citation enters a claim, verify the *mapping*: does this specific source actually support this
> specific sentence? Check the claim, not just that the paper exists. And drop anything you can't
> verify — including, in our case, a future-dated preprint that couldn't exist and a "term of art" that
> turned out to be our own shorthand (content-addressable "retrieval-geometry" is **ours**, not the
> field's — Ch 18).

---

## Rule 7 — Own your n, and keep "unproven" apart from "disproven"

A single clean counterexample is enough to refute a universal ("encoded ⟹ used") — so n = 1 is the
*right* n for an existence claim and the *wrong* n for a typicality claim (Ch 20). And most of what you
don't know is *unproven*, not *disproven* — different boxes.

> State your n and what it licenses. "We showed X is *possible*" (n = 1 suffices) is not "we showed X is
> *typical*" (it doesn't). And when you list what you don't know, mark each as a *gap* (unproven) or a
> *threat* (would disprove) — never round "we haven't shown it" up to "it's fine" or down to "it's
> wrong."

---

## The buried body: the easiest person to fool is the one who already has the answer

> **Buried body.** Every rule above is a defense against the *same* adversary: your own desire for the
> result to be true. The green dashboard is seductive *because* it tells you what you hoped — the model
> kept what it knew. Pre-registration, the null, causal tests, claim-tagging, citation-verification, n-
> honesty — these aren't separate virtues; they're six locks on the one door through which motivated
> reasoning enters. The deepest skill in this book is not SVD or attention or the gradient. It's the
> reflex to be *most* suspicious of the measurement that gives you the answer you wanted. When the
> dashboard is green and you're pleased, that is precisely the moment to go run the swap.

> **Convince yourself.** Which rule would have caught each cautionary tale? (Green dashboard → Rule 1,
> cross the fault line; 58%/0% graft → Rule 1 again, behavioral test of the proxy; energy-dominant-inert
> routing → Rule 3, the null; a retracted number → Rule 4, trace it; an over-cited paper → Rule 6.) *Each
> failure has a matching rule — because the rules were distilled from the failures.*

```
   RULE                                   CATCHES THIS FAILURE
   ─────────────────────────────────────────────────────────────────────
   1  make it do the thing (cross fault)  green dashboard; 58%/0% graft
   2  freeze the bet (pre-register)       story-fitting after unblind
   3  divide by chance (the null)         "50% energy = important" (Ch 15)
   4  trace every number to source        retracted final-vs-best numbers
   5  tag claim strength                  ours-at-n=1 inflated to "established"
   6  verify cites at the claim           fabricated / inverted lit mapping
   7  own your n; unproven ≠ disproven    n=1 read as "typical"
   ─────────────────────────────────────────────────────────────────────
   the adversary every rule fights: your own wish for the result to be true
```

---

## The method, in one breath

> Make the model do the thing (Rule 1). Decide what the result will mean before you look (Rule 2). Divide
> by chance (Rule 3). Recompute every number from source (Rule 4). Tag every claim's strength (Rule 5).
> Verify every citation at the claim (Rule 6). Own your n and keep unproven apart from disproven (Rule
> 7). Above all: be most suspicious when you're most pleased.

The PaliGemma findings are the proof of concept. The method is the transferable part — it would have
caught the green dashboard in any model, and it will catch the next one in models we haven't built yet.

> **Spine callback (closing).** The whole book was one long lesson in not mistaking the measure for the
> mechanism — and not mistaking it is, finally, a *discipline*, not an insight: cross the fault line,
> freeze the bet, divide by chance, trace the number, tag the claim, verify the cite, own the n. *The
> measure is not the mechanism* — so go measure the mechanism, by making the model do the thing, and be
> hardest on yourself exactly when the lights turn green.
