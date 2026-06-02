# Chapter 20 — What we don't know

> *A cult-favorite technical book earns trust not by hiding its edges but by mapping them. This chapter
> is the map of our ignorance: the questions Part III opened and did not close, the claims that are ours
> and untested, the n that is 1, and — most important — the specific experiments that would prove the
> book's thesis **wrong.** A thesis you can't imagine refuting isn't science; it's a mood. Here is how
> ours could die.*

---

## The discipline of stating the edge

Everything in Part III was framed as either *confirmatory* (a frozen bet, paid out) or *discovery*
(found, n small, generalization conjectural). This chapter collects the discovery-grade and conjectural
parts in one place and says plainly what would settle each. If you remember one thing: **the strength of
a claim is set by what could refute it**, and a claim with no refutation route is not yet knowledge.

> **The question this chapter earns.** Which parts of the story are *established*, which are *ours and
> untested*, and what observation would make us retract each? (If we can't answer the third for a claim,
> we shouldn't be making it.)

---

## Open problem 1 — the vision-reuse *mechanism* is unidentified

We found that vision is **preserved and re-addressed** (`S_A ≈ 0.93`, Ch 11) — kept, with the adaptation
living in how it's read (the connector re-basis). But *how* the connector re-addresses pre-existing
SigLIP structure — the actual mechanism of the borrow — we have **not** identified. We know *that*
vision is re-used and roughly *where* the adaptation sits (diffuse in the connector); we do not have a
mechanistic account of the re-addressing the way we have `ΔW = δxᵀ` for the language rewrite.

> **Status:** open. We have a *what* and a rough *where*, not a *how.* This is the biggest gap in the
> book — the language side has a mechanism (Ch 16); the vision side has a phenomenon.

## Open problem 2 — n = 1 for the sharpest results

The triple dissociation (enrichment ≠ energy ≠ function, Ch 15) and the green-dashboard summit (Ch 12)
rest on **one model, one fine-tune.** As existence proofs they are valid — *one* counterexample refutes
"encoded ⟹ used," and we have it. As claims about *typicality*, they are unproven. We do not know
whether the *specific* pattern (gain most-enriched-yet-inert; routing carries forgetting; out-of-span
carries install) recurs across models, scales, and fine-tunes, or whether the *magnitudes* are
representative.

> **Status:** existence established, generality conjectural. n = 1 is the right n for "this rule is
> unsafe"; it is the wrong n for "this is how it usually goes." We claim only the former.

## Open problem 3 — the fault-line width hypothesis is *ours* and untested

The **width** metric (Ch 9, `1 − mean causal-use over well-encoded properties`) and the conjecture that
**width ≈ the routing component** (Ch 11, Ch 18) are **our** constructions. We observed a wide fault for
language and a narrow one for vision, and we proposed routing as what sets the width. The
*quantitative* link between routing energy and fault width is a hypothesis we have **not** tested
directly.

> **Status:** ours, untested. Definition is clean; the routing→width link is a conjecture awaiting a
> dedicated experiment.

## Open problem 4 — the out-of-span carrier is unverified

Out-of-span is *causally necessary* for the vision install (in-span reconstruction recovers 0/300
RefCOCO, Ch 15) — but we showed *necessity is not privilege* (a random `ΔW` of equal norm also has an
out-of-span part). So **which** out-of-span structure carries the install — what distinguishes the
functional out-of-span component from a generic one — is **unknown.**

> **Status:** open. We know out-of-span is *needed*; we do not know *what about it* does the work.

## Open problem 5 — generality of the second witness

The second witness (Ch 19) corroborates the *pattern* across domains but shares our methods and priors.
Whether independent groups, on independent systems, find the same holds/does split is **untested by
us.** We have two witnesses; both are ours.

> **Status:** open, and an invitation. The predictions below are written to be runnable by others.

---

## How to kill this book: falsifiable predictions

These are the observations that would refute the thesis. We list them because a thesis is only as
strong as its exposed throat.

1. **If a holds-side instrument reliably predicts capability loss across models** — i.e., if CKA, an SAE
   diff, or a KL gap *tracks* behavioral capability under fine-tuning across many cases — then
   "instrument-blindness is structural" (Ch 17) is **false**, and the green dashboard was an artifact,
   not a law. *Refutes the meta-thesis.*
2. **If capability can be installed by a random-subspace edit** of the right rank (not the specific `ΔW`
   change-subspace) — then **subspace necessity** (Ch 14) is **false**, and capability is a
   *how-much*, not a *which-directions*, property. *Refutes the privileged-subspace claim.*
3. **If, in some model, everything encoded is also used** (width ≈ 0 wherever decodability is high,
   robustly) — then the fault line is **not general**; it would be specific to certain
   subsystems/fine-tunes, and "encoded ≠ used" would lose its status as a default hazard. *Refutes
   generality of the fault line.*
4. **If matching the output distribution *did* install the capability** (close the KL gap, get the task)
   in cases like Ch 14 — then "distribution ≠ capability" is **false** and the proxy is safe after all.
   *Refutes the cheap-talk claim.*
5. **If the language rewrite were *not* full-rank** — if a low-rank instrument *could* capture `ΔW` and
   predict the forgetting — then the structural-blindness argument loses its premise. *Refutes the shape
   claim that drives everything.*

```
   PILLAR (a result)                       TRIPWIRE (what would topple it)
   ─────────────────────────────────────────────────────────────────────────
   instrument-blindness is structural ──►  a holds-side instrument that tracks
                                           capability loss across models
   capability lives in a privileged   ──►  a random-subspace edit installs it
     ΔW subspace
   the fault line is general          ──►  a model where encoded ⟹ used (width≈0)
   distribution ≠ capability          ──►  matching the KL gap installs the task
   the rewrite is full-rank           ──►  a low-rank instrument captures ΔW
                                           and predicts the forgetting
   ─────────────────────────────────────────────────────────────────────────
   one clean observation on any right-hand cell ⇒ the left-hand pillar falls
```

> **Idea box.** Each prediction is a tripwire. We've wired the thesis so that a single clean observation
> on any line above brings down a named pillar. That is what makes it a thesis and not a vibe. If you
> want to do the most useful next experiment, pick a tripwire and try to trip it.

---

## The buried body: distinguish "we didn't" from "it isn't"

> **Buried body.** The hardest honesty in a research book is separating *"we have not shown X"* from
> *"X is false."* This chapter is full of the first kind, and the temptation — for us writing it and you
> reading it — is to round the first into reassurance ("probably fine") or into the second ("so it's
> wrong"). Resist both. "The vision mechanism is unidentified" does not mean there's a problem with the
> finding that vision is preserved; it means the *explanation* is missing. "n = 1" does not mean the
> dissociation is fragile; it means its *typicality* is unestablished. Keep "unproven" and "disproven"
> in separate boxes. Most of what we don't know is in the first box — open, not broken.

> **Convince yourself.** For each open problem above, state whether finding the *opposite* would (a)
> refute a Part III result, or (b) merely fill a gap the result already flagged. *(E.g. identifying the
> vision mechanism (Problem 1) fills a gap — it doesn't threaten "vision preserved"; whereas a
> random-subspace install (Prediction 2) refutes a result. Telling these apart is the skill.)*

> **Spine callback.** The spine — measure ≠ mechanism — stands on the established results (the
> green-dashboard existence proof, the gradient derivation, the cheap-talk graft). What we *don't* know
> is mostly about *generality and mechanism on the vision side*, not about whether the core dissociation
> happened. We've drawn the edge of the map honestly so you can see exactly how far the lit territory
> extends — and where the next expedition should go.

> **Spine callback (closing).** A thesis with its throat exposed, five tripwires laid, and "unproven"
> kept distinct from "disproven." That honesty is not separate from the method — it *is* the method, and
> the final chapter distills it into the one transferable lesson the whole book was secretly teaching:
> how not to fool yourself.
