# Chapter 18 — The vocabulary, nuanced

> *The book is, underneath, an argument that the field's everyday words — "preserved," "features,"
> "capability," "representation" — are used more loosely than the phenomena deserve, and that the
> looseness hides the very dissociations Part III found. This chapter pays the debt: it takes each
> load-bearing term and pins it down three ways — **how the field uses it**, **what we found that
> complicates it**, and **a first-principles definition** you can compute with. This is the conceptual
> spine of the whole program, taught as vocabulary.*

---

## Why a vocabulary chapter, this late

You could not have appreciated these distinctions in Chapter 1 — you hadn't seen them break yet. Now
you have. So we can do what a good glossary does only at the *end*: define each term in light of
everything that went wrong when it was used carelessly. Each entry follows the same template:

> **field's usage** (what people usually mean) · **what we found** (the complication) ·
> **first principles** (the definition you can actually measure).

Read it as the book compressed into its nouns. Every entry ties to a chapter.

> **Idea box.** Every entry below has the same secret shape: the field's word *fuses* two things the
> phenomenon *separates*. "Representation" fuses held-structure with knowledge; "features" fuses the
> activation with the directions; "distribution" fuses outputs with capability; "install" fuses
> adding-a-module with re-weighting. The fix is never a fancier word — it's the **level subscript**
> (preserved *at which level?*) and the **holds/does axis** (which side of the fault line?). Apply
> those two to any term in this chapter and its hidden second meaning falls out.

---

## Representation — what the model *holds*

- **Field's usage:** "the model's internal representation" — vaguely, whatever is inside, often used
  interchangeably with the activation, the features, or "the knowledge."
- **What we found:** representation is the **holds** side, and it can be almost fully preserved while
  capability is destroyed (Ch 12). "Representation preserved" is a real, narrow claim that is
  routinely inflated into "knowledge preserved." It is also **basis-relative** (Ch 2): preserved *up
  to a rotation* is the honest form.
- **First principles:** the set of activation vectors `{h}` the model produces, considered *up to a
  change of frame* — i.e., the **arrangement** (angles, neighborhoods), not the raw coordinates. Read
  by holds-side instruments (Ch 6–7); silent about function.

## Features — the model's *vocabulary of directions*

- **Field's usage:** ambiguous and dangerous. Casually, "the features" = the activation vector `h`
  fed downstream. In interpretability, features = the concept-*directions*.
- **What we found:** a feature is **not** the activation (Ch 6's buried body). Fine-tuning adds **no
  new features** (emergent ≈ 0, Ch 13) yet changes everything — because learning is in the *couplings*,
  not the vocabulary. "Features preserved" is a holds-side fact that says nothing about use (Ch 9).
- **First principles:** directions `dᵢ` such that `h ≈ Σᵢ aᵢ dᵢ`, with strength
  `aᵢ = ReLU(⟨h, eᵢ⟩ + bᵢ) ≥ 0` (encoder `eᵢ`, decoder `dᵢ`; Ch 6). The activation is the *sum*; a
  feature is a *summand-direction*.

## Geometry — the *arrangement* of representations

- **Field's usage:** "the geometry of the representation," often as a stand-in for "the
  representation" or even "the model."
- **What we found:** geometry is rotation-blind arrangement; high geometry similarity (vision 0.93,
  Ch 11) certifies the holds side and is blind to the rewritten map (Ch 7, Ch 17).
- **First principles:** the pairwise-similarity structure of `{h}` (CKA / mutual-kNN), invariant to
  rotation and scale. A holds-side instrument.

## Distribution — what the model *says*

- **Field's usage:** "output distribution," and (the trap) used as a proxy for capability — "it still
  produces the right answers."
- **What we found:** matching the distribution is **cheap talk** — 58% of the KL gap closed, 0% of
  the capability installed (Ch 14). A low-dimensional shadow a low-rank edit can fake.
- **First principles:** the probability vector the model places over outputs (softmax of final
  scores); compared by KL. Holds-side; gameable.

## Computation — what the model *does*

- **Field's usage:** "the computation" / "the circuit," sometimes conflated with the weights, sometimes
  with the activations.
- **What we found:** computation is the **does** side — the map, the routing — and it is where
  fine-tuning's change lives (full-rank re-routing, Ch 13–16). Its *functional* locus (what causally
  carries a capability) need not equal its *parametric* locus (where the weights changed most).
- **First principles:** the map `W` (and the routing it implements, Ch 4), read by *intervention*
  (patching, swap — Ch 8). Does-side; the thing the holds-side instruments are blind to.

## Capability — what the model *can do*

- **Field's usage:** "capability" / "ability," often inferred from internal measurements.
- **What we found:** capability is **re-allocated, not simply added or removed**, and it dissociates
  from every holds-side proxy (Ch 12, Ch 14). It can be present in the representation as *encoded* and
  absent as *used* (Ch 9).
- **First principles:** behavior on the task, scored (Ch 8). The ground truth the other terms are
  proxies for. The only un-gameable one — *make the model do the thing.*

## Encoded vs used — the *fault line*

- **Field's usage:** often merged — "the probe recovers it, so the model uses it."
- **What we found:** **encoded ⇏ used** (Ch 9). Decodability is storage; use is causal dependence.
  The headline (Ch 12) is a maximal gap between them.
- **First principles:** *encoded* = a simple readout `g` recovers `p` from `h` (decodability ≥ τ);
  *used* = ablating `p`'s carrier changes behavior (causal-use). Two separate measurements; their
  gap is the fault-line **width** := `1 − mean_{P: decodability(P) ≥ τ} causal-use(P)` ∈ [0,1] (ours).

## Substrate — a finite resource, *re-allocated*

- **Field's usage:** "the pretrained substrate we build on," implying a stable foundation that new
  skills are *added on top of.*
- **What we found:** the substrate is a **finite resource that gets re-allocated, asymmetrically**, not
  a foundation built upon. Vision is re-addressed (kept, 0.93); language is overwritten (rewritten,
  0.16, and its original capability lost — Ch 11–12). Building on it can *consume* it.
- **First principles:** the pretrained weights as a fixed budget of directions/couplings; fine-tuning
  redistributes that budget rather than appending to it. "Build on" is, mechanically, "spend."

## Install / installation — *three layers that dissociate*

- **Field's usage:** "the fine-tune installed capability X," as if a module were slotted in.
- **What we found:** "install" has at least three dissociable layers — **feature**-install (≈0; no new
  directions, Ch 13), **capability**-install (by *re-weighting* inside the ΔW change-subspace at
  ~eff-rank, not by adding a module, Ch 14), and **locus** (diffuse, not concentrated, Ch 11-B). A
  capability is "installed" by re-routing existing parts, not by addition.
- **First principles:** capability appears via an edit inside the *specific* change-subspace `ΔW`
  wrote, at ~its effective rank; random/low-rank subspaces fail (subspace necessity, Ch 14/16). Not a
  module; a re-weighting.

## Content-addressable retrieval — *lookup borrows, function may not*

- **Field's usage:** loosely "retrieval," or our own earlier shorthand "retrieval-geometry" (which is
  **not** a standard term of art — we flag that honestly).
- **What we found:** the part of capability that is *lookup by resemblance* (Ch 4) can be **borrowed**
  across a fine-tune with a narrow fault line (vision 0.93), while the broader function is rewritten —
  the fault width ≈ the routing component (this last link is **ours**, untested).
- **First principles:** content-addressable retrieval = `out = Σⱼ softmax(q·kⱼ) vⱼ` over a
  linear-representation geometry (Ch 2, Ch 4); associative-memory lookup (Hopfield-style, Ramsauer
  2020 arXiv:2008.02217; retrieval heads, Wu 2024 arXiv:2404.15574). "Retrieval-geometry" is our
  shorthand for this, *not* a literature term — do not cite it as one.

## Emergent / preserved — predicates that need a *level subscript*

- **Field's usage:** "emergent capability," "preserved knowledge" — stated without a level.
- **What we found:** both are *level-relative* (Ch 0). "Preserved" can be true at features, false at
  capability, in the same model. Stated without a level, they are category errors (Ch 0's buried
  body).
- **First principles:** always write `preserved_at(level)` / `emergent_at(level)` for level ∈
  {distribution, geometry, features, computation, capability}. A bare "preserved" is undefined until
  the subscript is supplied.

---

## The buried body: most disagreements are vocabulary collisions

> **Buried body.** Re-read the entries and you'll notice the same shape every time: the field's word
> *fuses* two things the phenomenon *separates* — representation-vs-knowledge, feature-vs-activation,
> distribution-vs-capability, encoded-vs-used, install-as-add vs install-as-reweight, preserved-here
> vs preserved-there. **Almost every confusion in this subject is a vocabulary collision: one word
> doing the work of two distinguishable measurements.** The cure is not new jargon — it's the *level
> subscript* and the *holds/does* axis applied relentlessly. When two careful people disagree about
> whether a model "preserved" something, they are almost always answering at two different levels with
> the same word. Make the level explicit and the disagreement usually dissolves.

> **Convince yourself.** Take any claim of the form "fine-tuning preserved the model's X." Rewrite it
> with (a) a level subscript and (b) a holds/does label, then state which instrument settles it.
> *(E.g. "preserved its knowledge" → "preserved_at(features) [holds, SAE diff] but not
> preserved_at(capability) [does, behavioral eval]" — and now it's a testable pair of claims, not a
> slogan.)*

```
   the whole vocabulary, sorted by the spine

   HOLDS side                │ names the     │ DOES side
   (read above the line)     │ fault itself  │ (read below the line)
   ──────────────────────────┼───────────────┼────────────────────────
   representation            │ encoded/used  │ computation
   features (directions)     │ install       │ capability
   geometry (arrangement)    │ substrate     │
   distribution (outputs)    │ width         │
   ──────────────────────────┴───────────────┴────────────────────────
   field's error: use a HOLDS word to make a DOES claim
   ("features preserved" ⟹ "knowledge preserved"). The line forbids it.
```

> **Spine callback (closing).** The vocabulary, pinned: every term lands on one side of the spine
> (holds: representation, features, geometry, distribution; does: computation, capability) or names the
> fault line itself (encoded/used, install, substrate, width). With the words honest, the next chapter
> asks whether the *phenomenon* travels: does the same holds/does split show up in a completely
> different system? A second witness.
