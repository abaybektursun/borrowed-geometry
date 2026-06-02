# Chapter 2 — Directions mean things

> *Chapter 1 found that a layer makes a vector `h` — a point in a high-dimensional space, the
> "holds" side of the spine. But a point by itself is mute. This chapter gives it a voice: in these
> spaces, **directions carry meaning**, and "how much of a concept is present" is a projection onto
> a direction. This is the single idea that makes "reading what a model holds" possible at all.*

---

## If `h` is a point, what could a direction mean?

We left Chapter 1 with a puzzle. The model's state is a point in a 2000-dimensional space. Fine —
but a bare point doesn't *mean* anything. If I tell you the model's activation is the point
`(0.3, −1.2, 0.0, …)`, you've learned nothing. How does a list of numbers come to represent
"this sentence is a question about geography"?

The answer is the conceptual cornerstone of all interpretability, and it's worth stating before we
earn it:

> **Concepts live in directions, not in points.** A *direction* in activation space can stand for a
> property ("is-a-question," "about-geography," "formal-tone"), and how strongly that property is
> present in a given `h` is **how far `h` points along that direction.**

Once directions mean things, the mute point starts talking: you ask it "how much geography?" by
measuring its extent along the geography direction. The rest of this chapter is the small amount of
geometry that makes "how far along a direction" precise — and one warning about what a direction
does *not* mean.

---

## The smallest concrete case: one concept, one arrow

Picture the simplest possible version. Forget 2000 dimensions; take a plane, and suppose there is
a single direction — an arrow `d` — that means "formality." Sentences that are very formal produce
activations far out along `d`; casual ones produce activations far out the *opposite* way; neutral
ones sit near the middle.

```
        formal
          ▲  d
          │        • "I write to inform you..."   (far along d)
          │   • "Dear Sir,"
   ───────┼───────────►
          │   • "hey"
          │        • "lol same"                   (far along −d)
        casual
```

To read "how formal is this activation `h`?" you don't look at `h`'s raw coordinates. You ask: *how
much of `h` lies along `d`?* That single number — `h`'s extent in the `d` direction — is the
formality reading. The concept was never a coordinate of `h`; it was a **direction through the
space**, and the reading is a projection onto it.

> **Idea box.** A direction is a question, and projection is the answer. The direction `d` asks
> "how much of *this property*?" Projecting `h` onto `d` gives the amount. Different concepts are
> different questions = different directions; one point `h` answers all of them at once, each by a
> different projection. *That* is how one vector holds many concepts simultaneously — the seed
> we planted in Chapter 1's "convince yourself."

---

## Naming it: dot product, projection, span

We need exactly three pieces of geometry — no more (Law 9). Each is a one-line tool.

- **Dot product** `⟨h, d⟩ = Σ_i h_i d_i`. The basic measure of alignment between two vectors. If `d`
  is a unit vector (length 1), then `⟨h, d⟩` is precisely **how far `h` extends along `d`** — the
  projection, the "amount of `d` present in `h`." This is *the* operation for reading a concept off
  an activation. (Every probe in this book is, at heart, a dot product with a learned direction.)
- **Projection.** Decompose `h` into "the part along `d`" plus "the part perpendicular to `d`":
  `h = ⟨h, d⟩ d + h_⊥`. The first piece is what the `d`-question sees; `h_⊥` is everything `d` is
  blind to. To *remove* a concept from `h` (the ablation of Chapter 9), you throw away the `d`
  part and keep `h_⊥`. Reading is keeping the `d` part; ablating is discarding it. Same
  decomposition, opposite halves.
- **Span.** The set of all vectors you can build from a collection of directions (all their
  weighted combinations). When we later say a weight change is "in the span of the pretrained
  activations" (Chapter 16), we mean: built entirely out of directions the model already had —
  no genuinely new direction introduced. "Span" is just "the directions reachable from this set."

> **Convince yourself.** If `d` is a unit direction and `h` happens to be perpendicular to `d`,
> what is `⟨h, d⟩`, and what does that say about the concept `d`? *(Zero — the concept `d` is
> completely absent from `h`; `h` lies entirely in `d`'s blind spot `h_⊥`.)* Now: can two different
> concepts share *almost* the same direction? *(Yes — and then a single `h` can't cleanly separate
> them; nearly-parallel directions interfere. Hold that thought for superposition, Chapter 6.)*

---

## The buried body: a direction means nothing without a basis

Here is the one warning, and it is the buried body of the chapter — quiet now, decisive in
Part III.

A direction is a *relative* object. The arrow `d` only means "formality" relative to a particular
arrangement of the space. If you **rotate the whole space** — relabel all the axes — the *same
concept* now points in a different direction in the new coordinates, even though nothing about the
model's actual behavior changed.

> **Buried body.** "The concept is in direction `d`" is a statement *relative to a basis*. Rotate
> the space and `d`'s coordinates change while the concept is untouched. So you can **never**
> conclude "the representation changed" from "the coordinates changed" — the coordinates can change
> under a pure rotation that preserves every concept and every relationship. This is precisely why
> (Chapter 1's buried body, now sharpened) we measure preservation with rotation-blind tools, and
> why Chapter 11 can say the vision tower is "preserved up to a change of frame": its concepts kept
> their *arrangement* (the angles between directions) even as their *coordinates* were relabeled.

> **Trap box.** "Every coordinate of the activation changed after fine-tuning, so the representation
> was destroyed." False. A rotation changes every coordinate and destroys nothing. The meaningful
> question is whether the *relationships between directions* (angles, projections) survived — not
> whether the numbers in some fixed basis did. Coordinate change ≠ representation change.

---

## Why this is the engine of the whole book

Everything we'll do to "read what a model holds" reduces to this chapter:

- A **probe** (Chapter 9) learns a direction `d` and reports `⟨h, d⟩` — "how much of the property
  is encoded." Reading a concept = a dot product with a direction.
- A **feature** (Chapter 6) *is* a direction `d` (with the activation written as a sum of such
  directions, `h ≈ Σ aᵢ dᵢ`). Features are this chapter's "concept arrows," made into a dictionary.
- **Geometry** (Chapter 7) is the full set of angles between these directions — the arrangement we
  ask to be preserved.
- **Ablation** (Chapter 9) removes a direction's component (`keep h_⊥`) and watches behavior — the
  causal test of whether a held direction is actually *used*.

So the Linear Representation idea — *concepts are directions, presence is projection* — is the
hinge on which "holds" becomes measurable. Without it, `h` is an inscrutable list of numbers. With
it, `h` is a transcript you can interrogate, one direction-question at a time.

> **Spine callback.** The **holds** side is now legible: a held concept is a *direction*, its
> presence is a *projection*, and what survives fine-tuning is best judged by the *arrangement* of
> directions (rotation-blind), not their raw coordinates. The **does** side — the operation `W` that
> moves these directions around — is the next chapter's SVD. Reading directions (holds) and reading
> the map between them (does) are the two halves of the spine, and we now have the first.

> **Spine callback (closing).** A point became a transcript: directions are concepts, projections
> are readings. Next we turn the same geometric eye on the *operation* — the weight matrix `W` — and
> discover it, too, is nothing but a list of directions and stretches (the SVD). Holds was
> directions in the data; does will be directions in the map.
