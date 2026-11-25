# Chapter 4 — Transformers in one idea

> *We have a layer (Ch 1), directions that mean things (Ch 2), and the SVD to read what a map does
> (Ch 3). One piece of architecture remains before we can talk about real models: how layers pass
> information **sideways** — between positions in a sequence — not just upward. That mechanism is
> **attention**, and its one idea is something you already do every day: look something up by how
> it resembles what you're looking for.*

---

## The one idea: look things up by resemblance

You know thousands of facts you can't recall on command — until something *reminds* you. A smell, a
half-remembered phrase, and the memory comes back. You didn't search an index by address. You
matched on **content**: the cue resembled the stored thing, and the resemblance pulled it up.

That is the whole idea of attention, and we'll call it by its precise name:

> **Content-addressable lookup.** You hold a **query** (what you're looking for). A pile of items
> sit in memory, each tagged with a **key** (what it's about) and carrying a **value** (its
> content). You compare your query to every key, and you pull out a blend of the values — weighted
> by how well each key matched. *Retrieve by resemblance, not by address.*

A transformer is, to a first approximation, this lookup, stacked. Once you see attention as
"retrieve by resemblance," the architecture stops being a diagram to memorize and becomes a single
intuition you already had.

> **Margin voice.** Transformers are usually taught as a forest of boxes and arrows — multi-head
> this, positional that. Almost none of it matters for our purposes. We teach the one idea that
> does (content-addressable lookup + the residual stream) and skip the rest. If you've seen the
> forest and felt lost, good: we're cutting it down to the one tree that bears fruit in Part III.

---

## The smallest concrete case: one query, three items

Suppose you're processing the word "it" in a sentence and need to know what "it" refers to. Your
**query** `q` encodes "I'm a pronoun looking for my noun." In memory sit the earlier words, each
with a **key** `k` (what kind of thing it is) and a **value** `v` (its content).

```
   query q:  "looking for the noun I refer to"

   item            key kⱼ              value vⱼ          resemblance q·kⱼ
   ──────────────────────────────────────────────────────────────────────
   "the dog"   →   "I'm a noun, animal"   [dog-content]      HIGH  ███████
   "ran"       →   "I'm a verb"           [ran-content]      low   █
   "quickly"   →   "I'm an adverb"        [quickly-content]  low   █
```

You compare `q` to each key by a **dot product** `q·kⱼ` (Chapter 2 — alignment between two
directions). High alignment = strong match. Then you turn those match scores into weights that are
positive and sum to 1 (the **softmax** — just "normalize the scores into a blend"), and you read
out the weighted blend of values:

> `out = Σⱼ softmax(q · kⱼ) · vⱼ`.

In our example, "the dog" matches hardest, so `out` is mostly the dog's value: the pronoun "it" has
retrieved its referent. That single formula is attention. Read it as: *score every key by
resemblance to the query, normalize into a blend, return the blended values.*

> **Idea box.** Attention = "soft dictionary lookup." A hard dictionary returns one value for an
> exact key. Attention returns a *blend* of values, weighted by how much each key *resembles* the
> query. Soft, because resemblance is a matter of degree (a dot product), not a yes/no match.
> Everything else in a transformer is plumbing around this lookup.

> **Convince yourself.** If one key matched the query enormously more than all others, what would
> the softmax blend look like, and what would `out` be? *(The softmax would put almost all weight on
> that one key; `out ≈` that key's value — a near-hard lookup.)* And if all keys matched equally?
> *(Uniform weights; `out` = the plain average of all values — no retrieval, just blur.)*

---

## The residual stream: a shared notebook

The second (and last) piece we need is how information persists across layers. In a transformer,
each layer doesn't *replace* the activation — it **adds** to it:

> `h_next = h + (what this layer computed)`.

So there's a running vector — the **residual stream** — that every layer reads from and writes a
correction into, like a shared notebook passed up the stack. Attention layers write retrieved
information into it; other layers transform what's there. The notebook at the top is the model's
final state.

Why this matters for us: the residual stream is the *thing our instruments read*. The activation
`h` we probe (Chapter 9), the geometry we compare (Chapter 7) — these live in the residual stream.
And because layers *add* to it, a concept written early can persist all the way up unless something
overwrites it. "Holds" is, concretely, "what's currently written in the residual notebook."

> **Idea box.** Residual stream = a shared running vector. Layers don't overwrite it; they add
> edits. So the model's state is an *accumulation*, and a representation, once written, tends to
> stick around. This is why features can be "still in there" (Chapter 12) even after the
> computation that used them was rewritten — the note is still on the page; nobody's reading it.

---

## Why a vision encoder and a language model are the same machine

Here's the payoff that makes Part III possible. PaliGemma 2 (our subject, Chapter 10) glues a
**vision** encoder (SigLIP) to a **language** model (Gemma 2). It would be natural to think these
are two different kinds of machine needing two different theories.

They are not. Both are stacks of the same two operations: **attention** (content-addressable
lookup) writing into a **residual stream**. The vision encoder does lookup over image patches; the
language model does lookup over word positions. Same machine, different input. This is why a single
toolkit — directions, SVD, attention, the spine — applies to *both towers*, and why we can ask the
*same* question ("what was preserved?") of vision and of language and get *different* answers
(Chapter 11). The asymmetry between the towers is a finding precisely *because* the towers are the
same kind of machine. If they were different machines, different fates would be unremarkable.

> **Spine callback.** Attention reads the residual stream (a held vector) and writes a retrieved
> blend back into it — so attention is a **map** (a "does"), parameterized by weights (the query,
> key, value projections), acting on **representations** (the "holds"). The lookup *is* a place
> where holds and does meet: held keys/values, done retrieval. When fine-tuning rewrites "who
> attends to whom" (the routing of Chapter 15–16), it is editing the *does* of this lookup while
> the keys and values it reads may sit unchanged in the notebook. Hold that image.

---

## The buried body: lookup is where "routing" lives

> **Buried body.** Attention decides *which* stored content flows *where* — it is the model's
> routing layer. When Part III says fine-tuning's weight change is "routing-dominated" and that
> routing "carries the forgetting" (Ch 15–16), this is the concrete picture: the queries and keys
> were re-aimed, so the *same* values now get retrieved by *different* queries — or the right value
> stops being retrieved at all. The content (values, in the notebook) can be perfectly intact while
> the **addressing** of it is rewritten. A library with every book on the shelf and a scrambled
> catalog: nothing lost, nothing findable. That is the green dashboard (Chapter 12) seen from the
> architecture.

> **Convince yourself.** A model still *stores* the value for a fact (it's in some position's value
> vector) but fine-tuning changed the queries so that fact's key is never matched. Is the fact
> *encoded*? (Yes — it's in a value vector.) Is it *used*? (No — nothing retrieves it.) Which
> chapter's distinction is this, and which side of the fault line is the failure on? *(Chapter 9's
> encoded-vs-used; the failure is on the **does** side — the routing — not the held value.)*

---

## What you now own (the whole machine, minimally)

- **Attention = content-addressable lookup:** `out = Σⱼ softmax(q·kⱼ) vⱼ` — retrieve a blend of
  values by how their keys resemble the query.
- **Residual stream = a shared notebook** layers add to; it's what our instruments read; written
  representations persist.
- **Vision and language are the same machine** (attention + residual), which is why one toolkit
  covers both towers and why their different fates are a real finding.
- **Routing lives in the lookup:** re-aiming queries/keys re-addresses stored content — intact
  values, scrambled catalog.

> **Spine callback (closing).** We now have the substrate: a layer makes a vector (Ch 1), directions
> mean things (Ch 2), a map is rotate-stretch-rotate (Ch 3), and information moves by
> resemblance-lookup into a shared stream (Ch 4). One thing is left before Part II: how all these
> weights got their values in the first place — and what fine-tuning physically *writes* into them.
> That is learning, and it is the next chapter.
