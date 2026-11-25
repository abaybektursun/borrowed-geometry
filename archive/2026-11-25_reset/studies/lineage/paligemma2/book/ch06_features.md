# Chapter 6 — Features

> *Chapter 2 gave us the founding idea: concepts are directions, presence is projection. Part II now
> turns that idea into a working instrument. A **feature** is a concept-direction, and a model's
> activation is a sum of features. This chapter makes "feature" precise — and, in its buried body,
> corrects the single most common misuse of the word in the entire field, the one even
> practitioners make.*

---

## What is the model's vocabulary?

Chapter 2 said a direction can mean "formality." But a real activation `h` (a point in 2000
dimensions) isn't *one* concept — it's many at once: this token is a noun, and plural, and the
subject, and about geography, and... How does one vector carry a whole bundle of concepts, and how
do we list the concepts a model actually uses?

> **The question this chapter earns.** What is the model's *vocabulary* — the set of elementary
> concepts it represents — and how is any given activation written in terms of it?

The answer is the **Linear Representation Hypothesis** (LRH), and it's the working assumption under
nearly all of mechanistic interpretability: each elementary concept is a direction, and an
activation is a (sparse) sum of the concept-directions that are present.

---

## The smallest concrete case: an activation as a sum of directions

Suppose a model's vocabulary had just three concepts, each a direction: `d_noun`, `d_plural`,
`d_geography`. Then the activation for "mountains" might be

> `h ≈ 0.9 · d_noun + 0.8 · d_plural + 0.7 · d_geography`

— a weighted sum, with a coefficient saying *how strongly each concept is present.* The activation
for "river" might drop the plural term; for "ran," it might have none of these and instead a
`d_verb` term. The activation is a **superposition** of the active features, each scaled by its
strength.

Real models have a vocabulary of thousands of such directions, and any given activation lights up
only a handful (it's a noun *or* a verb, not both) — the sum is **sparse**. That sparsity is what
makes the picture useful: a few active directions out of thousands, like a few words chosen from a
dictionary.

```
   the activation h  =  a sparse sum of feature-directions

        d_noun                          h  (one point)
          ↗                           ↗
         ╱  0.9·d_noun               ╱   = 0.9·d_noun
        ╱                           ╱     + 0.8·d_plural
       •────────► d_plural   ⟹     •      + 0.7·d_geography
        ╲  0.8·d_plural                    (most of the thousands
         ╲                                  of features: 0 — off)
          ↘ 0.7·d_geography
        d_geography

   features = the arrows (the basis).   activation = the point (the sum).
```

> **Idea box.** A feature is a word in the model's vocabulary — a fixed direction `d`. An activation
> is a sentence in that vocabulary — a short sum `h ≈ Σ aᵢ dᵢ` of the few features present, each with
> a strength `aᵢ`. To read what the model is "thinking," list which features are on and how strongly.

---

## Naming it: SAEs and the dictionary

How do we *find* the vocabulary `{dᵢ}`? We don't know it in advance — we learn it from the
activations. The tool is a **sparse autoencoder** (SAE): train a dictionary of directions `{dᵢ}` so
that every observed activation can be reconstructed as a sparse non-negative combination of them:

> `h ≈ Σᵢ aᵢ dᵢ`,  with  `aᵢ = ReLU(⟨h, eᵢ⟩ + bᵢ) ≥ 0`.

Read this carefully, because every symbol is a Chapter 2 object:

- **`dᵢ`** — the `i`-th **feature direction** (the "word"; the decoder direction).
- **`eᵢ`** — a paired **encoder direction** used to *detect* the feature: `⟨h, eᵢ⟩` is the
  Chapter-2 projection, "how much of feature `i` is present."
- **`aᵢ = ReLU(⟨h, eᵢ⟩ + bᵢ)`** — the feature's **strength** (activation coefficient), forced
  non-negative (a concept is present by some amount ≥ 0, never "negatively present").
- **the sum** reconstructs `h` from the few features that are on — sparsity is enforced so that
  most `aᵢ` are exactly 0.

The SAE is just Chapter 2 industrialized: detect each concept by a projection (`⟨h, eᵢ⟩`), keep the
ones that fire, and check they rebuild the activation. The learned `{dᵢ}` *is* the model's
vocabulary, made explicit.

> **Convince yourself.** Why must the dictionary be **overcomplete** (more features than dimensions
> — thousands of `dᵢ` in a 2000-dim space)? *(Because a model represents far more concepts than it
> has dimensions, by packing them into overlapping, near-but-not-quite-perpendicular directions —
> superposition. There isn't room for one perpendicular axis per concept, so concepts share the
> space at slight angles.)* What goes wrong with that packing? *(Nearly-parallel features interfere
> — Chapter 2's warning — which is the price of cramming many concepts into few dimensions.)*

---

## The buried body: a feature is *not* the activation

Here is the misread the whole field makes — the buried body of the chapter, and a confusion you
must clear permanently.

In casual ML usage, people call the activation vector `h` itself "the features" ("feed the features
into the classifier"). In the precise, interpretability sense we use throughout this book, a feature
is **not** `h`. A feature is a **direction `dᵢ`** that `h` is *built from*. The activation is the
*sum*; the features are the *summands*.

> **Buried body / trap box.** "`h = φ(Wx + b)`, so the activation `h` is the features." **No.** `h`
> is the *activation* — one point, the Chapter-1 "holds" vector. A *feature* is a direction `dᵢ` in
> the dictionary, and `h ≈ Σ aᵢ dᵢ`. The activation is what you *measure*; the features are the
> *basis you measure it in*. Collapsing the two is exactly the error that makes "the features are
> preserved" sound like it means "the activation is the same" — when in fact you can have *the same
> feature directions* `{dᵢ}` with completely different activations `h` (different inputs), or *the
> same activations* read in a *rotated* feature basis. Keep them separate: **activation = point,
> feature = direction.**

This distinction is load-bearing for Chapter 12. When we say the fine-tuned model's *features are
intact*, we mean the **dictionary** `{dᵢ}` — the model's vocabulary of concept-directions — still
exists and is still decodable. That is a statement about the *basis*, the held vocabulary. It says
nothing about whether the *computation* still uses those features to act — which is the separate,
causal question of Chapter 9 (encoded vs used). "Features preserved" is a holds-side statement,
full stop.

---

## What this instrument can and cannot see

Like every instrument, the SAE/probe reads exactly one thing, and knowing its blind spot is the
point.

- **It can see:** which concept-directions exist in the model's vocabulary, and how strongly each is
  present in a given activation. This is a faithful read of the **holds** side — what the model
  *represents*.
- **It cannot see:** whether the computation *uses* a feature to produce behavior. A feature can be
  present in `h` (high `aᵢ`) and causally inert (ablating it changes nothing). The SAE reads the
  activation at rest; it never makes the model commit to an action. It lives **above** the fault
  line (Chapter 9).
- **It is blind to** changes that don't alter the *vocabulary*. If fine-tuning keeps the same
  feature directions but rewires how they're combined downstream (the routing of Ch 4, Ch 16), the
  SAE sees an unchanged dictionary and reports "no new features" — truthfully, and misleadingly if
  you mistake that for "nothing changed." (This is the green "features" light of Chapter 12,
  explained.)

> **Spine callback.** Features are the model's vocabulary of **held** concept-directions; the SAE
> reads the holds side. It is structurally silent about the **does** side (whether features are
> used, how they're routed). The measure (which features are present) is not the mechanism (whether
> the computation depends on them). The next chapters add the other holds-side instrument (geometry,
> Ch 7) and then cross the fault line to the does-side instruments (Ch 8).

> **Spine callback (closing).** A model's vocabulary is a dictionary of directions; an activation is
> a sparse sentence in it; and a "feature" is a *word* (a direction), never the *sentence* (the
> activation). With features pinned down, Chapter 7 asks the next holds-side question: not *which*
> concepts exist, but how they're *arranged* — the geometry — and what comparing arrangements before
> and after fine-tuning can and cannot tell us.
