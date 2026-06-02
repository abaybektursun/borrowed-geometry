# Chapter 12 — Preserved-but-lost: the green dashboard

> *This is the summit. Chapter 0 promised a model that keeps everything our instruments can
> measure and loses the one thing we cared about. Chapters 1–9 built the tools to see it
> honestly; Chapters 10–11 set up the experiment and found the first crack (vision survives,
> language is rewritten). Now we stand on the result itself — and the running example, carried
> since Chapter 0, finally pays off in full.*

---

## The running example, at the summit

We have followed one property the entire way:

> *Can the model answer a free-standing factual question?*

The kind of general-knowledge question you answer from memory, no document in front of you —
operationalized as MMLU-style four-way multiple choice. We chose it in Chapter 0 precisely
because it is the cleanest test of *holds vs does*: answering it requires the model to both
**hold** the fact and **do** the retrieval-and-decide computation. If holds and does ever come
apart, a free-standing factual question is where we'll catch them.

This chapter is where we catch them.

The setup is the most ordinary thing in modern ML (Chapter 10): take a capable base language
model, and produce a fine-tuned version of it — here, the language model that has been adapted
into a vision-language system (its "pt" substrate stage). Then ask, of that adapted language
model: did it keep its ability to answer free-standing factual questions?

We run the dashboard.

---

## The dashboard reads green

Light by light, top of the stack to the fault line (the instruments from Part II):

- **Features (encoded?)** — The internal concepts are still there. A probe reads the relevant
  properties off the activations as well as before. By the test of Chapter 9, the facts are
  **encoded**. Green.
- **Geometry (preserved?)** — The arrangement of representations, compared before vs after, is
  highly similar. The space hasn't been scrambled. Green.
- **Distribution (recoverable?)** — The output behavior is close enough that a small, cheap edit
  brings most of it back (we quantify this in Chapter 14: a tiny graft recovers a majority of the
  output-probability gap). The old outputs are *right there*. Green.

Three green lights, and — this is the part that matters — **they are the good instruments.** Not
lazy proxies. These are the measurements a careful researcher reaches for to certify "the model
kept what it knew." Each reads a real thing. Each reads it correctly. Each lives *above* the
fault line (Chapter 9).

Now the fourth light, the one below the line.

- **Capability (can it do the task?)** — On free-standing factual questions, the adapted language
  model scores **~25%** — chance, on a four-way choice. The base model it came from scored
  **~53%**. The ability is not degraded. It is *gone*.

```
   ┌──────────────────────────────────────────────────────────────┐
   │  FEATURES        GEOMETRY        DISTRIBUTION                  │
   │   ● encoded       ● preserved     ● recoverable               │   HOLDS  (above the line)
   │   (green)         (green)         (green)                      │
   │ ════════════════════════════════════════════════════════════ │  ← fault line
   │                              CAPABILITY                        │   DOES   (below the line)
   │                               ● ~25% vs base ~53%             │
   │                               (chance — RED)                  │
   └──────────────────────────────────────────────────────────────┘
```

> **Margin voice.** Sit with the gap for a second. ~53% → ~25% is not "a bit worse." Twenty-five
> percent on four choices is the score of a model that has never seen the subject. The knowledge
> didn't erode. The *using* of it stopped — while every instrument that reads storage kept saying
> "it's all still here." This is the exact shape of the brain scan from Chapter 0, now in numbers.

> **Numbers, sourced.** The ~25% vs ~53% figures are the W11-A result; they trace to the
> conceptual note §7 and App. D, computed from committed metrics — never transcribed from prose.
> (The book's discipline, Chapter 21: every number carries its provenance.)

---

## Why this isn't an illusion: the causal test

A skeptic — the right kind — should push back immediately:

> *"Maybe the model still knows it and your capability test is broken. Multiple choice is fragile.
> Maybe it's a formatting problem, a prompt problem — maybe the ability is there and you're failing
> to elicit it."*

This is exactly the objection Chapter 9 armed us against. Probes and similarity scores can be
fooled because they only **read** (above the line). To settle whether the capability is genuinely
gone, you must do the one thing that can't be faked: a **causal** test that reads *below* the line.
Don't measure the model at rest. *Operate* on it and watch the behavior move.

Here is the operation — and it is beautiful in its bluntness. We can **swap the weights**. The
adapted language model differs from the base model only in its trained weights. So:

> Take the broken (adapted) model. Swap its language-decoder weights back to the base model's.
> Watch the capability.

If the free-standing-factual-question ability **returns** when (and only when) those specific
weights go back, then:

1. the ability was genuinely *lost* (not merely un-elicited — un-elicited abilities don't come
   back from a weight swap), and
2. the loss was **localized to those weights** — not the features, not the geometry, not anything
   above the fault line.

That is what happens. Swapping the decoder weights back **restores** the capability; the loss is
isolated to the decoder's weights. The fault is in what the model **does** (the weights that
compute), not in what it **holds** (the representations the green instruments read).

> **Idea box — why the swap is the cleanest possible evidence.** Every other instrument reads one
> place and infers about another (a probe reads `h` and *guesses* about behavior). The swap reads
> behavior *directly* and isolates the cause *directly* — change exactly one thing (these weights),
> hold all else fixed, watch the one output that matters. It is an intervention, not an inspection.
> It is the instrument-free version of the spine: weights in, behavior out, nothing in between to
> mislead you. When the swap and the green dashboard disagree, **the swap wins** — because the
> swap tested *used* and the dashboard only tested *encoded*.

> **Spine callback.** *Holds* (features, geometry, distribution) — all green, all preserved.
> *Does* (the capability computed by the decoder weights) — red, and the swap proves it lives in
> the weights. Same model, same moment, opposite verdicts on the two sides of the spine. **The
> measure is not the mechanism**, now demonstrated, not asserted.

---

## The buried body: "the features are intact" is true *and* irrelevant

The hardest thing to hold in your head here — the one that trips careful people — is that the
green lights are **not wrong**. The features really are intact. The geometry really is preserved.
The outputs really are recoverable. Every green instrument reported a true fact.

> **Buried body.** Three true measurements ("encoded," "preserved," "recoverable") and one true
> conclusion ("the capability is gone") are *all true at once*, with no contradiction — because
> they are statements about **different levels of the stack** (Chapter 0's "preserved at which
> level?"). The error is never in any single instrument. The error is in the *inference* from a
> green light above the fault line to a conclusion about capability below it. "The features are
> intact, **therefore** the knowledge is preserved" — the word **therefore** is the entire bug.

This is why the chapter is the summit and not just a surprising data point. It is the cleanest
existence proof that the inference "encoded ⟹ used" is **invalid** — demonstrated in one model, at
one moment, with the causal swap nailing the locus to the weights. You cannot explain it away as a
broken eval (the swap restores the ability) or a scrambled representation (the green lights say
it's intact). It is the dissociation, isolated.

> **Convince yourself.** You read a paper reporting "after fine-tuning, internal probes recover the
> original facts at 94% and representational similarity to the base is 0.91 — the model's knowledge
> is preserved." Which lights are green, which light did they not check, and what one experiment
> would you demand before believing "preserved"? *(Features and geometry green; capability —
> below the fault line — unchecked; demand the behavioral task eval, and ideally the causal swap.)*

---

## How you'd have found it (show the discovery)

This result looks like luck — *they happened to check capability and it happened to be gone.* It
wasn't luck; it was method, and you could have run it yourself.

> **Discovery aside.** The recipe (from Chapter 0's "try to fool your own instruments"): for each
> "preservation" instrument, ask *what's the cheapest model on which this reads green but the
> capability is actually gone?* You don't have to imagine such a model — fine-tuning hands you one
> for free, because (as Part III's later chapters show) it rewrites the *does* side while leaving
> the *holds* side standing. So you run **every** instrument, not just the convenient ones, and you
> insist the capability instrument be **behavioral** and ideally **causal**. The green dashboard
> wasn't discovered by staring harder at the green instruments. It was discovered by refusing to
> stop at them.

The deeper "why" — *why* fine-tuning leaves holds intact while rewriting does, and *why* the green
instruments are structurally incapable of seeing it — is the rest of Part III. Chapter 13 shows
the change adds no new features yet touches every direction (full-rank). Chapter 14 shows that even
matching the *outputs* doesn't install the capability. Chapter 15 dissects the weight change
itself. Chapter 16 derives, from one line of math, why the change had to take a shape the green
instruments can't see. The summit tells you *that* it happens; the climb down the other side tells
you *why it had to.*

> **Spine callback (closing).** This is the moment the book is named for. The **measures** —
> features, geometry, distribution — read green, every one of them true. The **mechanism** — the
> capability the weights compute — is gone, and a weight swap proves where it went. Holds survived;
> does did not. *The measure is not the mechanism.* Everything after this chapter explains why that
> sentence was inevitable.
