# Chapter 9 — Encoded vs used: the fault line, made rigorous

> *Part II has built the instruments: features (Ch 6), geometry and distribution (Ch 7),
> computation and capability (Ch 8). This chapter is the hinge of the whole book — it takes the
> informal spine from Chapter 0 (**holds vs does**) and sharpens it into a definition precise
> enough to test. After this chapter, "the measure is not the mechanism" is no longer a slogan.
> It is a measurable gap.*

---

## The question that has been lurking

Since Chapter 0 we've leaned on a distinction we never quite pinned down. The model **holds**
something (a concept is *there* inside it) versus the model **does** something (it actually
*uses* that concept to produce behavior). Every "preserved but lost" surprise rode on these
coming apart. It's time to stop gesturing and define them — because the entire empirical
program turns on a gap that only exists if these two words mean genuinely different things.

Here is the question in its sharpest form:

> **If I can read a fact off a model's internals, does that mean the model uses that fact?**

The naive answer is yes — why would the information be there if not to be used? The answer this
chapter earns is **no**, and the gap between "can be read" and "is used" is the fault line that
the rest of the book maps.

---

## Two operations, two different questions

We have two distinct things we can do to a model's internal activation `h` (the vector a layer
makes — Chapter 1), and they answer two genuinely different questions. Keeping them apart is the
whole skill.

**Operation 1 — read it (a probe).** Train a *simple* readout `g` — typically a linear map, the
humblest function we trust — to predict some property `p` from the activation:

> `g(h) ≈ p`

If a simple `g` succeeds, the property is **encoded**: it's *there*, recoverable by an honest,
low-powered reader. This is **probing**. (We deliberately keep `g` simple — a powerful enough
`g` could extract almost anything from almost anything, which would tell us about `g`, not the
model. The simplicity of the reader is the entire point. See Belinkov 2021, arXiv:2102.12452.)

**Operation 2 — break it and watch (an intervention).** Find the direction(s) in activation
space that carry property `p`, *remove* that information from `h` (project it out — "amnesic"
ablation), let the model finish its computation, and see if the **behavior** changes:

> ablate the carrier of `p` → does the output change?

If removing `p` changes what the model *does*, then `p` is **used**: the computation actually
routes through it. If you can scrub `p` out and the behavior doesn't budge, then `p` was a
passenger, not a driver. This is **amnesic probing / causal intervention** (Elazar 2020,
arXiv:2006.00995; Geiger 2023, arXiv:2303.02536).

> **Idea box.** *Encoded* asks "is the information present?" — a question about what's *written*
> in the activation. *Used* asks "does the computation depend on it?" — a question about the
> *wiring downstream*. Present and depended-on are different properties of different objects.
> Reading and breaking are how you test each. A fact can be written down in a place no one ever
> reads from.

---

## The definitions

Let `h` be a layer's activation, `p` a property of the input (a label, a fact, a feature).

> **Encoded.** Property `p` is *encoded* in `h` if there exists a simple readout `g` (e.g. linear)
> with `g(h) ≈ p` to accuracy above some threshold. Define **decodability** as how well the best
> simple `g` recovers `p` — a number in `[0, 1]`.

> **Used.** Property `p` is *used* by the computation if ablating its carrier from `h` changes the
> model's behavior on the task. Define **causal-use** as the size of that behavioral change when
> `p` is removed — a number in `[0, 1]` (0 = scrubbing it does nothing; 1 = behavior fully depends
> on it).

These are two separate measurements. Nothing forces them to agree. The headline of the book is a
case where they spectacularly disagree.

> **Trap box — the misread the whole field makes.** "The probe recovers it, so the model uses it."
> This silently equates **decodability** with **causal-use**. They are different numbers from
> different operations (reading vs breaking). High decodability with low causal-use is not a
> contradiction — it is a *fact about a place information is stored but not consumed*. Whenever
> you read "the representation still contains X, so X is preserved," translate it to "X is
> **encoded**" and then ask the separate question: "is X **used**?" The field skips the second
> question constantly. Don't.

---

## The fault line, drawn

Now place the two operations on the five-level stack from Chapter 0, and the spine becomes a
picture you can point at. Every instrument reads one side. The fault line runs *between* the side
you can read off the activation and the side that only shows up when you make the model act.

```
   LEVEL                 INSTRUMENT THAT READS IT        SIDE OF THE SPINE
   ───────────────────────────────────────────────────────────────────────
   distribution   ─┐     KL / output probabilities       ┐
   geometry        │     CKA / similarity                │  HOLDS
   features        ─┘     probe / SAE  (ENCODED?)         ┘  (read off h)
   ═══════════════════════════════════════════════════════  ← the fault line
   computation    ─┐     patching / ablation (USED?)      ┐  DOES
   capability     ─┘     behavioral task eval             ┘  (read off behavior)
```

Everything *above* the line is read off the activation `h` without ever making the model commit
to an action — these instruments see what the model **holds**. Everything *below* the line
requires the model to actually compute and act — these see what it **does**. **Encoded** lives
just above the line; **used** lives just below it. The fault line is exactly the boundary between
"I read it" and "it acts on it."

The mystery of Chapter 0 now has coordinates: every green light was an instrument *above* the
line (features encoded, geometry preserved, distribution recoverable); the one red light was the
single instrument *below* it (capability — can it do the task). The instruments didn't malfunction.
They read the holds side faithfully and were structurally silent about the does side. **The gap
between green-above and red-below is the fault line, and now we can measure its width.**

> **Spine callback.** *Holds vs does* was the slogan. *Encoded vs used* is the same distinction
> with operations attached: holds = encoded = recoverable by a probe; does = used = changes
> behavior under ablation. The spine didn't change. We just gave it a ruler.

---

## Measuring the width of the fault line

If "encoded but not used" is real, we should be able to put a number on *how much* of what's
encoded is not used. That number is the **width** of the fault line — and defining it is where
this book makes an original move, so we flag it honestly.

For a set of properties `P` that are well-encoded (decodability ≥ some threshold `τ`), ask how
much they are *used* on average, and take the complement:

> **width(C)** := `1 − mean_{P : decodability(P) ≥ τ} causal-use(P)` ∈ `[0, 1]`

In words: *among the things the model demonstrably encodes, what fraction of them turn out not to
drive behavior?* Width 0 means everything encoded is also used — holds and does coincide, no
fault line. Width near 1 means the model is full of decodable information that does nothing — a
wide fault line, a model that *holds* far more than it *does*.

> **Margin voice — honesty about provenance.** This width metric is **ours**. It is a clean way to
> say what we observed, not a quantity established by prior literature. We mark it as a hypothesis
> with a definition, not a law handed down. (The book's rule, inherited from the lab: always say
> whether a claim is *ours*, *consistent with* prior work, or *predicted by* it. This one is ours,
> and it is untested at scale. Saying so is not a weakness; it's the difference between a
> measurement and a posture.)

The reason this matters for everything ahead: in Part III we find the language subsystem of a
fine-tuned model has a **wide** fault line — its facts are richly encoded (probes succeed,
geometry preserved) yet barely used (the model answers at chance). The vision subsystem, by
contrast, has a **narrow** one. Same model, same fine-tune, two different widths. The width is
not a constant of nature; it's a property of a particular subsystem under a particular change —
and that variability is itself one of the findings.

---

## The only honest test of "used"

Here is the buried body of the chapter — the one point that, if you miss it, makes the whole
research program look like a paradox, and if you get it, makes it look like a method.

> **Buried body.** *Encoded* is necessary but not sufficient for *used*. Decodability is real
> evidence, but it is evidence about storage, not consumption. **The only honest test of whether a
> model uses something is causal: remove it (or change it) and watch the behavior.** Reading is not
> enough. You have to break.

Why so strict? Because reading is cheap and consumption is the expensive question. Anything a
probe finds, the model *might* use — or might not. The probe cannot tell you which, because the
probe never made the model commit to anything; it just inspected the activation at rest. Only
when you ablate the carrier and force the computation to proceed without it do you learn whether
the computation *needed* it. This is why, throughout Part III, our load-bearing evidence is always
the intervention, never the probe alone — and why the single most decisive experiment in the book
(Chapter 12) is a *swap*: take the suspect component out, put a known-good one back, and watch the
capability return. That's a causal test. It reads *below* the fault line. It cannot be fooled by
green lights *above* it.

> **Convince yourself.** A model encodes "this country's capital" with 95% probe accuracy, but
> when you ablate that direction its answer accuracy on capital questions doesn't move. Is the fact
> *encoded*? (Yes — the probe found it.) Is it *used*? (No — ablation did nothing.) Which number
> would a "preservation" study report, and what would it wrongly conclude? *(It would report the
> 95% and announce "knowledge preserved" — confusing a high decodability for a capability it never
> tested.)*

---

## Why this chapter is the hinge

Everything before this chapter was setup; everything after it is application.

- **Part I** gave us the substrate: activations (`h`), directions, the SVD, attention, and how
  learning writes into weights.
- **Part II** gave us the instruments and, here, the **definition** that organizes them:
  encoded (read above the line) vs used (broken below it).
- **Part III** will show, three times, in real models, that encoded and used come apart — and
  that the instruments certifying "preserved" all live *above* the fault line, blind by
  construction to a change that lives below it.

The slogan "the measure is not the mechanism" now cashes out exactly: **the measures**
(distribution, geometry, features) read what's **encoded**, above the line; **the mechanism**
(computation, capability) is what's **used**, below it. An instrument that only reads above the
line can certify "encoded" forever while "used" quietly goes to zero. That's not a malfunction.
It's the fault line, doing exactly what a fault line does.

> **Spine callback (closing).** Holds = encoded = read it. Does = used = break it. The fault line
> between them has a width we can measure, and the only honest probe of the *does* side is causal.
> Keep this picture in front of you for all of Part III — it is the map every result is drawn on.
