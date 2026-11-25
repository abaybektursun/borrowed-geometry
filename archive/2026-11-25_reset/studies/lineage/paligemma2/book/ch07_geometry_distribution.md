# Chapter 7 — Geometry & distribution

> *Chapter 6 read one holds-side question: **which** concepts does the model represent? This chapter
> reads two more — how those concepts are **arranged** (geometry), and what the model finally **says**
> (the output distribution). All three are holds-side instruments. Knowing exactly what each can and
> cannot see is what lets us, in Part III, trust them precisely as far as they deserve and no
> further.*

---

## Two more ways to ask "did it keep what it knew?"

Suppose you can't enumerate every feature, but you still want to compare a model before and after
fine-tuning. Two natural, powerful instruments are available, and both get used to claim
"preservation":

1. **Geometry** — is the *arrangement* of representations the same? Even if you relabel axes, do the
   same things sit near each other?
2. **Distribution** — does the model still assign the same *probabilities* to outputs? Does it still
   "say" the same things?

Both are real, both are widely trusted, and both — this is the chapter's job — read the **holds**
side and are blind to the **does** side in specific, nameable ways.

---

## Geometry: arrangement, not coordinates

Chapter 2's buried body warned us: a model can rotate its whole space (relabel every axis) without
changing a single concept or relationship. So comparing raw coordinates is hopeless — they'd differ
under a meaningless rotation. The fix is to compare the **arrangement**: the pattern of which
activations are similar to which others, *which is invariant to rotation.*

The smallest concrete case: take a batch of inputs, get each one's activation in the base model and
in the fine-tuned model. Build, for each model, the table of pairwise similarities ("how alike is
input `i`'s activation to input `j`'s?"). Then ask: **are the two tables the same?** If activations
that were close in the base model are close in the fine-tuned one (and far stays far), the
*arrangement* is preserved — even if every coordinate moved.

Two standard ways to score this agreement:

- **CKA** (Centered Kernel Alignment): a single number in `[0,1]` for "how similar are these two
  arrangements," built to ignore rotations and rescalings — exactly the nuisances Chapter 2 told us
  to ignore.
- **Mutual-kNN**: a more local check — for each point, do its nearest neighbors in one model match
  its nearest neighbors in the other? Robust, intuitive: same neighborhoods = same arrangement.

```
   before                 after (rotated frame)        geometry verdict
     B                          A                        same arrangement!
     •                       •                           every pair's
    ╱ ╲                       ╲ ╲                         distance preserved;
   A   C        ⟲ rotate       B  C                       only the axis labels
   •   •                    •   •                         changed.
   ───────► x-axis            ＼  ＼                      (CKA ≈ 1, even though
                               y'  x'                      all coordinates moved)
```

> **Idea box.** Geometry asks: *did the furniture move?* Not "are the coordinates the same" (a
> rotation moves all coordinates and rearranges nothing), but "do the same items still sit next to
> each other." High geometry similarity = the model's representational *map* is intact, up to a
> harmless turn of the whole room.

> **Convince yourself.** You fine-tune a model and find CKA = 0.93 between before and after. Has the
> model's *representation* changed much? *(Barely — the arrangement is 93% preserved.)* Does that
> tell you whether the model can still *do* the task? *(No — geometry is the arrangement of what's
> **held**; it is silent about what the computation **does** with that arrangement. High CKA with
> dead capability is exactly Chapter 11–12.)*

---

## Distribution: what the model says, and how to compare it

The other instrument looks at the very end: the model's **output distribution** — the probabilities
it assigns to possible next tokens (or answers). The model doesn't output one word; it outputs a
probability over all words (via the **softmax**, the same normalize-into-a-blend from Chapter 4,
applied to the final scores). Comparing two models' *behavior* can mean comparing these
distributions.

The standard ruler is **KL divergence** — a number for "how different is distribution Q from
distribution P." KL = 0 means identical distributions; large KL means they assign very different
probabilities. So "the fine-tuned model still says what the base model said" becomes "the KL between
their output distributions is small," and "we restored its old behavior" becomes "we closed most of
the KL gap."

> **Idea box.** The distribution is the model's *spoken output* — not one answer, but the full
> probability it places on every answer. KL measures how far one such distribution is from another.
> "Closing the KL gap" = making the model's probabilities look like the target's again.

> **Margin voice.** KL is seductive because it's the loss-like quantity — it *feels* like "how
> wrong." But matching a distribution is matching *outputs*, and Chapter 14's whole lesson is that
> matching outputs is **cheap talk**: you can close most of the KL gap with a tiny edit that
> installs *none* of the actual capability. Watch this instrument especially closely.

---

## The buried body: both read holds, each blind in its own way

> **Buried body.** Geometry and distribution are *both* holds-side instruments, and each has a
> specific blindness you must name:
>
> - **Geometry** reads the *arrangement of representations*. It is blind to the **computation**: the
>   furniture can be in exactly the same places while the wiring that uses it is rewritten. High CKA
>   guarantees the holds side is intact; it guarantees **nothing** about the does side.
> - **Distribution** reads the *outputs*. It is blind to **how the outputs are produced** and to
>   *capability under intervention*: two models can assign similar probabilities through entirely
>   different computations, and "matching probabilities" can be bought cheaply (Ch 14) without the
>   underlying ability. Small KL guarantees the surface behavior matches on the measured inputs; it
>   guarantees **nothing** about whether the capability is genuinely installed.
>
> Both live **above** the fault line (Chapter 9). Neither makes the model commit to an action whose
> *cause* you then isolate. They read what the model holds and what it says — never, by themselves,
> what it can *do* under a causal test.

> **Trap box.** "CKA is high **and** KL is low, so the model is preserved." This is the green
> dashboard waiting to happen (Chapter 12): two holds-side instruments agreeing tells you the holds
> side is intact — which can be **completely true** while the capability is gone. Two green lights on
> the same side of the fault line are not independent confirmations of capability; they're two views
> of the same (intact) side, and both blind to the same (broken) other side.

---

## What each instrument is good for (used honestly)

These instruments are not bad — they're *precise*, and precision means knowing their domain:

- **Use geometry** to answer "is the representational arrangement preserved?" — a real, meaningful
  holds-side question. Just don't let "arrangement preserved" slide into "capability preserved."
- **Use distribution/KL** to answer "does the surface behavior match on these inputs?" — also real.
  Just don't let "outputs match" slide into "the ability is there." (Ch 14 is the cautionary tale.)
- **For capability, you must cross the fault line** to the does-side instruments of Chapter 8
  (causal patching) and behavioral evaluation under intervention — the only instruments that read
  *used*, not merely *encoded*.

> **Spine callback.** Features (Ch 6), geometry, and distribution (this chapter) are the three
> holds-side instruments — *which* concepts, how *arranged*, what *said*. Together they form the
> "green dashboard." Every one of them can read green while the does side is dead, because every one
> of them reads the *measure*, not the *mechanism*. Chapter 8 finally crosses to the does side, and
> Chapter 9 names the fault line between them.

> **Spine callback (closing).** We now have all three holds-side instruments and know exactly what
> each is blind to. The dashboard is built; we understand why all its lights are on the same side of
> the fault. Next: the instruments that read the *other* side — computation (how it's produced) and
> capability (what it can do) — the only ones that can catch the mechanism the measures miss.
