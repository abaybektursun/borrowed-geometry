# Chapter 8 — Computation & capability

> *Chapters 6–7 built the holds-side instruments — features, geometry, distribution — and named what
> each is blind to. Now we cross the fault line. This chapter builds the two **does-side**
> instruments: **computation** (how an output is produced, read by causal patching) and **capability**
> (what the model can actually do, read by behavioral evaluation). These are the only instruments
> that can catch what the holds-side ones miss — because they make the model *act* and then trace the
> cause.*

---

## A different question entirely

Every instrument so far inspected the model *at rest* — read an activation, compared an arrangement,
looked at a probability. None of them made the model *do* the task and asked *why* it succeeded or
failed. That's the question we've deferred since Chapter 0, and it's the one that actually matters:

> **Not "what does the model hold?" but "what does the model do, and what makes it do it?"**

Two instruments answer it. One reads **capability** — *can it do the task at all?* The other reads
**computation** — *which internal parts cause the doing?* Both require the model to act; both read
*below* the fault line.

---

## Capability: make it do the thing

The bluntest, most honest instrument in the whole book is also the simplest:

> **Behavioral evaluation.** Give the model the task. Score whether it does it. That's capability.

For our running example, capability is: *put a free-standing factual question in front of the model;
does it answer correctly, above chance?* No probing, no similarity, no peeking inside. Input in,
behavior out, scored against ground truth.

This sounds too simple to need stating. It isn't — it's the instrument the field most often *skips*,
because the holds-side instruments are easier to run and feel more "scientific" (numbers from inside
the model!). But capability is the only instrument that reads the thing we actually care about. The
book's one transferable rule (Chapter 21) is built from it:

> **If you want to know what a model can do, make it do the thing.**

> **Idea box.** Capability = the task, scored. It is the ground truth the other instruments are
> *proxies for*. When a proxy (features, geometry, KL) disagrees with capability, the proxy is what's
> wrong about the world — capability *is* the world. The entire mystery of the book is proxies
> reading green while this, the ground truth, reads red.

> **Margin voice.** "But behavioral eval is noisy / format-sensitive / shallow." Sometimes — so you
> design it carefully and, when stakes are high, you back it with the *causal* test below (the
> Chapter-12 swap). But noisy ground truth beats a clean proxy that measures the wrong thing. A
> slightly fuzzy photo of the real target beats a crisp photo of the decoy.

---

## Computation: trace the cause inside

Capability tells you *whether* the model does the task. To learn *which internal parts* are
responsible — to read the **computation** — you intervene and watch. The instrument is **causal
patching** (a.k.a. activation patching / interchange intervention):

The smallest concrete case: you have a run where the model succeeds and a run where it fails. You
suspect some component (a layer, an attention head, a direction) is responsible. So you **swap** that
component's activation from the success run into the failure run — *patch* it in — and see if the
behavior flips. If patching component `C` turns failure into success, then `C` *carries* the relevant
computation. If it does nothing, `C` is a bystander.

This is the same logic as Chapter 9's "used" test and Chapter 12's weight swap: **change one thing,
hold the rest fixed, watch the behavior.** It is the experimental method, applied inside the network.

> **Idea box.** Patching = controlled swap. To find what causes a behavior, transplant a candidate
> part from a working model (or run) into a broken one and see if the behavior transplants too.
> Causation by intervention, not correlation by inspection. This is how you read *which* part does
> the doing.

> **Convince yourself.** A probe shows direction `d` is strongly present whenever the model answers
> correctly (perfect correlation). You patch `d` out and the accuracy doesn't change. Does `d`
> *cause* the correct answer? *(No — the correlation was a bystander; patching is the test, and it
> says `d` is not used. This is encoded-but-not-used, Chapter 9, caught by a does-side instrument.)*

---

## The buried body: causal is the only cure for the green dashboard

> **Buried body.** Holds-side instruments correlate; does-side instruments **intervene**. Only
> intervention can break the spell of the green dashboard, because only intervention reads the
> *mechanism* directly instead of inferring it from a *measure*. Patching and behavioral eval are not
> "nice additional checks" — they are the *only* instruments that read the side of the fault line
> where capability lives. When they disagree with the holds-side dashboard, they win, every time,
> because they tested *used* and the dashboard tested only *encoded*.

There is a cost, and honesty requires naming it: does-side instruments are harder. Behavioral eval
needs a real task and careful scoring; patching needs you to know *what* to swap and to interpret a
behavioral change. They're more work than reading a CKA number. That difficulty is *why* the field
leans on holds-side proxies — and *why* the green dashboard goes uncaught so often. The instruments
that can see the mechanism are exactly the ones people skip.

> **Trap box.** "We did rigorous interpretability — we measured features, geometry, and output
> similarity." All three are holds-side. "Rigor" stacked entirely on one side of the fault line is
> not rigor about capability; it's three views of what the model *holds*. Genuine rigor about *does*
> requires at least one does-side instrument — a behavioral eval, ideally a causal swap.

---

## The two sides, complete

We now have the full instrument set, sorted by the fault line — the map Chapter 9 will formalize and
all of Part III will use:

```
   HOLDS side (read at rest, above the fault line)
     • features      (Ch 6) — which concepts exist        → "encoded?"
     • geometry      (Ch 7) — how they're arranged
     • distribution  (Ch 7) — what the model says
   ───────────────────────── fault line ─────────────────────────
   DOES side (read by acting, below the fault line)
     • computation   (Ch 8) — which parts cause the output → "used?"  (patching)
     • capability    (Ch 8) — can it do the task           (behavioral eval)
```

The holds-side instruments are easy and read the measure. The does-side instruments are hard and
read the mechanism. The entire research program (Part III) is the discovery that, after fine-tuning,
these two sides give *opposite verdicts* — and that the disagreement is forced by the shape of the
weight edit (Chapter 16).

> **Spine callback.** Capability and computation read the **does** side — what the model does and
> what causes it — by *intervening*, not inspecting. They are the only cure for mistaking the measure
> for the mechanism, because they read the mechanism head-on. With both sides of the instrument set
> now built, Chapter 9 draws the fault line between them precisely (encoded vs used) and turns the
> spine into a measurable gap.

> **Spine callback (closing).** Holds: read at rest, three instruments, all proxies. Does: read by
> acting, two instruments, the ground truth. The next chapter is the hinge of the book — it names the
> boundary between these two sides as the *encoded/used* fault line and gives it a ruler, so that
> Part III can measure exactly how far apart the measure and the mechanism drift.
