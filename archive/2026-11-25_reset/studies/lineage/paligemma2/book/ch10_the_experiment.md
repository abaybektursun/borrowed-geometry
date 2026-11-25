# Chapter 10 — The experiment

> *Parts I and II built the substrate and the instruments. Part III turns them loose on a real
> system. But first: **on what?** The choice of subject is not incidental — the whole program is
> possible only because we picked a model whose every stage is **public**, so we can do the one thing
> the field rarely can: *diff a model against its own ancestor.* This chapter sets up the experiment
> and the discipline that keeps it honest.*

---

## You can only study what you can diff

Our entire question — *what does fine-tuning preserve and what does it change?* — presupposes you can
compare the **before** and the **after**. That sounds trivial. It almost never holds. For most
deployed models, you have the fine-tuned weights and no access to the exact base they came from, the
exact data, or the exact recipe. You can poke the after; you cannot subtract the before. No diff, no
study.

> **The requirement this chapter earns.** To measure what changed, you need *both* endpoints of the
> change, openly, at the level of weights. The experiment is built around finding a system where that
> is true.

That system is **PaliGemma 2** — and the reason to use it is not that it's the best model, but that
it's the most *diffable* one: a documented vision-language model assembled from public parts, with
its intermediate stages available. We can hold the before in one hand and the after in the other.

---

## The machine, in our vocabulary

PaliGemma 2 is built from three parts you already understand (Chapters 1–4):

- a **vision tower** (SigLIP) — a transformer that turns an image into a set of activation vectors
  (Chapter 4: attention + residual, over image patches). Call its representations the **A-tower**.
- a **language model** (Gemma 2) — a transformer over text tokens. Call it the **B-tower**. Crucially,
  its **before** is a *known, public base model* (base Gemma 2), so we can diff the language side
  against its exact ancestor.
- a **connector** — a small map that projects vision activations into the language model's space so
  the LM can "read" the image (Chapter 2: a change of frame between two representation spaces).

Fine-tuning happens in stages: the base language model is taken through a **substrate-install stage**
(call it the "pt" stage — the vision system is grafted on and trained), and then a **task-tuning
stage** (the "mix" stage — tuned on the downstream task mixture). At each stage we can compare to the
before.

> **Idea box.** Two towers, one connector. The vision tower (A) and the language tower (B) are the
> *same kind of machine* (Chapter 4), glued together. Fine-tuning acts on the whole assembly. The
> experiment asks the same preservation question of each tower separately — and (Chapter 11) gets
> *different answers*, which is only a finding because the towers are the same kind of thing.

---

## The two moves: diff, and swap

With both endpoints in hand, two experimental moves carry all of Part III. Both are the
intervention-not-inspection logic of Chapter 8.

**Move 1 — diff.** Subtract: form `ΔW = W_after − W_before` for each weight matrix, and run the
holds-side and does-side instruments on before vs after. This is where the SVD of `ΔW` (Chapter 3),
the feature comparison (Chapter 6), the geometry (Chapter 7), and the capability eval (Chapter 8) all
get applied. The diff tells us *what changed and where*.

**Move 2 — swap.** Transplant a component from one model into the other and watch the behavior
(Chapter 8 patching; Chapter 12 weight swap). The swap is what turns a *correlation* ("capability
dropped and these weights changed") into a *causal localization* ("putting these weights back
restores the capability, so the loss lived in them"). The diff finds suspects; the swap convicts.

```
   MOVE 1: DIFF (finds suspects)         MOVE 2: SWAP (convicts)

   before        after                   broken model     put W_before back
   W_before ──► W_after                  (after)          into the suspect slot
       └──── subtract ────┘                 │                    │
            ΔW = W_after − W_before          ▼                    ▼
            run instruments on both      capability low ──swap──► capability returns?
            "what changed, & where?"                              YES → loss WAS here
            → correlation                                         (causal localization)
```

> **Convince yourself.** Why is the swap necessary on top of the diff? *(The diff shows the weights
> changed and the capability dropped — but correlation. Maybe the real cause is elsewhere and these
> weights changed harmlessly. Only swapping a component back and watching the capability return
> isolates the cause. Diff = correlation; swap = causation.)*

---

## The discipline: blind pre-registration

Here is the part that separates this from a fishing expedition, and it is as important as any result.

When you can run dozens of instruments on a model, you can *always* find some number that tells the
story you wanted. The defense is **blind pre-registration**: before looking at the outcome, you write
down — and freeze, in version control — exactly which measurement you'll make, which comparison
counts as success, and what each result would mean. Then you unblind. You are bound to the
interpretation you committed to *before* you saw the answer.

> **Idea box.** Pre-registration = decide the bet before the dice land. You write "if metric X on
> comparison Y exceeds threshold Z, that means M," commit it, *then* compute. No post-hoc story-fitting,
> no quietly switching to the metric that looks best. The freeze is the whole point: a timestamp and a
> commit hash that prove you didn't move the goalposts.

> **Margin voice.** This sounds like bureaucracy. It is the opposite — it's the thing that makes a
> surprising result *believable*. When Chapter 12 reports "features green, capability red," the reason
> you should believe it isn't that we're trustworthy; it's that the comparison and its meaning were
> frozen before we knew the answer. Trust the timestamp, not the authors. (Chapter 21 makes this the
> book's transferable method.)

---

## The buried body: "before" is also ambiguous

> **Buried body.** Just as "preserved" is ambiguous until you say *at which level* (Chapter 0),
> "before" is ambiguous until you say *which stage*. There are multiple "afters" (pt-stage, mix-stage)
> and the right "before" differs by tower: the language tower's before is the public base model; the
> vision tower's before is the pre-trained SigLIP. A sloppy diff that compares the wrong endpoints
> manufactures fake changes (or hides real ones). Every diff in Part III names its exact endpoints,
> and every number names the stage and commit it came from (App. D). When you read "capability
> dropped," always ask: *from which before, to which after.*

This is not pedantry — it's the same lab discipline that caught real errors in our own work: numbers
quoted across an inconsistent before/after boundary drift just enough to flip a conclusion on a tight
margin. The fix is mechanical and absolute: every reported number traces to a committed computation at
a named stage, never to prose or memory.

---

## What the experiment will show (the road through Part III)

With the machine, the moves, and the discipline in place, here is what the diffs and swaps reveal —
each a chapter:

- **Ch 11 — the asymmetry:** diff each tower; vision is preserved (up to a frame change), language is
  rewritten. Same fine-tune, opposite fates.
- **Ch 12 — the green dashboard:** on the language tower, holds-side instruments read green while
  capability reads red, and a *swap* localizes the loss to the weights. (The summit.)
- **Ch 13 — no new features, full-rank:** the diff `ΔW` adds no new feature directions yet touches
  every direction.
- **Ch 14 — distribution ≠ capability:** a tiny graft closes most of the output gap and installs none
  of the skill.
- **Ch 15 — what re-weighting is:** dissect `ΔW` into gain, routing, and out-of-span, against a
  proper null.
- **Ch 16 — why GD makes this shape:** it all follows from `ΔW = δxᵀ`. (Already proven.)
- **Ch 17 — instrument-blindness:** why the holds-side instruments were *structurally* doomed to miss
  it.

> **Spine callback.** The experiment is built to watch the spine come apart: diff each tower into its
> **holds** (features, geometry) and **does** (capability, computation), with the *swap* as the
> does-side clincher, all under a frozen bet so the surprise is credible. The measure and the
> mechanism are about to disagree — and we've set things up so that when they do, you can trust it.

> **Spine callback (closing).** A diffable model, two moves (diff and swap), one discipline (freeze
> the bet before you look). That is the experiment. Now we run the first diff — on the two towers —
> and find that the same fine-tune treats them as opposites.
