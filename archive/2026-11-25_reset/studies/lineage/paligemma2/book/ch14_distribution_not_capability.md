# Chapter 14 — The distribution is not the capability

> *Chapter 12's third green light was the most tempting one: the model's outputs are nearly
> recoverable — a small edit brings most of them back. Surely, then, the knowledge is "right there,"
> one nudge away. This chapter tests that hope directly, with a graft experiment, and watches it fail
> in the cleanest way possible: you can close most of the output gap and install **none** of the
> capability. Matching what a model *says* is not the same as restoring what it can *do*.*

---

## The most seductive escape hatch

After the summit, a reasonable person reaches for one last comfort. Yes, capability dropped — but
Chapter 12 said the *distribution* is recoverable: a small, cheap edit restores most of the output
probabilities. If the right answers are almost back in the output, isn't the capability basically
there, just needing a final polish?

This is the most natural and most dangerous inference in the book, because it *feels* like it has to
be true. The output is where the answer lives; if the output is right, the ability must be present.

> **The question this chapter earns.** If you make a model's output *distribution* match a capable
> model's, have you given it the *capability*? Or can the outputs match while the ability stays
> absent?

We test it head-on. The instrument is a **graft**.

---

## The experiment: a low-rank graft (GraftLM)

Take the base model (which lacks the new capability) and **graft** in a small, low-rank piece of the
fine-tuned model's weight change — just enough to pull the base model's outputs toward the
fine-tuned model's. Then measure two things separately, on the two sides of the fault line (Chapter
9):

1. **Distribution (holds side):** how much of the **KL gap** between base and fine-tuned outputs did
   the graft close? (Chapter 7: KL = how different two output distributions are.)
2. **Capability (does side):** how much of the actual **task** did the graft install? (Chapter 8:
   behavioral eval — here, RefCOCO, a grounding task the fine-tuned model can do and the base cannot.)

The result is the whole chapter:

> A rank-8 graft closes **58% of the KL gap** — and installs **0% of the task** (0/… RefCOCO).

```
   KL gap closed (outputs match)     ████████████░░░░░░░░  58%   ← holds side
   RefCOCO capability installed       ░░░░░░░░░░░░░░░░░░░░   0%   ← does side
```

> **Numbers, sourced.** 58% KL closed / 0% RefCOCO is the GraftLM result (conceptual note §7 / App.
> D, committed metrics). Two measurements, two sides of the fault line, maximally divergent.

More than half the output gap, gone. None of the capability, present. The model now *says* much of
what the capable model says, and *cannot do* what the capable model does.

> **Idea box.** A graft that matches outputs is a model that learned to *parrot*. It reproduces the
> surface — the probabilities — without the machinery that earns them. 58% of the words right, 0% of
> the skill. The distribution is the *transcript* of capability, not the capability; you can forge
> the transcript without sitting the exam.

---

## Why outputs are cheap and capability is dear

Why should matching 58% of the distribution buy 0% of the task? Because they are measurements on
opposite sides of the fault line, and the cheap side is the output.

An output distribution is a low-dimensional shadow of the computation — it's what comes out the end.
Many different internal computations can cast nearly the same shadow (Chapter 7's blindness of the
distribution instrument). So nudging the shadow to look right (closing KL) is *cheap*: a small,
low-rank edit can do it, because you only have to fix the *projection onto the output*, not the
*computation that produces it.*

Capability, by contrast, is the computation itself — and Chapter 13 showed that computation lives in a
**full-rank** re-wiring of the recipe. You cannot install a full-rank re-wiring with a rank-8 patch.
The graft has enough degrees of freedom to fix the output shadow and nowhere near enough to rebuild
the recipe. Hence: outputs cheap (low-rank suffices), capability dear (needs the full re-wiring).

> **Trap box.** "We closed most of the KL gap, so we mostly restored the model." This reads a does-side
> conclusion (restored capability) off a holds-side measurement (KL). It is the green dashboard in its
> purest, most quantified form: 58% green, 0% real. **KL closed ≠ capability installed.** Whenever you
> see "we recovered the model's behavior" defended by a distribution match, demand the behavioral
> number. Here the behavioral number is zero.

---

## Where the capability actually lives: a privileged subspace

The graft experiment does more than refute the escape hatch — it locates the capability. If a *random*
low-rank or generic edit could install the skill, capability would be "cheap" in the does-side sense
too. It can't. The capability can be installed **only** by an edit inside the *specific* subspace that
`ΔW` actually wrote, and **only** at roughly its effective rank. A random subspace of the *same rank*
fails at every rank.

> Capability requires a ~eff-rank edit **inside the ΔW change-subspace**. Low-rank (≪ eff-rank) edits
> fail; random-subspace edits of equal rank fail. (GraftLM, for RefCOCO.)

This is **subspace necessity**, and Chapter 16 explains *why*: the update directions `δ`, `x` are
error-driven, selected by the loss to do a specific job, so the capability lives in *those particular*
directions — not in a generic subspace of the same size. Rank is *how many* knobs; the change-subspace
is *which* knobs. The graft turned a few generic knobs and got the output-shadow approximately right;
it never turned the right knobs, so the skill never appeared.

> **Convince yourself.** Two edits have the same rank `r`: one is inside `ΔW`'s change-subspace, one is
> a random `r`-dimensional subspace. The first can install the capability; the second can't. What does
> that tell you about whether "amount of change" (rank, norm) determines capability? *(It doesn't —
> **direction** does. Same size, opposite outcome. Capability is a *which-directions* property, not a
> *how-much* property. This is why Chapter 13's "full-rank" alone isn't the whole story — Chapter 15
> asks *which* full-rank directions matter.)*

---

## The buried body: the distribution is a proxy, and proxies can be gamed

> **Buried body.** The output distribution is a **proxy** for capability, and this chapter is the
> proof that the proxy can be satisfied without the target. That's not a quirk of grafting — it's the
> general hazard of *any* holds-side proxy (features, geometry, KL): each is a measurement that
> *correlates* with capability under normal conditions and *comes apart* from it under intervention.
> Fine-tuning (and grafting) are interventions, so they are exactly the regime where the proxy and the
> target diverge. **The only un-gameable instrument is the one that makes the model do the task**
> (Chapter 8). Everything else can read green on a model that can't.

This is why the book keeps insisting on causal, behavioral tests. Not because holds-side instruments
are useless — they tell you true things about what the model *holds* — but because the moment you use
them to certify what the model can *do*, you've stepped onto the wrong side of the fault line, and a
58%/0% result is what's waiting for you there.

> **Spine callback.** Distribution (holds) closed 58%; capability (does) installed 0%. The two sides of
> the spine, measured at once, maximally apart. Matching what the model *says* — the measure — did
> nothing for what it can *do* — the mechanism. *The measure is not the mechanism*, now with a number
> on the gap: 58 points of measure, zero points of mechanism.

> **Spine callback (closing).** Outputs are a cheap, gameable shadow; capability is a full-rank
> re-wiring living in a privileged subspace. You can forge the shadow and install no skill. We've now
> shown the change is featureless, full-rank, and located in a specific subspace — and that matching
> outputs can't reach it. The last empirical question: *within* that full-rank change, what is gain,
> what is routing, what is out-of-span — and which part carries the function? That needs a null the
> field forgot. Chapter 15.
