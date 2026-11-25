# Chapter 11 — The asymmetry

> *The experiment is set (Ch 10): a diffable model, two towers of the same kind of machine, the
> diff-and-swap moves, a frozen bet. We run the first diff — the same fine-tune, applied to the same
> assembly — and ask of each tower: what was preserved? The two answers could not be more different.
> Vision survives; language is rewritten. This is the first time the spine visibly comes apart.*

---

## The same fine-tune, two towers — one question

PaliGemma 2 is one model trained in one process. Inside it sit two towers of the same kind (Chapter
4): the **vision tower** (A) and the **language tower** (B). Ask each the *identical* holds-side
question (Chapter 7): *how much of your representational structure survived the fine-tune?* — measured
the same way, with the rotation-blind geometry tools (CKA / similarity of arrangements).

If fine-tuning were a uniform process — a single "amount of change" applied to the model — the two
towers should report similar numbers. They don't. They report nearly opposite ones.

> **The question this chapter earns.** Is "how much did fine-tuning change the model?" even a
> well-posed question for the model *as a whole* — or does the answer depend entirely on *which part*
> you ask?

---

## The result: 0.93 versus 0.16

The diff, scored as representational preservation `S` (1 = perfectly preserved arrangement, 0 =
unrecognizable):

- **Vision tower (A):** `S_A ≈ 0.93`. The arrangement of visual representations is almost entirely
  preserved. Whatever fine-tuning did to the vision side, it left the *structure* nearly intact — it
  **re-addressed** the existing representations (changed the frame, the connector — Chapter 2's "change
  of basis") rather than rebuilding them.
- **Language tower (B):** `S_B ≈ 0.16`. The arrangement of language representations is largely
  **rewritten**. The language side did not keep its structure; it was substantially rebuilt.

```
   preservation S  (1 = kept, 0 = rewritten)

   vision  A  ████████████████████░  0.93   "kept + re-addressed"
   language B  ███░░░░░░░░░░░░░░░░░░  0.16   "rewritten"

                same model, same fine-tune
```

> **Numbers, sourced.** `S_A ≈ 0.93` and `S_B ≈ 0.16` are the A1 result; they trace to the conceptual
> note §7 / App. D, computed from committed metrics — not quoted from prose (the Chapter-21 rule).

Same model. Same fine-tune. Opposite fates. The vision tower is treated as a resource to *re-use*; the
language tower is treated as a substrate to *overwrite*.

> **Idea box.** Fine-tuning is not one knob with one setting. It re-addresses what it can re-use and
> rewrites what it must repurpose. The vision tower already produced useful representations for the
> task, so the fine-tune mostly changed *how to read them* (the connector, the frame) — cheap, and
> structure-preserving. The language tower had to be turned into something new, so it was *rewritten*
> — expensive, and structure-destroying.

---

## Why the two fates are a real finding (not an artifact)

A skeptic should ask: maybe vision just got an easier task, or the metric flatters one tower. Two
things make the asymmetry a genuine finding rather than an artifact.

**First, the towers are the same kind of machine** (Chapter 4: both attention + residual). If they
were architecturally different, different preservation numbers would be unremarkable — apples and
oranges. Because they're the *same* kind of thing measured the *same* way, the gap is about *what
fine-tuning did*, not about what the towers are.

**Second, the asymmetry is corroborated by where the connector change lives.** The vision side's
preservation comes with a **diffuse re-basis** in the connector (W11-B): the change that lets the LM
read vision is spread thinly across the connector as a *re-addressing* of pre-existing SigLIP
structure — consistent with "kept + re-addressed," not "rebuilt." The two observations agree:
vision's structure is intact *and* the adaptation lives in how it's read, not in what it is.

> **Convince yourself.** If the vision tower's representations are 0.93-preserved but the model can
> now use them for a new task, where did the *adaptation* go? *(Into the **reading** of them — the
> connector / frame — not into the representations themselves. Chapter 2: a change of basis preserves
> the arrangement while changing the coordinates. "Re-addressed, not rebuilt.")*

---

## The spine, visibly apart for the first time

This is the first place in Part III where holds and does separate in plain sight — and it sets up the
summit:

- The vision tower shows **holds preserved** (`S_A ≈ 0.93`) — and, as it happens, its capability is
  also retained, because the structure it needs is intact and merely re-addressed. Holds preserved,
  does preserved. *Narrow* fault line (Chapter 9): what's held is what's used.
- The language tower shows **holds rewritten** (`S_B ≈ 0.16`) — and here is where the next chapter
  lands: even where structure *is* still decodable, the original **capability** is gone. Holds (the
  decodable facts) partly survive; does (the capability) does not. *Wide* fault line.

So the fault-line width (Chapter 9's ruler) is **not a constant** — it's *narrow for vision, wide for
language*, in the same model under the same fine-tune. The width is a property of a particular
subsystem under a particular change, and the contrast between the towers is the cleanest possible
demonstration of that.

> **Spine callback.** Vision: holds kept (0.93), re-addressed not rebuilt — narrow fault line. Language:
> holds rewritten (0.16), and (next chapter) capability gone even where facts remain decodable — wide
> fault line. The same fine-tune produced both. *The measure is not the mechanism* — and even the
> *gap* between measure and mechanism varies by subsystem. The spine doesn't just bend; it bends by
> different amounts in different places.

---

## The buried body: "preserved" and "rewritten" are about *structure*, not capability

> **Buried body.** `S_A` and `S_B` are **holds-side** numbers — they measure preservation of the
> representational *arrangement* (Chapter 7's geometry), nothing more. "Vision preserved" means
> *vision's structure is intact*; it does **not**, by itself, mean "vision capability retained" (that
> happens to also be true for vision, but it's a *separate* does-side fact requiring a does-side
> instrument). And critically, "language rewritten" (`S_B ≈ 0.16`) is **not** the same as "language
> capability lost" — a rewritten structure could in principle still support the capability. The
> capability claim needs its own does-side test. That test is the next chapter, and its result —
> capability gone, isolated by a swap, *even where facts are still decodable* — is what turns the
> asymmetry from "the towers changed by different amounts" into the summit of the book.

Don't let the vivid 0.93-vs-0.16 contrast tempt you into reading capability off a geometry number.
The asymmetry is a holds-side finding. It *motivates* the does-side investigation; it doesn't replace
it. (This is exactly the discipline of Chapters 7–9: never read the does side off a holds-side
instrument.)

> **Convince yourself.** Someone concludes from `S_B ≈ 0.16` alone that "the language model lost its
> capability." What did they skip, and what instrument settles it? *(They read a does-side conclusion
> off a holds-side number; the capability question is settled only by a behavioral eval — and, for
> the locus, the causal weight swap of Chapter 12.)*

---

> **Spine callback (closing).** The first diff splits the model in two: vision kept and re-addressed
> (holds preserved, narrow fault), language rewritten (holds disrupted, wide fault). The spine is
> visibly apart, and the fault-line width is shown to vary within a single model. We've established
> *that* the towers diverge. Next we go to the language tower and run the does-side instruments — and
> find the green dashboard: features and geometry intact enough to read green, capability dead, the
> loss nailed to the weights by a swap. The summit.
