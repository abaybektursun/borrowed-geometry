# Chapter 16 — Why gradient descent produces this shape

> *Part III has shown the dissociation three times: vision survives while language is rewritten
> (Ch 11), features and geometry stay green while capability dies (Ch 12), and the change touches
> every direction yet adds no new feature while matching outputs fails to install the skill
> (Ch 13–14), with the weight change itself split into gain, routing, and out-of-span pieces
> (Ch 15). Each was an observation. This chapter turns them into a **consequence**. We write down
> the one line of mathematics that says what learning physically does to a weight matrix — and
> watch every empirical finding fall out of it.*

---

## One line, and everything follows

Here is the entire chapter in advance. A linear layer computes `y = Wx`. Training adjusts `W` by
gradient descent. The gradient of the loss with respect to `W` has a shape — not a complicated
shape, the simplest possible non-trivial one — and that shape *forces* the findings of Part III.

> **The one line.** For a layer `y = Wx`, the weight update is an **outer product**:
> `ΔW = −η · δ xᵀ`, where `x` is the input activation and `δ = ∂L/∂y` is the error signal arriving
> from above.

Everything in this chapter is reading consequences off that line. By the end you should feel that
the green dashboard of Chapter 12 was not a surprise waiting to be discovered — it was *written
into the form of the gradient* the whole time, and anyone who looked at `ΔW = −η δxᵀ` with the
right questions could have predicted it.

---

## Deriving the line (it's just the chain rule)

We promised to teach only as deeply as the result needs, so here is the derivation in full — it
fits in a paragraph.

The layer outputs `y = Wx`. The scalar entry `y_i = Σ_j W_ij x_j`. The loss `L` depends on `W`
only through `y`. By the chain rule, the gradient with respect to one weight is

> `∂L/∂W_ij = (∂L/∂y_i)(∂y_i/∂W_ij) = δ_i · x_j`, where `δ_i := ∂L/∂y_i`.

Stack those over all `i, j` and the matrix of gradients is the **outer product** `δ xᵀ` (the
matrix whose `(i, j)` entry is `δ_i x_j`). Gradient descent steps against it:

> `ΔW = −η · δ xᵀ`   (one example) ,    `ΔW = −η Σ_t δ_t x_tᵀ`   (summed over the run).

That's the whole derivation. The only object that matters is the **outer product** `δxᵀ`, and the
two vectors that build it: the input activation `x` and the error signal `δ`.

> **Idea box.** An outer product `δxᵀ` is the most lopsided matrix there is: it reads off **one
> direction** (`x`) on the input side and writes to **one direction** (`δ`) on the output side.
> "Whatever comes in along `x`, push the output along `δ`." Training is nothing but a giant pile of
> these "if `x`, then nudge toward `δ`" edits, summed up. Every property of the fine-tuned weight
> change is a property of that pile.

```
   ONE step (rank-1)                  THE RUN (sum of thousands)
                                                              all the findings:
     reads along x  ──►  writes        ΔW = Σ δ_t x_tᵀ
     (a held               toward δ                          • reads only along {x_t}
      activation,          (the error,    δ₁x₁ᵀ              →   no new features (Ch 13)
      in-span)             can be          + δ₂x₂ᵀ           • δ free, can write outside
                           out-of-span)    + δ₃x₃ᵀ           →   out-of-span install (Ch 15)
        x ───────────────► δ              + ⋯ (×1000s)       • many rank-1 stacked
        ┌───┐    rank 1    ┌─────────┐    ─────────          →   full-rank (Ch 13)
        │▓  │   ────────►  │▓▓▓▓▓▓▓▓▓│    = full, fat        • δ ≠ x's old output dir
        └───┘              │▓▓▓▓▓▓▓▓▓│      in every dir     →   routing (Ch 15/16)
       one stripe          └─────────┘     (eff-rank ~1440)  • {δ,x} error-selected
                           many stripes                      →   subspace-necessity (Ch 14)
```

This single picture *is* Part III. Each arrow from the right column is a chapter; all of them are
properties of the pile on the left. The rest of the chapter just reads them off, one at a time.

> **Margin voice.** Real layers have nonlinearities and many examples, and `δ`/`x` are
> per-example. None of that changes the shape: the update is *still* a sum of outer products
> `Σ δ_t x_tᵀ`. The outer-product form is robust; it's the load-bearing fact, so we build on it.

---

## Consequence 1 — the read side is in-span (lazy in features)

Look at what `ΔW` does to an incoming vector `v`:

> `ΔW v = (Σ_t δ_t x_tᵀ) v = Σ_t δ_t (x_tᵀ v) = Σ_t δ_t ⟨x_t, v⟩`.

The only thing about `v` that matters is its **overlap with the `x_t`** — the input activations
that occurred during training. If `v` is orthogonal to every `x_t`, then `ΔW v = 0`: the update
ignores it entirely. So:

> **The read side of `ΔW` lives in the span of the pretrained activations.** The update reads from
> the directions the model already had. It does **not** invent new input features to read from.

This is exactly Chapter 13's "no new features." It is forced: the gradient can only build `ΔW`
out of activations `x` that the *pretrained* model produced, so on the read side the change is
confined to pre-existing structure. Learning here is **lazy in features** — it reuses the input
directions the base model already represents. This is why probes and SAEs (which read input-side
features, above the fault line) see "nothing new": there *is* nothing new to read on that side, by
construction.

> **Convince yourself.** Why does this immediately explain why a feature-probe finds "the same
> features, intact" after fine-tuning? *(Because `ΔW` reads only along pre-existing activation
> directions — it cannot manufacture a new input feature, so the feature inventory the probe scans
> is unchanged. The probe is reading the side the update left alone.)*

---

## Consequence 2 — the write side can go out-of-span (rich in coupling)

Now look at the *output* side. `ΔW v` produces a vector in the span of the **`δ_t`** — the error
signals. And here is the asymmetry that resolves the apparent paradox of Chapter 15:

> The error signal `δ` is **not** constrained to the model's existing output directions. `δ` is
> whatever direction reduces the loss — it can point anywhere, including directions the pretrained
> model never used on its output side. So while the **read** side is pinned in-span, the **write**
> side is free to go **out-of-span**.

This is the reconciliation the careful reader has been waiting for. "In-span" was always a
statement about the **read** side (`x` is a pretrained activation). It was never a statement about
the **write** side (`δ` writes wherever the loss demands). Chapter 15 found that an *out-of-span*
component of the weight change was causally necessary to install vision — and that is not a
contradiction of "in-span." It is the write side doing exactly what the gradient form permits:
reading from old directions, writing toward new ones.

> **Trap box.** "The change is in-span, so it can't install anything genuinely new." This conflates
> read-side and write-side. `ΔW = δxᵀ` reads in-span (`x`) **and** can write out-of-span (`δ`). The
> single most common way to misread the whole program is to apply "in-span" to both sides at once.
> The gradient form keeps them separate, and so must you.

So fine-tuning is **lazy in features** (read side, reuses old directions) but **rich in coupling**
(write side, builds new direction-to-direction maps). That phrase — *lazy in features, rich in
coupling* — is the one-line summary of the mechanism.

---

## Consequence 3 — full rank (touches every direction)

A single outer product `δxᵀ` is rank 1. But `ΔW = Σ_t δ_t x_tᵀ` is a **sum** of many of them, over
many training steps with many different `(x_t, δ_t)` pairs. A sum of `k` generic rank-1 matrices
has rank up to `k`, and with thousands of diverse steps the sum is **full-rank** (or close to it —
the measured effective rank in our setting is ~1440, essentially the full dimension).

> **Idea box.** Each training step writes one thin rank-1 stripe. Run thousands of diverse steps
> and the stripes fill the whole matrix — the change becomes fat in *every* direction, not
> concentrated in a few. That is what "full-rank rewrite" means, and it falls straight out of
> "sum of many outer products."

This is the structural reason the green instruments are blind (the meta-thesis of Chapter 17,
previewed here as a theorem rather than an observation):

> **Why low-rank and sparse instruments must miss it.** An instrument that looks for *a few*
> special directions (low-rank methods) or *a few* active features (sparse methods) is built on the
> assumption that the interesting change is concentrated. A full-rank change has **no** few special
> directions — its action is spread across all of them. So an instrument tuned to find concentrated
> structure is *guaranteed* to report "nothing notable here," not because nothing happened but
> because what happened is the one shape that instrument cannot represent. **The blindness is
> forced by the rank.**

> **Convince yourself.** Recall the two matrices from Chapter 3: one with singular values
> `(10, 0.1, …, 0.1)` (energy in one direction) and one with `(1, 1, …, 1)` (energy spread across
> full rank). Which one does a "top-k directions" instrument summarize well, and which one does it
> completely misrepresent? *(The first; the second — full-rank, no top-k captures it. Fine-tuning's
> `ΔW` is the second kind.)*

---

## Consequence 4 — routing, and why it carries the forgetting

Put `ΔW` in a meaningful basis (Chapter 3, Chapter 15): write `M = UᵀΔW V`, where `U`, `V` are the
base model's own singular directions. Then:

- the **diagonal** of `M` is **gain**: rescaling each existing direction's existing input→output
  pairing (make direction `i` a bit stronger or weaker, *same* pairing).
- the **off-diagonal** of `M` is **routing**: taking what came in along direction `j` and sending
  it out along a *different* direction `i` — a *new* pairing.

Why does the outer-product form produce routing and not just gain? Because `δ` (the output
direction the update writes to) is the *error* direction — the direction that reduces loss — and it
has no reason to coincide with the base model's existing output direction for input `x`. When `δ`
differs from "where `x` used to go," the update `δxᵀ` is precisely an **off-diagonal** entry: it
re-routes `x`'s content to a new destination. Gradient descent re-routes by default; it only stays
on the diagonal (pure gain) in the special case where the loss wants exactly the existing pairing,
just scaled.

And re-routing is exactly what *breaks a capability while preserving its parts*. The features
(read side) are untouched (Consequence 1); the directions still exist; but the **map between them**
— who sends to whom — is rewritten. The model still holds every piece and no longer wires them into
the old computation. That is Chapter 12's green dashboard, derived: features intact (read side
lazy), capability gone (coupling re-routed). In our measurements the routing component is the one
that causally carries the text-forgetting — consistent with this derivation, and labeled as the
discovery-grade result it is (Ch 15).

> **Spine callback.** *Holds* is the read side — the directions, the features — and the gradient
> leaves it in-span and lazy, so it survives. *Does* is the coupling — the map between directions —
> and the gradient re-routes it freely (off-diagonal, full-rank, write-side out-of-span), so it is
> rewritten. The spine is not a metaphor about models in general; for a *fine-tuned* model it is a
> theorem about the shape of `δxᵀ`.

---

## Consequence 5 — subspace-necessity (why random edits fail)

One last finding falls out. Chapter 14 reported that the lost capability can be reinstalled only by
an edit inside the **specific** subspace that `ΔW` wrote, at roughly its effective rank — and that a
*random* subspace of the same rank fails. Why privileged, not generic?

Because the update directions `δ_t`, `x_t` are **not random** — they are error-driven, selected by
the loss to do a specific job. The capability lives in the particular coupling those directions
build. A random subspace of the same dimension has the same *size* but points the wrong *way*: it
doesn't contain the `δ`-to-`x` pairings the task actually needs. Same rank, wrong directions, no
capability. Dimension is necessary but not sufficient — **direction** is the whole content.

> **Idea box.** Rank is *how many* knobs you turn; the change-subspace is *which* knobs. A random
> edit of the right rank turns the right *number* of knobs and the *wrong* knobs. The gradient
> turned the right knobs because the loss told it which ones. That's why you can't shortcut the
> capability back in with a generic low-rank patch — and it's the deepest reason "matching the
> outputs" (Ch 14) doesn't install the skill: outputs are cheap, the *specific coupling* is not.

---

## The buried body, and the payoff

> **Buried body.** The one genuinely subtle step in this chapter is **read-side vs write-side**.
> `ΔW = δxᵀ` is in-span on the read side (`x`) and free on the write side (`δ`), *simultaneously*.
> Everything coherent about Part III depends on holding both at once. Collapse them — say "the
> change is in-span" without "on the read side" — and the out-of-span install (Ch 15) looks like a
> contradiction instead of a consequence. The rest of the chapter is bookkeeping on the outer
> product; *this* is the step to get right.

And the payoff — the thing that makes this a chapter and not an appendix:

> **The findings were inevitable.** From one line, `ΔW = −η δxᵀ`:
> - no new input features (read side in-span) — Ch 13;
> - an out-of-span install is *possible* (write side free) — Ch 15;
> - full-rank, hence invisible to low-rank/sparse instruments — Ch 13, Ch 17;
> - routing-dominated, hence capability rewritten while parts survive — Ch 12, Ch 15;
> - capability tied to the *specific* change-subspace, not generic rank — Ch 14.
>
> Five empirical results, one gradient. *Lazy in features, rich in coupling.*

This is what we meant in Chapter 0 by turning a surprise into a theorem. The green dashboard is
not a quirk of one model. It is the visible signature of the shape of the gradient — and now you
can re-derive it from scratch (the book's acceptance test: spine + `ΔW = δxᵀ` ⟹ the central
result), without the text in front of you.

> **Spine callback (closing).** The measure is not the mechanism — and now we know *why* it can't
> be, for a fine-tuned model. The mechanism is the coupling the gradient re-routes; the measures
> read the features the gradient leaves alone. They were always going to disagree. The gradient's
> own shape guaranteed it.
