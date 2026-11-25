# Chapter 5 — Learning is editing weights

> *The substrate is almost complete: a layer makes a vector (Ch 1), directions carry concepts
> (Ch 2), a weight matrix is rotate-stretch-rotate (Ch 3), information moves by resemblance into a
> residual stream (Ch 4). One question remains, and it is the one the whole book turns on: when a
> model **learns**, what physically changes? The answer — it edits the weights `W`, and the edit has
> a very particular shape — is the seed from which every Part III result grows.*

---

## Where does a new ability physically go?

A base model can't do some task. You fine-tune it. Now it can. *Where did the new ability go?*

It didn't go into the activations `h` — those are recomputed fresh for every input; they store
nothing between runs. It didn't go into the architecture — the boxes and arrows are unchanged. The
only thing that persists from training to test, the only thing that *remembers*, is the **weights**
`W`. So:

> **Learning is the editing of weights.** Whatever a model "knows how to do" lives in the numbers
> in its weight matrices. Fine-tuning is the act of changing those numbers. To understand what
> fine-tuning preserves or destroys, we must understand *what kind of change it makes to `W`.*

This chapter answers that at the level of *shape* — what the edit looks like — and leaves the full
consequences for Chapter 16. The shape alone is already startlingly informative.

> **Spine callback (up front).** The weights `W` are the **does** side of the spine. So "learning =
> editing weights" means *learning edits the does side.* If the does side is what fine-tuning
> touches, and our storage-reading instruments read the holds side, you can already smell why they
> might miss it. This chapter makes the edit concrete.

---

## The smallest concrete case: one step of gradient descent

How does training decide what to change? By the simplest possible rule, applied relentlessly:

1. Run an input through the model; measure how wrong the output is (the **loss** `L`).
2. Ask, for every weight: *which way should I nudge it to make the loss smaller?* That's the
   **gradient**, `∂L/∂W`.
3. Take a small step in that direction: `W ← W − η · ∂L/∂W`, where `η` is a small step size.

Repeat millions of times. That's gradient descent — "roll downhill on the loss, a little at a
time." The only thing we need to understand deeply is **what one step writes into `W`** — the
quantity `ΔW = −η · ∂L/∂W`.

> **Idea box.** Training is downhill walking. Each step, you feel which way is down (the gradient)
> and shuffle a little that way. The *accumulated* shuffle, summed over all steps, is the total edit
> `ΔW` that turned the base model into the fine-tuned one. Everything about what fine-tuning did is
> contained in that one matrix `ΔW`. Our whole Part III is the autopsy of `ΔW`.

---

## The shape of the edit: an outer product

Here is the central fact of the chapter. For a layer `y = Wx`, one step's edit to `W` is not some
arbitrary matrix. It has a rigid, simple form:

> `ΔW = −η · δ xᵀ`,
>
> where `x` is the **input activation** the layer saw, and `δ = ∂L/∂y` is the **error signal**
> coming back from above.

This is an **outer product** (Chapter 3's rank-1 object): the matrix whose `(i,j)` entry is
`δ_i · x_j`. We'll derive it properly from the chain rule in Chapter 16; for now, just absorb its
shape. An outer product is the most lopsided matrix there is — it reads off **one** direction (`x`)
and writes to **one** direction (`δ`):

```
         writes toward δ
              ▲
              │ δ          ΔW = δ xᵀ :
              │              "whatever comes in along x,
   ───────────┼─────►          push the output toward δ"
              │  x  reads along x
```

The total edit over the whole run is a **sum** of these, one per step:

> `ΔW = −η Σ_t δ_t x_tᵀ`.

A giant pile of "if `x`, then nudge toward `δ`" edits, added up. Hold onto that picture — it is the
single most useful image in the book.

---

## The buried body: the edit is built from activations the model already has

Now the one fact to carry into Part III. Look at what builds `ΔW`: the **`x_t`** are the input
activations the model produced *during training*. They are not arbitrary directions chosen from
thin air — they are the activations the **pretrained** model already makes.

> **Buried body.** `ΔW` is assembled out of the model's *own existing activations* `x`. On the side
> that **reads** an incoming vector, the edit can only act along directions the model already had.
> Learning here doesn't invent new input directions to read from — it reuses the ones already
> present. (This is the precise sense in which fine-tuning is "lazy in features." Chapter 16 turns
> it into the result "no new features"; Chapter 13 measures it.)

This is the seed of nearly everything ahead, so let's make the reader plant it themselves.

> **Convince yourself (the key exercise of Part I).** Given `ΔW = δ xᵀ`, compute what the edit does
> to an incoming vector `v`: `ΔW v = δ (xᵀ v) = δ ⟨x, v⟩`. Now: if `v` is **perpendicular** to `x`,
> what is `ΔW v`? *(Zero.)* So the edit completely ignores any input direction orthogonal to the
> activations `x` it was built from — it only "fires" on directions already in the span of the
> model's existing activations. **That** is why the *read side* of fine-tuning is in-span. (Notice
> we said *read side* — the `x` side. The `δ` side, where the edit *writes*, is a separate story we
> open in Chapter 16. Keep the two sides apart; collapsing them is the most common mistake in the
> whole subject.)

> **Trap box.** "Learning adds new capabilities, so it must add new directions/features." The shape
> `ΔW = δxᵀ` says otherwise on the read side: the edit reuses existing activation directions to read
> from. New capability comes not from new *features* to read, but from new *couplings* — new
> "if this, then that" wiring (the `δ`-to-`x` pairings) built on old parts. New recipe, same
> ingredients. (Chapter 13's "no new features ≠ no new learning.")

---

## What one matrix `ΔW` will have to explain

Because `ΔW` is the *entire* difference between the base model and the fine-tuned one, every Part
III finding is, in the end, a statement about this one matrix. Previewing, so you see the through-line:

- It reads only along existing activations (in-span read side) → **no new features** (Ch 13).
- It's a sum of *many* outer products over diverse steps → **full-rank**, fat in every direction →
  invisible to low-rank instruments (Ch 13, Ch 17).
- Its writes (`δ`) needn't align with old output directions → it **re-routes** content, and can
  even write **out-of-span** (Ch 15) — the part the simple "in-span" story has to be careful about.
- The capability lives in the *specific* directions it wrote, not generic ones → **subspace
  necessity** (Ch 14).

Every one of those is a property of `ΔW = −η Σ δxᵀ`. We've now built the object; Part II builds the
instruments to inspect it, and Part III performs the autopsy.

> **Spine callback (closing).** Learning edits the **does** side (`W`), and the edit `ΔW = δxᵀ`
> reads from the model's existing **holds** (activations `x`) while writing new couplings (`δ`).
> Already the asymmetry of the spine is visible in the *form of the gradient*: holds get reused,
> does gets rewritten. Part I is complete — we have the machine and we know what learning writes
> into it. Now we sharpen our eyes: Part II builds the instruments that read each side, so that in
> Part III we can catch holds and does coming apart.
