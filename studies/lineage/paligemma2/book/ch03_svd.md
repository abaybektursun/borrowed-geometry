# Chapter 3 — The one tool: SVD

> *Prerequisite earned in Ch 1–2: a layer makes a vector `h`, and directions in that space carry
> meaning. Now we ask the other half of the spine — not what a layer **holds**, but what a weight
> matrix **does** — and it turns out there is exactly one tool that answers it cleanly.*

---

## The question that forces the tool

A weight matrix `W` takes a vector in and puts a vector out: `y = Wx`. That's the whole job. But
"multiply by `W`" is opaque. If I hand you a 2000×2000 grid of numbers and ask *what does this
matrix do?*, you cannot see it. The numbers don't speak.

So here's the honest question, the one that earns everything in this chapter:

> **Is there a way to look at any matrix and just *see* what it does — as a short list of simple,
> visualizable steps?**

The answer is yes, and it is the same answer for *every* matrix, no exceptions. That universality
is why this single tool — the **singular value decomposition**, SVD — is the one piece of linear
algebra this book leans on hardest. We will read the entire "does" side of the spine through it.
If you own one thing from Part I, own this.

> **Margin voice.** Most linear-algebra courses bury the SVD in the last week, after eigenvalues,
> as if it were advanced. It's backwards. The SVD is the most *concrete* thing in the subject —
> it's the one that comes with a picture. We put it first because we need it most.

---

## The smallest concrete case: what a matrix does to a circle

Forget 2000 dimensions. Take the smallest case that isn't trivial: a 2×2 matrix acting on the
plane. And don't track individual vectors — track a whole *shape*. Feed the matrix the unit
circle (every direction of length 1) and watch what comes out.

Here is the fact that the entire SVD rests on, and you can hold it in your hand:

> **Every matrix turns the unit circle into an ellipse.** Always. A circle in, an ellipse out
> (possibly squashed flat, possibly rotated, but always an ellipse).

```
        input                          output
     (unit circle)                    (ellipse)

         · · ·                          · ·
       ·       ·          W           ·      · ·
      ·    +    ·     ───────►       ·    +     · ·
       ·       ·                       ·       · ·
         · · ·                          · · ·
                                   (stretched along one
                                    axis, rotated)
```

Take a second with that. It is not obvious that a generic linear map should send a perfectly
round thing to something as orderly as an ellipse — it could in principle have made a mess. It
doesn't. *Linearity forces order.* And an ellipse is a deeply simple object: it has a longest
axis, a shortest axis, they're perpendicular, and you know its full shape from those axes alone.

That simplicity is the whole gift. If the output is always an ellipse, then "what the matrix
does" is fully captured by:

1. **which input directions** became the ellipse's axes, and
2. **how much each was stretched.**

Everything else is consequence.

> **Idea box (the SVD before any symbols).** A matrix does three plain things in a row:
> **rotate, then stretch along the axes, then rotate again.** That's it. The first rotation lines
> up the special input directions with the coordinate axes; the stretch scales each axis by a
> fixed amount; the second rotation places the result where it belongs. Any matrix, any size —
> always exactly these three steps. The SVD is just the name for reading those three steps off the
> matrix.

---

## Naming it: `W = U Σ Vᵀ`

Now we write the idea box in symbols. The claim is that **any** real matrix `W` (any shape,
`m×n`) factors as

> `W = U Σ Vᵀ`

where each piece is one of the three plain steps:

- **`Vᵀ` — the first rotation.** `V` is an orthonormal matrix (its columns are perpendicular unit
  vectors). Multiplying by `Vᵀ` is a pure rotation/reflection: it changes no lengths, no angles.
  Its job is to take the matrix's special input directions — the columns of `V`, call them
  `v₁, v₂, …` — and line them up with the coordinate axes.
- **`Σ` — the stretch.** `Σ` is diagonal, with non-negative numbers `σ₁ ≥ σ₂ ≥ … ≥ 0` down the
  diagonal. It does nothing but scale axis `i` by `σ_i`. These numbers, the **singular values**,
  are the lengths of the ellipse's semi-axes — *exactly the "how much each was stretched" from
  above.*
- **`U` — the second rotation.** `U` is orthonormal again, another pure rotation/reflection. Its
  columns `u₁, u₂, …` are where the stretched axes end up: the directions of the output ellipse's
  axes.

Put together, `Wx = U Σ Vᵀ x` reads right-to-left as: *rotate the input so its special directions
align with the axes (`Vᵀ`), stretch each axis (`Σ`), rotate into the output's frame (`U`).*

The cleanest way to see it is one direction at a time. What does `W` do to the special input
direction `v_i`?

> `W v_i = σ_i u_i`

In words: **the `i`-th special input direction `v_i` gets sent to the `i`-th output direction
`u_i`, scaled by `σ_i`.** That single equation *is* the SVD. The matrix is nothing but a list of
these (input direction → output direction, times a gain) triples. The big stretches (large
`σ_i`) are what the matrix mostly *does*; the tiny ones (small `σ_i`) it barely does at all.

> **Convince yourself (do it now).** Why must `U` and `V` be rotations and `Σ` the *only* scaling
> — why can't a matrix sneak in a stretch that isn't aligned to perpendicular axes? *Sketch:* the
> output is an ellipse (shown above); an ellipse's axes are perpendicular; perpendicular-in maps
> to perpendicular-out only by a rotation on each end; all the "size" lives in the axis lengths,
> which is exactly a diagonal `Σ`. Anything an off-axis stretch could do, the ellipse already
> showed us as a rotation-plus-axis-stretch. There is nowhere else for non-rotation, non-axis
> behavior to hide.

---

## Why *this* basis and not another

You could describe `W` in a thousand coordinate systems. Why is the SVD's basis — the `v_i` and
`u_i` — the *right* one for asking "what does the matrix do?"

Because it's the basis in which the matrix's action is **as simple as it can possibly be**: a
list of independent one-dimensional stretches. In the `v`/`u` frame, `W` doesn't mix directions
together at all — each `v_i` goes cleanly to its own `u_i`. Every other basis smears this; you'd
see a dense grid of numbers where directions interfere, and you'd never spot that underneath it's
just a handful of clean stretches.

This is the recurring move of the whole book: **find the basis where the object is honest.** The
raw weight matrix lies to you (it looks like an arbitrary grid). Its SVD tells the truth (it's a
short ranked list of "this direction, stretched this much"). When in Part III we ask the running
question — *did fine-tuning destroy the model's ability to answer a free-standing factual
question, and if so where did the change live?* — we will not stare at the raw weight change
`ΔW`. We will put it in an SVD basis and read off which directions it actually touched. The SVD is
the lens that turns "the capability is gone, somewhere in two thousand dimensions" into "the
change lives in *these* directions, of *this* rank." It is the instrument that makes the "does"
side legible.

> **Spine callback.** Chapters 1–2 read the **holds** side: `h` is a point, directions in
> activation space carry concepts. This chapter reads the **does** side: a weight matrix is a
> ranked list of direction-to-direction stretches, and the SVD is how we read that list. Holds is
> geometry of points; does is geometry of the *map*. Same math, opposite sides of the spine.

---

## The one subtle step (the buried body)

Everything above is the routine part — it's bookkeeping once you've seen the ellipse. Here is the
single subtle point of the chapter, and it is the one that comes back **load-bearing** in
Part III. Read it twice.

The list of singular values is *ranked*: `σ₁ ≥ σ₂ ≥ … ≥ σ_r > 0`, and then often a long tail of
values that are essentially zero. This invites an irresistible idea: *throw away the small ones.*
Keep the top `r` directions, drop the rest, and you get the **truncated** SVD — a rank-`r`
approximation `W_r` that captures the directions the matrix mostly acts along.

This is genuinely useful, and it is genuinely a *choice*, and the choice hides a trap:

> **Trap box — full basis vs truncated basis.** With the **full** SVD (all directions kept), the
> decomposition is *exact*: `W = UΣVᵀ` loses nothing, and lengths are perfectly preserved
> (`U`, `V` being rotations, `‖Wx‖` relationships are exactly accounted for). With a **truncated**
> SVD (top `r` kept), you have thrown information away, and now there is an "outside" — the part of
> the matrix living in the directions you dropped. **Whether something is "outside the
> subspace" is meaningless until you say which truncation you chose.** A great deal of confusion
> in this field — and one real error we had to fix in our own work — comes from quietly switching
> between "full basis" (where nothing is outside) and "truncated basis" (where the outside is the
> whole question) without announcing it.

Hold onto this. In Chapter 15 we split a fine-tuning change into "things the SVD basis sees" and
"things it doesn't," and the entire result depends on being honest about *which* basis, *which*
truncation, and therefore *what "outside" even means.* The full-vs-truncated distinction is not
a technicality. It is where one of our findings lives.

> **Margin voice.** When you see a claim about a "subspace" or "the change was orthogonal to X,"
> your first reflex should be: *orthogonal in which basis, truncated where?* That reflex will save
> you from believing — and from publishing — things that aren't true.

---

## Reading numbers off the picture: rank and energy

Two quantities we'll use constantly both fall straight out of the singular-value list, and both
have a one-line picture meaning. No new machinery — just names for things you can already see.

- **Rank** = how many singular values are *not* (essentially) zero = how many axes the output
  ellipse actually has. A rank-1 matrix flattens everything to a line (one nonzero `σ`); a
  full-rank matrix stretches in every available direction. When we later say fine-tuning's change
  is "full-rank," we mean its ellipse is fat in *every* direction — it touched everything, not a
  few special directions. That single fact is what makes it invisible to low-rank instruments.
- **Energy** = `‖W‖²` = `σ₁² + σ₂² + … + σ_r²` = the total squared stretch, the summed sizes of
  all the ellipse's axes. This is how we'll measure "how much of the change lives here vs there":
  split the singular directions into groups, add up the `σ²` in each group, and you've partitioned
  the matrix's total action by where it happens. (This is the exact move of Chapter 15.)

> **Convince yourself.** A matrix has singular values `(10, 0.1, 0.1, …, 0.1)` with ninety-nine
> small ones. Where does its *energy* live — in the one big direction or the ninety-nine small
> ones? (Mostly the big one: `10² = 100` vs `99 × 0.1² ≈ 1`.) Now a different matrix has
> `(1, 1, …, 1)`, a hundred equal ones. What's its rank, and where's its energy? *This contrast —
> energy concentrated vs energy spread across full rank — is the shape of the entire Part III
> result, previewed.*

---

## What you now own

- **Every matrix is rotate–stretch–rotate.** `W = UΣVᵀ`, no exceptions, any shape.
- **The action is a ranked list of (input direction → output direction, ×gain).** `Wv_i = σ_i u_i`.
- **The SVD basis is the honest basis** — the one where the matrix's job is a list of independent
  stretches instead of a dense grid. We read the "does" side here.
- **Full vs truncated is a choice that defines "outside,"** and that choice is where a Part III
  result lives. (The buried body — do not forget it.)
- **Rank** = number of axes the ellipse has; **energy** = `Σσ²` = total squared stretch, our way
  to say *how much of the action lives where.*

> **Spine callback (closing).** A model **holds** vectors and **does** matrix-maps. We now have a
> clean instrument for the *does* side: any map is a short ranked list of stretches, readable in
> its own honest basis. When fine-tuning rewrites what a model *does*, the change is itself a
> matrix — `ΔW` — and we will read *it* with exactly this tool. The next chapters build the rest
> of the machine (attention, learning); then we turn the SVD loose on the mystery.
