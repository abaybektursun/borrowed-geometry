# Chapter 1 — A layer is a vector it makes

> *Chapter 0 promised a model that **holds** something while losing what it **does**. Before we can
> measure either side, we need to know what a model physically is. We build it from the smallest
> part — a single layer — and we find that a layer's whole output is one thing: a vector. That
> vector is the "holds" side of the spine, and the rest of Part I is about reading it.*

---

## What is the model holding, between input and output?

A model takes something in (a word, an image) and produces something out (a next word, an answer).
Between those two moments, *something* exists inside the machine. What is it? Not the input
anymore — that's been transformed. Not the output yet — that hasn't been produced. There is an
**intermediate state**, and the entire question of "what did the model preserve?" is a question
about that intermediate state.

So our first job is concrete: pin down exactly what that intermediate thing *is*. The answer is
almost embarrassingly simple, and getting it crisp now saves us from confusion for the rest of the
book.

> **The question this chapter earns.** When the model is halfway through thinking, what kind of
> object is the "thought"? A number? A list? A picture? We need to name it before we can measure
> whether it survived fine-tuning.

---

## The smallest concrete case: one layer

A model is built out of **layers**, stacked. So understand one layer and you understand the unit.
A single layer does exactly two things, in order:

1. **A linear step:** multiply the incoming vector `x` by a weight matrix `W` and add a bias `b`,
   giving `Wx + b`.
2. **A nonlinear step:** apply a simple function `φ` (applied entry by entry) to the result.

Put together, the layer's output is

> `h = φ(Wx + b)`.

That `h` is the whole output of the layer. It is the intermediate state we were chasing — the
thing the model is "holding" after this layer has done its work. The next layer takes *this* `h`
as *its* input `x`, and the process repeats up the stack.

Let's read the formula slowly, because every symbol returns later:

- **`x`** — the input vector to this layer (the previous layer's `h`).
- **`W`** — the **weights**: the learned numbers, the part fine-tuning edits. This is the "does"
  side in miniature — `W` is the *operation*. (We dissect `W` with the SVD in Chapter 3.)
- **`b`** — the bias, a constant offset. Minor; we'll mostly ignore it.
- **`φ`** — a fixed, simple nonlinearity (e.g. "keep positives, zero out negatives"). It's what
  lets stacked layers do more than one big matrix multiply. Not learned, not interesting on its
  own.
- **`h`** — the output, the **activation**. This is the "holds" side: the model's state at this
  point.

> **Idea box.** A layer is a recipe: *take the current state, mix it with the learned weights
> (`Wx + b`), then bend it a little (`φ`)*. The weights are the part that learned something; the
> activation `h` is the result of applying what was learned to this particular input. Weights are
> the cook; the activation is this dish.

---

## The thing it makes is a vector

Here is the answer to the chapter's question, and it deserves its own line:

> **The activation `h` is a vector** — an ordered list of numbers, a point in a high-dimensional
> space.

Not a single number. A *list* of them — often thousands long. Each layer of a real model makes a
vector with, say, a couple of thousand entries. So the model's "thought" at any point is a point
floating in a 2000-dimensional space.

```
   input          layer 1            layer 2            ...
   x  ──►  h₁ = φ(W₁x + b₁)  ──►  h₂ = φ(W₂h₁ + b₂)  ──►  ...
           (a vector)              (a vector)
           a point in ℝ²⁰⁰⁰        another point in ℝ²⁰⁰⁰
```

Each arrow is a layer; each box is a vector; the model is a trajectory of points, one per layer,
marching from input to output. *That trajectory of vectors is the model thinking.*

> **Convince yourself.** Why must `h` be a vector and not a single number? *Sketch:* a single
> number can only place the model's state on a line — it could rank inputs as "more" or "less" of
> one thing, and nothing else. But a layer must carry forward *many* distinct aspects of the input
> at once (is it a question? about geography? formal tone? plural?) for later layers to use. Many
> independent aspects need many independent coordinates. One number cannot hold "geography **and**
> formal **and** plural"; a vector can devote a different direction to each. (That last clause —
> "a different direction to each" — is the seed of Chapter 2.)

> **Margin voice.** People say "neuron" and picture a little biological cell. Drop that. A "neuron"
> here is just *one entry of the vector `h`* — one coordinate. The interesting object is never a
> single coordinate; it's the whole vector, and (Chapter 2) the directions through it. Don't get
> attached to individual coordinates.

---

## The buried body: which space, and is it the same space after fine-tuning?

The subtle point — small here, load-bearing later — is that `h` is a point *in a space*, and the
space is defined by a basis (the coordinate axes). When we later compare a model "before" and
"after" fine-tuning and ask "is the activation preserved?", we are comparing **two points** that
may live in **two spaces** whose axes don't line up.

> **Buried body.** "The activation is the same" is only meaningful once you say *in what frame*.
> Fine-tuning can rotate the whole space (relabel the axes) while leaving the *arrangement* of
> points intact — the geometry is preserved even though every individual coordinate changed. This
> is why, in Part II, we measure preservation with tools that ignore the choice of axes (similarity
> of arrangements, not equality of coordinates). The "holds" side is best read up to a rotation.
> Remember this when Chapter 7 measures geometry and Chapter 11 finds the vision tower preserved
> "up to a translation of the frame."

---

## Why a layer is the whole story in miniature

Notice that one layer already contains both sides of the spine:

- the **activation `h`** — what the layer *holds* (a vector, a point, a representation),
- the **weights `W`** — what the layer *does* (an operation, a map from one vector to the next).

The entire book is the study of these two objects and how they move under fine-tuning. Part I,
Chapter 2 develops the geometry of the *held* vector (directions and what they mean). Chapter 3
develops the geometry of the *operation* `W` (the SVD). Everything downstream is built from these
two.

> **Spine callback.** A layer **holds** a vector (`h`) and **does** a map (`W`). The held vector is
> what storage-reading instruments (probes, geometry) will inspect; the map is what fine-tuning
> rewrites and what causal instruments will test. The measure (reading `h`) is not the mechanism
> (the map `W`) — already, in a single layer, the two are different objects. The rest of the book
> is just this distinction at full scale.

> **Spine callback (closing).** You now know what the model is holding between input and output: a
> vector, a point in a high-dimensional space, made fresh by each layer. Next chapter: what a
> *direction* in that space can mean — because that is how a vector comes to "hold" a concept at
> all.
