# Chapter 0 — An AI that passed every test it had failed

> *The summit, stated up front: by the end of this book you will understand how a model can
> keep everything our instruments know how to measure and lose the one thing we actually
> cared about — and you will be able to predict, from first principles, exactly when that
> will happen again.*

---

## A scan that says nothing is wrong

Imagine a patient who can no longer answer a question they used to answer cold. Ask them the
capital of a country they once named without thinking, and they shrug. You send them for a
brain scan, expecting damage — a dark patch, a missing piece. The scan comes back perfect.
Every region intact. Every connection present. The radiologist, reading only the scan, signs
off: *this is a healthy brain.*

And yet the knowledge is gone.

You would not accept the scan. You would say, correctly, that *the instrument measured the
wrong thing.* It looked at structure and concluded about ability, and structure is not
ability. The scan was not lying — it faithfully reported intact tissue. It was *blind*. It
could not see the thing that broke, because the thing that broke does not live where the scan
looks.

This book is about discovering that this exact situation is not a thought experiment. It
happens, reproducibly, inside the machine-learning models that now run much of the world — and
it happens with the very instruments the field trusts most.

> **Margin voice.** We will use the brain-scan picture once and then drop it. Analogies are
> ladders; you kick them away once you can stand. The real object is a matrix, and it is more
> beautiful than the metaphor.

---

## The smallest version of the mystery

Strip the story down to its smallest honest form. We have a model — a big trained network — and
we do to it the most ordinary thing in modern ML: we **fine-tune** it. We take a model that
already knows a great deal and we keep training it on a new task, nudging its internal numbers
to make it good at something specific.

This is the workhorse move of the entire field. Almost no one trains from nothing; everyone
starts from a model that already works and *adapts* it. The whole economy of modern AI rests on
a single assumption:

> **The working assumption.** When you adapt a pretrained model, it *keeps* what it already
> knew, and *adds* the new skill on top.

Keep, and add. It sounds obviously true. The model cost a fortune to train; surely that
investment is still in there. So we check. We run the instruments the field has built for
exactly this question — *did the model keep what it knew?* — and we get our answer.

Here is the answer we got, in one real case, stripped to the bone:

- **Instrument 1** (do the internal *features* still exist?) → **yes, intact.**
- **Instrument 2** (is the internal *geometry* — the arrangement of concepts — still there?) →
  **yes, preserved.**
- **Instrument 3** (does the model still produce the right *output distribution* — can we
  recover its old answers?) → **largely, yes — most of it is one small nudge away.**
- **The thing we actually wanted** (can it still *answer the question* it used to answer?) →
  **no. Chance. It cannot do it at all.**

Three green lights. One red. And the three green lights are not the cheap or lazy checks — they
are the sophisticated ones, the ones a careful researcher reaches for. They all agree. They are
all, in the way that matters, **wrong**.

> **Picture (the green dashboard).** Imagine a control panel with four indicator lights. Three
> glow green — *features OK*, *geometry OK*, *outputs recoverable*. The fourth, smaller, half
> hidden behind the others, glows red — *can it do the task? — NO*. The whole book is the story
> of why the panel is built so the red light hides behind the green ones, and how to rewire it.
>
> ```
>   ┌─────────────────────────────────────────────┐
>   │   FEATURES     GEOMETRY     DISTRIBUTION      │
>   │     ● green       ● green       ● green       │
>   │                                              │
>   │                         CAPABILITY  ● red  ←  │  (small, behind the rest)
>   └─────────────────────────────────────────────┘
> ```

---

## Name the pattern: holds vs does

What broke, and what didn't?

What *didn't* break: everything about what the model **holds**. Its internal representations —
the concepts it has, the way they're arranged, the answers latent in its outputs — are all
still there. If you knew how to look inside and read out *what the model represents*, you'd
conclude nothing happened.

What *did* break: what the model **does**. The actual computation — the step that turns "I have
the concept of this country" into "therefore I emit its capital" — was rewritten. The model
still *holds* the pieces. It no longer *does* the thing.

This is the one idea of the entire book. We will state it precisely many times, at higher and
higher resolution. Here is its first, informal form:

> **The spine (informal).** A model has things it **holds** and things it **does**. Fine-tuning
> can leave what it holds untouched while rewriting what it does. Our instruments mostly measure
> what it holds. So they can certify "preserved" at the exact moment the ability is gone.
>
> **The measure is not the mechanism.**

Read that last line slowly. *The measure is not the mechanism.* The number on the instrument
(the measure) is not the thing that produces behavior (the mechanism). They are different
objects. We spend most of this book making that sentence precise enough to compute with.

> **Idea box.** Picture two ledgers for a model. One lists what it *holds* — the concepts inside,
> how they're arranged, the answers latent in its outputs. The other lists what it *does* — the
> actual operations that turn an input into an answer. Our easy instruments audit the first ledger;
> the thing we care about lives in the second. Fine-tuning can balance the first ledger to the
> penny while quietly rewriting the second. That mismatch — green books, broken business — is the
> entire plot.

> **Spine callback.** Every chapter from here on is one more angle on *holds vs does*. By
> Chapter 3 you'll be able to recite it. By the last chapter you'll feel why it had to be true.

---

## The buried body: "preserved" is a trick word

Here is the single most important confusion in this entire subject, and it hides inside an
innocent-looking word.

When someone says a fine-tuned model "preserved" what it knew — **preserved at which level?**

There is no one level. A model is a stack of distinguishable things, and "preserved" can be
true at one level and false at the next:

1. Its **output distribution** (the probabilities it assigns to answers) — preserved?
2. Its **features** (the concepts encoded inside) — preserved?
3. Its **geometry** (how those concepts are arranged relative to each other) — preserved?
4. Its **computation** (the actual operation that maps input to output) — preserved?
5. Its **capability** (whether it can still *do* the task) — preserved?

These are five different questions. The tragedy — and the discovery — is that the answer can be
**yes, yes, yes, no, no** going down the list. The top of the stack is preserved. The bottom is
gone. And almost every claim you will ever read about a model "keeping its knowledge" silently
picks one level, measures *that*, and announces the verdict for *all of them*.

> **Trap box — the misread that starts every wrong conclusion.** "The features are still there,
> so the knowledge is preserved." This conflates *level 2* (features) with *level 5*
> (capability). They are not the same level, and — this is the whole point — **they can
> disagree.** Watch for this move. It is the original sin of the field, and you will catch
> professionals making it.

The word "preserved," used without a level, is not a finding. It is a category error wearing a
lab coat. One of the things this book will give you is the reflex to always ask *preserved at
which level?* — and the vocabulary to answer precisely.

---

## Convince yourself: three honest checks, three ways to be fooled

Don't take any of this on faith yet. Do the exercise the field should have done first.

Suppose someone hands you a fine-tuned model and claims *"it kept its knowledge."* List the ways
you would check. Here are three natural ones — the three an excellent researcher would actually
reach for — and, for each, the reason it can return a confident green while the model is broken.

- **Check A — "Look inside; are the concepts still represented?"** You probe the internals and
  find the concept is still decodable from the activations. *Why it can fool you:* a concept can
  be *present in the representation* and *unused by the computation*. Being able to read a fact
  off the wiring does not mean the model still uses that fact to act. (We make this precise in
  Chapter 9: **encoded is not used**.)

- **Check B — "Compare the internal geometry before and after."** You measure how similar the
  arrangement of representations is, before vs after fine-tuning, and it's high. *Why it can fool
  you:* geometry is a similarity of *what's held*, and we already said *what's held* can survive
  while *what's done* is rewritten. A high similarity score is evidence about the wrong side of
  the spine. (Chapter 7.)

- **Check C — "Can we recover the old outputs?"** You find that a tiny, cheap edit restores most
  of the model's old output probabilities. Surely the knowledge is right there. *Why it can fool
  you:* matching *outputs* is cheap talk. You can make a model's probabilities look right without
  installing the ability that produced them. (Chapter 14, where a small graft recovers most of
  the output gap and **none** of the actual task.)

Three plausible checks. Three real ways to get a green light from a broken model. None of them
is stupid; each measures something true. They are wrong in the same way the brain scan was
wrong: they measure a real thing that is *not the thing*.

> **Discovery aside — how you'd have guessed this.** If you'd wanted to *find* this phenomenon
> rather than stumble into it, here's the move: never trust a proxy you haven't tried to break.
> For each "preserved" instrument, ask "what's the cheapest way to make this read green on a
> model that actually can't do the task?" If you can construct such a model, your instrument is
> blind. We did exactly this — we *built* a model with green internals and a red capability — and
> that construction is Chapter 12. The discovery wasn't an accident of looking; it was the
> result of trying to fool our own instruments on purpose.

---

## Why this matters beyond one model

If this were a quirk of one model on one task, it would be a footnote. It isn't, for two reasons
that organize the rest of the book.

**First, it threatens the foundation of how AI is built.** "Take a pretrained model and adapt
it" is *the* dominant practice. Every adaptation makes the keep-and-add assumption. If our best
instruments can certify "kept" while the capability is gone, then a great deal of what the field
believes it has measured about preservation, transfer, and safety may be measuring the wrong
level. That is not a small claim, and we will be careful — but it is the stake.

**Second, it points at a mechanism, not just a surprise.** The reason the instruments are blind
is not bad luck. It is structural, and it follows from how learning physically writes into a
model. By the end of Part III you will see that the blindness is *forced* by the mathematics of
gradient descent — that an instrument built to find sparse or low-rank or geometric structure is
*guaranteed* to miss the kind of change fine-tuning actually makes. The surprise becomes a
theorem. (Chapters 15–17.)

That is the difference between a curiosity and an understanding. We are after the second.

---

## What you'll be able to do by the end

Concretely — this is the promise, and we will hold ourselves to it (the book's own acceptance
test):

- Take any fine-tuned model and reason, from first principles, about **what could have changed
  where**.
- For any instrument, say **which side of the spine it reads** — holds or does — and therefore
  **what it is structurally blind to**.
- **Re-derive the central result** from a single line of mathematics (`ΔW = δxᵀ`, the shape of a
  weight update — Chapter 16), not merely recall it.
- Recognize the **"preserved at which level?"** trap in the wild and answer it precisely.

You do not need to know any deep learning to start. You need calculus, comfort with vectors and
matrices as objects, and a little probability. Everything else — what a layer is, the one matrix
decomposition we lean on, attention, what gradient descent writes into a weight — we build from
scratch, and only as deeply as the mystery requires.

---

## The running example, introduced

We will not wave at "knowledge" in the abstract. Throughout the book we follow **one single,
concrete property** of a real model, all the way down the stack:

> **The running example.** *Can the model answer a free-standing factual question?* — the kind of
> general-knowledge question you'd answer from memory, with no document in front of you.

We will track this one property through every level:

- through the **output distribution** — and find it *recoverable* (a small graft brings most of
  it back),
- through the **features and geometry** — and find them *preserved* (the concepts and their
  arrangement look intact),
- through the **weights** — and find that *this is where the change actually lives*,
- to the **behavior** — and find it *gone* (the model answers at chance, ~25% on four-way
  questions where it once scored ~53%).

One property. Four instruments. Four verdicts. By following a single thread instead of three
disconnected results, the whole argument becomes *one story you can hold in your head* — and that
is the only kind of argument worth building a book around.

> **Spine callback (closing).** Features intact, geometry intact, outputs recoverable — *holds*,
> all green. Capability at chance — *does*, red. Same model, same moment. The measure is not the
> mechanism. Now we go build the tools to see why.

---

### Where we're headed (the shape of the book)

- **Part I — the substrate.** What the machine actually is: a layer, a direction, the one matrix
  tool (SVD), attention, and what learning physically writes into a weight. Taught minimally —
  only what the mystery needs.
- **Part II — the instruments.** Turn "holds" and "does" into real measurements: features,
  geometry, distribution, computation, capability — and the fault line between *encoded* and
  *used*.
- **Part III — the research.** Watch holds and does come apart, three times, in real data — then
  prove the blindness is forced by the math.
- **Part IV — reflection.** Own the vocabulary, find a second witness in a different system,
  map the edge of what we know, and extract the one transferable lesson: *if you want to know
  what a model can do, make it do the thing.*

> **The buried body of this chapter** (every chapter names its hardest point): the slippery word
> is **"preserved."** Until you reflexively ask *preserved at which level?*, every result in this
> book will sound like a paradox. After you do, they will sound like consequences.
