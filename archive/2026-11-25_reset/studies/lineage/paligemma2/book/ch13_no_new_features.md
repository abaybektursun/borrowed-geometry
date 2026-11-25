# Chapter 13 — No new features, full-rank rewrite

> *The summit (Ch 12) showed that capability can vanish while features and geometry stay green. The
> obvious next question is: then **where** is the change? It must be *somewhere* — the model behaves
> differently. This chapter pins down the shape of the change with two diff measurements that sound
> contradictory and aren't: fine-tuning adds **no new features**, yet it touches **every direction**
> (full-rank). Resolving that apparent paradox is the chapter — and it's exactly what Chapter 5's
> `ΔW = δxᵀ` predicted.*

---

## If the features are intact, what learned anything?

Chapter 12 left us with a genuine puzzle. The fine-tuned model does something new (it's a
vision-language model now; it also forgot how to answer free-standing questions). So *something* was
learned and *something* changed. But the holds-side instruments said the features are intact and the
geometry is preserved. If the vocabulary of concepts (Chapter 6) didn't change, what did?

> **The question this chapter earns.** Learning happened, yet "no new features" — how can both be
> true? Either the feature instrument is missing the change, or "new learning" doesn't mean "new
> features." (Spoiler: the second, and the first follows from it.)

---

## Measurement 1: no new features (emergent fraction = 0)

Run the feature instrument as a diff (Chapter 6, Chapter 10): build the dictionary of feature
directions before and after, and ask — *did fine-tuning create any feature that wasn't there before?*
A genuinely new concept-direction, absent in the base, present in the fine-tuned model, would be an
**emergent feature.**

The measured emergent fraction is **essentially zero** (W4; corroborated by W9's sealed-half
diff-SAE). The fine-tune introduced **no new feature directions.** Every concept-direction the
fine-tuned model uses was already in the base model's vocabulary. Nothing was *added* to the
dictionary.

> **Numbers, sourced.** Emergent fraction ≈ 0 is the W4/W9 result (conceptual note §7 / App. D,
> committed metrics). It is a holds-side (vocabulary) measurement.

This is exactly what Chapter 5 told us to expect. The weight edit `ΔW = δxᵀ` reads only along the
model's *existing* activations `x` (the buried body of Chapter 5). On the read side it cannot
manufacture a new input feature — so the feature instrument, which reads input-side vocabulary, *must*
find "no new features." The instrument isn't broken; there genuinely is nothing new *in the
vocabulary* to find.

---

## Measurement 2: full-rank (every direction touched)

Now diff the *weights* directly and put `ΔW` under the SVD (Chapter 3). Ask: *how many directions did
the change touch?* — its rank, or more honestly its **effective rank** (how many singular directions
carry non-negligible stretch).

The answer: `ΔW` is **full-rank**, uniformly, across layers (W1) — effective rank ~1440, essentially
the full dimension. The change is **fat in every direction**, not concentrated in a few. It is the
"hundred equal singular values" matrix from Chapter 3's convince-yourself, not the "one big one."

> **Numbers, sourced.** Uniform full-rank `ΔW` (eff-rank ~1440) is the W1 result (note §7 / App. D).
> It is a does-side (weight-change) measurement.

Again, exactly Chapter 5's prediction: `ΔW = Σ_t δ_t x_tᵀ` is a sum of *thousands* of diverse rank-1
outer products, and a sum of many diverse rank-1 matrices is full-rank (Chapter 16 makes this a
theorem). The change *had* to be full-rank, by the form of the gradient.

```
   singular values of ΔW (Ch 3): where the change's "energy" lives

   LOW-RANK change (what instruments expect)   FULL-RANK change (what we found)
   σ                                            σ
   █                                            █ █ █ █ █ █ █ █ █ █ █ █ █ █ █
   █ █                                          █ █ █ █ █ █ █ █ █ █ █ █ █ █ █
   █ █ ▁ ▁ ▁ ▁ ▁ ▁ ▁ ▁ ▁ ▁ ▁ ▁ ▁                █ █ █ █ █ █ █ █ █ █ █ █ █ █ █
   ───────────────────────────────► dir         ───────────────────────────────► dir
   "a few special directions"                   "every direction, eff-rank ~1440"
   → a top-k summary captures it                 → a top-k summary throws it away
```

---

## Resolving the "paradox": ingredients, recipe, dish

So: no new features, yet every direction touched. These sound contradictory only if you think "new
learning = new features." They're not contradictory at all. Here is the analogy that makes it click —
and it's a real structural claim, not just a metaphor.

> **Idea box — ingredients, recipe, dish.**
> - **Ingredients** = the **features** (the concept-directions, the vocabulary). Fine-tuning added no
>   new ingredients — same pantry (emergent = 0, read side in-span).
> - **Recipe** = the **couplings** (which feature feeds into which, the routing — Chapter 4). This is
>   what changed: the *same* ingredients combined a *new* way. And recombining how thousands of
>   ingredients interact touches *every* ingredient a little — hence full-rank.
> - **Dish** = the **behavior**. A new dish (vision-language ability; lost text-QA) from old
>   ingredients in a new recipe.
>
> "No new features ≠ no new learning." The learning is in the **recipe**, not the **ingredients.**

This single reframe dissolves the paradox and explains the green dashboard at the same time. The
feature instrument reads the *ingredients* (intact — green). The capability instrument tastes the
*dish* (different — red). They disagree because they're reading different layers of the cooking: the
ingredients didn't change, the recipe did, so the dish is new while the pantry looks untouched.

> **Convince yourself.** Why does "recombining how existing features interact" produce a *full-rank*
> change rather than a low-rank one? *(Because re-wiring the couplings among many directions adjusts
> the map between essentially all of them — every direction's input→output pairing shifts a little.
> That's energy spread across full rank, Chapter 3's `(1,1,…,1)` matrix — not a few big edits.)*

---

## The buried body: full-rank is *why* the instruments were blind

> **Buried body.** The two measurements aren't just compatible — together they *explain the green
> dashboard mechanically.* "No new features" is why the feature instrument reads green (nothing new in
> the vocabulary it scans). "Full-rank" is why the *other* holds-side instruments are blind too: a
> full-rank change has **no few special directions** to find, so any instrument built to spot
> concentrated, sparse, or low-rank structure reports "nothing notable." The change isn't hidden in a
> corner the instruments forgot to check; it's *smeared across the whole space*, which is the one shape
> those instruments structurally cannot represent. (Chapter 17 makes this the meta-thesis; Chapter 16
> makes it a theorem.)

So the green dashboard is not a coincidence of which instruments we happened to run. Given a change
that is *featureless* (no new directions) and *full-rank* (no concentrated directions), the holds-side
instruments were **guaranteed** to miss it. The diff didn't get lucky; it revealed the precise shape
that defeats the standard toolkit.

> **Trap box.** "The change is full-rank and adds no new features, so it must be small / unimportant."
> Backwards. Full-rank + no-new-features is the signature of a change that **rewrote the computation**
> (the recipe) while leaving the representation (the ingredients) intact — which is the *most*
> consequential kind of change for capability, and the *least* visible to the instruments. Invisible
> to the dashboard is not the same as small. It's the opposite: it's the change big enough to kill the
> capability while sliding under every storage-reading instrument.

---

## Where this leaves us

We now know the *shape* of the change: featureless and full-rank — a re-wiring of the recipe, not a
restocking of the pantry. Two questions remain, and they're the next two chapters:

- **Ch 14:** If the outputs are nearly recoverable (Chapter 12's third green light), can we just match
  the distribution and get the capability back? *(No — matching outputs is cheap talk; capability
  lives in a specific subspace, not in the output match.)*
- **Ch 15:** Within this full-rank change, can we separate the part that's mere rescaling (gain) from
  the part that's genuine re-wiring (routing), and find which carries the forgetting? *(Yes — and the
  answer needs a null the prior literature omitted.)*

> **Spine callback.** Holds = ingredients (features) — unchanged. Does = recipe (couplings) — rewritten,
> full-rank. The measure reads the pantry; the mechanism is in the recipe. The two diffs of this
> chapter are the spine, measured: same ingredients, new recipe, new dish — and the instruments that
> count ingredients were always going to call it "preserved."

> **Spine callback (closing).** No new features, full-rank: the change is a re-wiring, not a
> restocking, and that shape is exactly what blinds the dashboard. Next we test the most seductive
> escape hatch — "but we can recover the outputs, so surely the knowledge is right there" — and watch
> it fail.
