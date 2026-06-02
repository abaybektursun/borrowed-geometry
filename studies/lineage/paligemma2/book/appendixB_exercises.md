# Appendix B — Exercises

> *Knuth-style difficulty in brackets: **[1]** immediate · **[2]** a few minutes · **[3]** real thought
> · **[4]** a small project · **[5]** open/research. Following MacKay: these are here to **teach**, not to
> test. Several extend the running example. Solutions to odd-numbered are sketched at the end; the rest
> are for you.*

---

## Part I — the substrate

**B.1 [1]** A layer makes `h = φ(Wx+b)`. Which symbol is the **holds** side and which is the **does**
side? Which one does fine-tuning edit?

**B.2 [2]** Show that if `d` is a unit vector, `⟨h, d⟩` is exactly the length of `h`'s projection onto
`d`. Then: if `h ⟂ d`, what is `⟨h, d⟩`, and what does it say about concept `d` in `h`?

**B.3 [2]** A 2×2 matrix has SVD with `σ₁ = 3`, `σ₂ = 0`. Describe what it does to the unit circle. What
is its rank? Where does its energy live?

**B.4 [3]** (Returns in Ch 15.) Matrix P has singular values `(10, 0.1, …, 0.1)` (99 small);
matrix Q has `(1, 1, …, 1)` (100 ones). For each: rank, energy, and whether a "keep the top-3 directions"
summary captures it well. Which one is the shape of fine-tuning's `ΔW`?

**B.5 [2]** Attention is `out = Σⱼ softmax(q·kⱼ)vⱼ`. If one key matches the query far more than the
rest, what is `out`? If all keys match equally? Name each regime in one phrase.

**B.6 [3]** (The key exercise of Part I.) Given `ΔW = δxᵀ`, compute `ΔW v` for arbitrary `v`. Then take
`v ⟂ x`. What is `ΔW v`? Conclude why the **read** side of fine-tuning is in-span — and state carefully
why this says *nothing* about the **write** side.

**B.7 [4]** Argue that `ΔW = Σ_t δ_t x_tᵀ`, a sum of many diverse outer products, is generically
full-rank. (Hint: rank of a sum of rank-1 matrices.) Connect to B.4's matrix Q.

---

## Part II — the instruments

**B.8 [1]** Sort the five instruments (SAE/probe, CKA, KL, causal patch, behavioral eval) into "above the
fault line" (holds) and "below" (does).

**B.9 [2]** Distinguish, with a one-sentence test each, **encoded** and **used**. Which operation tests
which — reading or breaking?

**B.10 [3]** A probe recovers property `p` from `h` at 95%. You ablate `p`'s carrier and behavior doesn't
change. Is `p` encoded? used? Which number would a "preservation" study report, and what would it wrongly
conclude?

**B.11 [3]** (Running example.) Write "the fine-tuned model preserved its ability to answer free-standing
factual questions" with (a) a level subscript and (b) a holds/does label, and name the instrument that
settles it.

**B.12 [4]** Design a *minimal* experiment that would make a holds-side instrument read green on a model
that genuinely cannot do a task. (This is the "fool your own instrument" move of Ch 0 — and the recipe
for finding a green dashboard.)

---

## Part III — the research

**B.13 [2]** Same fine-tune: vision `S_A ≈ 0.93`, language `S_B ≈ 0.16`. Why is this a *real finding* and
not an apples-to-oranges artifact? (Hint: Ch 4.)

**B.14 [3]** Explain how "no new features" (emergent ≈ 0) and "full-rank `ΔW`" are *both* true without
contradiction. Use the ingredients/recipe/dish frame, and tie each to a side of the fault line.

**B.15 [3]** A graft closes 58% of the KL gap and installs 0% of the task. Why are outputs *cheap* to
match and capability *dear*? (Connect to the rank of the output-fix vs the rank of the re-wiring.)

**B.16 [4]** (The discovery.) A component of `ΔW` holds 0.5% of the energy. Without a null, is it
negligible? Build the dimension-counting null for the diagonal of an `r×r` matrix and show why 0.5% can be
18× chance. State the triple dissociation it reveals.

**B.17 [3]** Out-of-span is *causally necessary* for the vision install (in-span recon recovers 0/300),
yet a random `ΔW` of equal norm also has an out-of-span part. Reconcile "necessary" with "not privileged."

**B.18 [5]** (Open.) Propose an experiment to test the conjecture **fault-width ≈ routing component**
(Ch 11/18, *ours, untested*). What would confirm it; what would refute it?

---

## Part IV — reflection

**B.19 [2]** For each cautionary tale (green dashboard, 58%/0% graft, energy-dominant-inert routing,
retracted number, over-cited paper), name the Chapter-21 rule that catches it.

**B.20 [3]** Classify three claims from Part III as **ours** / **consistent-with** / **predicted-by**,
and justify each tag. (E.g. "no new features"; the second witness; the fault-width metric.)

**B.21 [4]** Take a "preservation" claim from a recent paper you trust. Apply Rules 1–7. Which survive?
Which would you re-run before believing?

---

## Sketched solutions (odd)

- **B.1** `h` holds; `W` does; fine-tuning edits `W`.
- **B.3** Flattens the circle to a line segment of half-length 3; rank 1; all energy in the one direction.
- **B.5** One dominant key → near-hard lookup, `out ≈` that value; all equal → uniform blend, `out` =
  average (no retrieval).
- **B.7** A sum of `k` generic rank-1 matrices has rank up to `k`; thousands of diverse steps ⇒ rank ≈
  full dimension; same shape as Q.
- **B.9** Encoded: a simple probe recovers it (read). Used: ablating it changes behavior (break).
- **B.11** "preserved_at(capability)? [does — behavioral eval]" vs "preserved_at(features) [holds — SAE]";
  settled by behavioral eval (and a swap for locus).
- **B.13** The towers are the *same kind of machine* (attention + residual), measured the same way, so the
  gap is about what fine-tuning *did*, not what the towers *are*.
- **B.15** Output-fix is low-rank (a shadow); the re-wiring is full-rank — a rank-8 patch has enough DOF
  for the shadow, nowhere near enough for the recipe.
- **B.17** Necessary: removing it loses the install. Not privileged: presence of an out-of-span part is
  generic (random ΔW has one too) — necessity ≠ being special/structured.
- **B.19** green dashboard → R1; graft → R1; routing read → R3; retracted number → R4; over-cited → R6.
- **B.21** Open — the point is the habit, not a key.
