# Appendix C — Reproduce it

> *A claim you can't reproduce is a story. This appendix says how each result is regenerated. The
> principle (Chapter 21, Rule 4): every figure and number traces to a **committed computation**, not to
> this book's prose.*

---

## The principle

- **No number is authored here.** Every quantity in the chapters is *recomputed* from committed metrics
  and cited to its source (Appendix D). This book is a *reader* of those sources, never their authority.
  If a chapter and a committed metric ever disagree, the committed metric wins and the chapter is wrong.
- **Figures are weight-free where possible.** The master figures (the stack + fault line, the green
  dashboard, the asymmetry, the gain/routing/out-of-span split, the outer-product cartoon) are drawn from
  the committed result JSONs — not re-derived from model weights at render time — so a figure cannot
  silently drift from the result it depicts.
- **Pre-registrations are frozen by commit.** Discovery-grade results (e.g. the Ch 15 split) cite the
  exact frozen commit of their pre-registration (`w12-gain-routing-prereg` @ `0f4d81b`), so the
  *interpretation* is auditable as pre-data.

---

## Compute

- **Where it runs.** Heavy compute runs on ephemeral GPU jobs via the project's AWS `pg` launcher
  (self-terminating instances; weights staged from object storage; zero idle cost). CPU-only analyses
  (most figure regeneration, the weight-space nulls) run on standard CPU instances. (Modal infrastructure
  exists in the repo history but is not the current default.)
- **What's needed.** The public model stages (base language model; the vision-language assembly's pt and
  mix stages), the committed result JSONs per workstream, and the analysis scripts. No private data is
  required to regenerate the figures from the committed JSONs.

---

## Regenerating a result (the shape of it)

1. **Baselines first.** Any comparison recomputes its baselines from the canonical script and records the
   commit SHA *before* comparing (the project's baseline-discipline rule). Never quote a baseline from
   prose — regenerate it.
2. **Run the workstream's committed analysis** against the named model stage (Appendix D lists which
   stage each number uses — the "before/after" endpoints matter, Ch 10's buried body).
3. **Render figures from the emitted JSON**, not from a live model pass.
4. **Diff against the committed metric.** If your number differs, your environment or endpoint is wrong —
   fix that before trusting the new number.

> **Honesty note.** The vision-side *mechanism* (Ch 20, open problem 1) is not "reproducible" because it
> is not yet *identified* — there is a phenomenon to re-measure (`S_A ≈ 0.93`, the connector re-basis) but
> no mechanistic account to re-run. Reproducing the phenomenon is not the same as explaining it; this
> appendix delivers the first, and Chapter 20 is honest that the second is missing.
