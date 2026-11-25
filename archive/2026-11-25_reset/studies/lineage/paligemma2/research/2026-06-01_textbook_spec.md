# Textbook Writing Spec — *The Measure Is Not the Mechanism*

### *What fine-tuning does to a pretrained model — and why our instruments miss it*

**Status:** authoring spec (blueprint for the book, not the book). Working title provisional.
**Source of truth for content:** `research/2026-05-31_conceptual_lessons.md` (the thesis in compressed form)
+ each workstream's result doc. The book *expands* the conceptual note into a teachable arc; it
introduces **no claim** the note cannot trace.
**Genre:** an undergraduate-accessible monograph that teaches the foundations *and then* the research,
in the tradition of books that are loved, not just assigned (Strang, Axler, Sipser, Feynman, SICP,
MacKay, Needham, Petzold).

---

## 0. How to use this spec

This is the contract every chapter must satisfy. §4 (the ten laws) and §10 (acceptance criteria) are
**checkable** — a draft chapter is not done until it passes them. §6 (the table of contents) is the
build order. Write the vertical slice in §12 first; do not draft breadth-first.

---

## 1. The book in one sentence

> **When you fine-tune a pretrained model, the standard instruments that certify "what it preserved"
> can read green at the exact moment its capability is gone — because fine-tuning rewrites the
> *computation* while leaving the *representation* those instruments read from in place.**

- **The promise to the reader.** By the end you will be able to take any fine-tuned model and reason —
  from first principles — about *what could have changed where*, *which instrument would see it*, and
  *which would lie to you*. You will be able to re-derive the central result, not just recall it.
- **The summit** (stated in Chapter 0, climbed in Part III): *preserved representations, lost
  capability, in one model at one moment* — and the mechanism (a full-rank rewrite that sparse/low-rank
  instruments are structurally blind to).
- **The spine** (§3): one invariant, revisited at higher resolution every part.

## 2. Audience & prerequisites

- **Reader:** a strong second/third-year undergrad in CS/math/physics, or a working ML engineer who
  was never shown the foundations cleanly. Curious, willing to do exercises, *not* assumed to know
  deep learning.
- **Assumed:** calculus (derivatives, chain rule), comfort with vectors and matrices as objects,
  basic probability (a distribution, expectation). Programming maturity, no specific framework.
- **Taught from scratch (do not assume):** what a neural-net layer *is*, the SVD, attention,
  gradient descent as it acts on a weight matrix, features/SAEs, probing vs. causal intervention,
  representation vs. computation. Each is taught **only as deeply as the research needs** (Law 9).
- **The bargain:** we teach less, deeper. A reader who finishes owns a small, load-bearing toolkit
  cold, not a survey they half-remember.

## 3. The spine and the running example

**The central invariant (the one idea):**

> **A model has things it *holds* (representation: read off activations) and things it *does*
> (function: computed by weights). They can move independently. The measure is not the mechanism.**

Every chapter is one more angle on this. The reader should be able to recite it by Chapter 3 and feel
its full weight by the final chapter. Return to it in a **spiral**: Part I builds the two sides as
math; Part II turns them into instruments; Part III shows them dissociate three times in real data;
Part IV nuances the vocabulary and states what we still don't know.

**The running example (one property, carried end-to-end):**

> *"Can the model answer a free-standing factual question?"* (operationalized as MMLU-style text-QA.)

We follow this **single property** through every layer of the stack:
- through the **output distribution** (it's still recoverable — a small graft restores 58% of it),
- through **features/geometry** (the directions and arrangement look preserved),
- through the **weights** (where the change actually lives),
- to the **behavior** (it's gone — chance accuracy).

One property, four instruments, four verdicts. The three-instruments-agree-but-the-model-can't-do-it
argument becomes **one story**, not three disconnected results. (This is the book's K&R `hello, world`
/ Strang's small matrix — it recurs in nearly every chapter.)

## 4. The ten laws (operationalized — each has a pass/fail test)

These are the cult-textbook principles turned into authoring constraints. A chapter that violates one
is not done.

1. **Earn every definition.** No definition appears before the problem it solves. *Test:* delete the
   definition's first sentence; the preceding paragraph must already make the reader want it.
2. **Concrete before general; one spine example per chapter.** *Test:* the general statement is
   preceded by at least one fully worked instance, and the chapter touches the §3 running example.
3. **Proof-idea before proof (the two-layer move).** Every formal result is preceded by a plain-language
   "what's going on." *Test:* a reader can state the idea after the idea-box, before reading the math.
   (Mirror the conceptual note's *first-principles line + nuance*.)
4. **One invariant, revisited.** Every chapter explicitly connects back to the §3 spine. *Test:* the
   chapter contains a one-line "how this is the spine again" callback.
5. **A picture carries the load.** Every chapter has ≥1 diagram that encodes the relationship the
   symbols hide. *Test:* the chapter's claim survives if the reader sees only the figure + caption.
6. **A narrator with taste.** The author has opinions and says them ("this is the surprising part,"
   "this trick is a swindle"). *Test:* a stranger could recognize the voice across two random pages.
7. **Flag where the bodies are buried.** Each chapter names its single hardest/most-confused point and
   its routine parts. *Test:* one explicit "this is the subtle step; the rest is bookkeeping" beat.
8. **A tower, no magic.** Nothing is invoked before it is built. *Test:* every symbol/idea used traces
   back to an earlier earned definition or a stated prerequisite; no forward references for
   comprehension.
9. **Ruthless compression.** Every example earns its place; cut anything the argument survives without.
   *Test:* remove any worked example — if the chapter's understanding is unharmed, it stays cut.
10. **Show the discovery.** Reconstruct *how you'd find it*, not just the polished result. *Test:* the
    chapter contains at least one "here's how you'd have guessed this" passage; the reader should feel
    they could have invented the result.

## 5. Architecture

**The chapter shape (the spiral, one turn per chapter):**

> hook a question → smallest concrete case → name the pattern → the one big idea (tie to spine) →
> formalize → stress-test (where it breaks / the buried body) → zoom out to the payoff → revisit the
> spine, richer.

**Per-section template (the page-level rhythm):**
`motivating question` → `worked instance` → `idea box (plain language)` → `formal statement` →
`picture` → `convince-yourself prompt` → `callback to spine`.

The reader is **doing** something at every turn — a worked case, a "convince yourself," an exercise.
Understanding is built by the reader's own moves, engineered by the author (Law 10 + Polya).

## 6. Table of contents (the build order)

Each entry lists: **hook**, **spine-beat**, **picture**, **buried body**, **convince-yourself**. Parts
escalate resolution on the spine (spiral). Foundations (Part I–II) are taught *only* to the depth Part
III needs.

### Part 0 — The mystery (motivate the entire book; summit stated up front)
- **Ch 0. An AI that passed every test it had failed.** *Hook:* a brain scan shows every neuron intact
  while the patient can't answer a question they used to know — and that is literally what we found.
  *Spine-beat:* introduce "holds vs does" informally. *Picture:* the green dashboard with one red light
  hidden behind it. *Buried body:* "preserved" is ambiguous — preserved *at which level?* *Convince:*
  list three ways you'd check "did it keep its knowledge?" — we'll show each can lie.

### Part I — Foundations: the substrate (teach the machine, minimally)
- **Ch 1. A layer is a vector it makes.** `h = φ(Wx+b)`; activations as points in space. *Hook:* what is
  the model actually *holding* between input and output? *Spine:* this `h` is the "holds" side. *Picture:*
  input → vector → next vector. *Convince:* why is `h` a vector and not a number?
- **Ch 2. Directions mean things.** Vectors, dot products, span, projection — the geometry of
  representation. *Hook:* if `h` is a point, what could a *direction* in that space stand for? *Picture:*
  a concept as an arrow; projection as "how much of it is present." *Buried body:* a direction is only
  meaningful relative to a basis.
- **Ch 3. The one tool: SVD.** `W = UΣVᵀ` as rotate–scale–rotate; the natural basis for *what a weight
  matrix does*. *Hook:* every weight matrix is secretly three simple steps. *Spine:* SVD is how we will
  read the "does" side. *Picture:* the unit circle → ellipse. *Buried body:* full vs truncated basis
  (this returns, load-bearing, in Ch 14). *Convince:* why are `U`, `V` rotations and `Σ` the only
  scaling? (This is the book's Strang four-subspaces / Axler-operator anchor — revisit relentlessly.)
- **Ch 4. Transformers in one idea.** Attention as **content-addressable lookup**
  (`out = Σⱼ softmax(q·kⱼ)vⱼ`); the residual stream; why a vision encoder and an LM are the same
  machine. *Hook:* "retrieval by resemblance" — you already know this from looking something up by how
  it *feels*. *Picture:* keys on a shelf, a query that lights up the closest. *Compression note:* teach
  only attention + residual; skip everything Part III doesn't use.
- **Ch 5. Learning is editing weights.** Gradient descent; the outer-product update
  `ΔW = −η Σ δxᵀ`; what training literally writes into `W`. *Hook:* where does new ability physically
  go? *Spine:* fine-tuning edits the "does" side. *Buried body:* the update is *built from* existing
  activations `x` — remember this; it explains almost everything in Part III. *Convince:* given
  `ΔW = δxᵀ`, why must the read side be in-span?

### Part II — Foundations: the instruments (turn the two sides into measurements)
- **Ch 6. Features.** Directions in activation space; SAEs (`h ≈ Σ aᵢdᵢ`); superposition; the Linear
  Representation Hypothesis. *Buried body:* a feature is *not* the activation `h`; it's a direction `h`
  is built from (the misread the whole field makes).
- **Ch 7. Geometry & distribution.** Similarity (CKA / mutual-kNN) and output probabilities (softmax,
  KL). What each instrument can and cannot see. *Spine:* both read the "holds" side.
- **Ch 8. Computation & capability.** Circuits/patching (the "does"); behavioral task eval (what it can
  DO). *Spine:* both read the function side.
- **Ch 9. Encoded vs used — the fault line, made rigorous.** `encoded` (a simple readout recovers it)
  vs `used` (ablating it changes behavior). The spine becomes a definition. *Picture:* the five-layer
  stack with the fault line drawn through it and every instrument labeled by which side it reads.
  *Buried body:* decodable ⊄ used; the only honest test of "used" is causal.

### Part III — The research (the spiral at full resolution: the dissociation, three times)
- **Ch 10. The experiment.** SigLIP + Gemma 2 → PaliGemma 2; before/after diffing; blind analysis and
  why it matters. *Hook:* a model whose every stage is public — so we can actually diff it.
- **Ch 11. The asymmetry.** Vision preserved/translated (S_A≈0.93), language rewritten (S_B≈0.16) —
  same fine-tune, opposite fates. *Spine:* the "holds" side can survive while the "does" side is rebuilt.
- **Ch 12. Preserved-but-lost (the green dashboard).** W11-A: features intact, geometry intact, yet
  text-QA at chance (25% vs 53%), localized to the *weights*. *This is the summit;* the running example
  pays off here.
- **Ch 13. No new features, full-rank rewrite.** W4/W9 (emergent = 0) + W1 (full-rank, every layer).
  "No new features ≠ no new learning" — the recipe analogy (ingredients vs recipe vs dish).
- **Ch 14. The distribution is not the capability.** GraftLM: 58% of the KL gap closed, 0% of the task
  installed; capability lives in a privileged ΔW subspace (random subspaces fail). *Buried body:*
  matching outputs is *cheap talk*.
- **Ch 15. What "re-weighting" actually is.** W12: the gain/routing/out-of-span split, the
  **dimension-counting null**, and the triple dissociation **enrichment ≠ energy ≠ function** (gain is
  18× anomalous yet non-functional; routing carries forgetting; out-of-span carries the install).
  *Show the discovery:* why the null is what three prior papers were missing.
- **Ch 16. Why gradient descent produces this shape.** The outer-product derivation: in-span (read
  side), full-rank, routing, subspace-necessity — all from `ΔW = δxᵀ`. *Payoff:* the empirical findings
  fall out of one line of math (lazy-in-features, rich-in-coupling).
- **Ch 17. Instrument-blindness (the synthesis).** Why coarse/sparse/low-rank instruments are
  *structurally* blind to a full-rank rewrite; the instrument-free spine (weights → behavior). The
  meta-thesis, now fully earned.

### Part IV — Reflection (own the vocabulary, the limits, the method)
- **Ch 18. The vocabulary, nuanced.** Term-by-term (features, capability, geometry, computation,
  substrate, install, representation, encoded, content-addressable retrieval) — each as *field's usage /
  what we found / first principles*. (This is the conceptual note, taught.)
- **Ch 19. A second witness.** The borrowed-geometry cross-domain replication (NTM/RL toys): the same
  representation/function split in a totally different system — and why a second witness matters.
- **Ch 20. What we don't know.** Honest open problems (the vision-reuse *mechanism* is unidentified;
  n=1; the fault-width hypothesis is ours and untested) and the falsifiable predictions that would kill
  the thesis. *A cult book earns trust by mapping its own edge.*
- **Ch 21. How not to fool yourself.** The method as the transferable lesson: blind pre-registration,
  the dimension-counting null, claim-level citation verification, and the one rule — *if you want to
  know what a model can do, make it do the thing.*

### Appendices
- **A. Notation & the SVD cheat-sheet** (one page, the reader's anchor).
- **B. Exercises, difficulty-rated** (Knuth-style 1–5), woven to *teach*, not test (MacKay discipline).
- **C. Reproduce it** (the AWS `pg` infra; every figure regenerable from committed JSON).
- **D. Provenance** (every number → its workstream + commit, mirroring the conceptual note's §7).

## 7. Recurring devices (the book's furniture)

- **Idea box** (Law 3): plain-language argument before any formal one.
- **Trap box** (Law 7): "the misread everyone makes here," e.g. *feature = activation* (Ch 6),
  *KL closed = learned* (Ch 14), *out-of-span energy is large so it must matter* (Ch 15).
- **Convince-yourself** (Law 10): a 1–3 line prompt the reader can answer on the spot.
- **Spine callback** (Law 4): one line per chapter tying back to "holds vs does."
- **Discovery aside** (Law 10): "here's how you'd have guessed this."
- **Picture** (Law 5): one canonical figure per chapter; the recurring master figure is the **stack +
  fault line + mislabeled instruments**, redrawn at higher resolution each Part.
- **Margin voice** (Law 6): short authorial asides (the *Concrete Mathematics* graffiti move).

## 8. Voice & style guide

- **Narrator:** a working scientist who is delighted and a little spooked by the result, talking to a
  smart friend. Curious, honest, opinionated, never lecturing-down.
- **Say** "this is the surprising part," "we got this wrong at first and here's what fixed it," "this is
  beautiful," "be suspicious here."
- **Don't:** hedge into mush, list without arguing, define before motivating, use a term before Part-of-
  first-use, or write a sentence the running example wouldn't survive.
- **Honesty as voice** (not a disclaimer section): the book *shows* its corrections — the fabricated
  citation we caught, the prediction the data overturned (H_preserve → H_forget), the inflated number
  we walked back. A reader trusts a narrator who shows the misses.

## 9. Rigor & honesty constraints (inherited from the lab)

The book is undergraduate-accessible **without** softening the discipline that produced the result:
- **No claim beyond the evidence.** Confirmatory vs discovery is labeled in-text wherever a result is
  used (Ch 15 says DISCOVERY; Ch 12's swap-back is the instrument-free spine).
- **Every number traceable** to a workstream + commit (App. D); none transcribed from prose.
- **Distinguish ours / consistent-with / predicted-by.** KL≠capability is *novel*; fault-width=routing
  is *ours, untested*; the rotation signature is *consistent with* Jin/Si. Never inflate to
  "predicted-by."
- **n=1 is owned, not hidden:** framed as the *right* n for a "this rule is unsafe" existence claim
  (the black-swan logic), with the generalization explicitly marked as conjecture.
- **Cite-verify gate:** every external citation passes claim-level verification before it enters a
  chapter (no arXiv ID stands on its title alone).

## 10. Acceptance criteria

**Per chapter (all must hold):**
- [ ] Passes all ten laws (§4), each by its stated test.
- [ ] Touches the §3 running example and the spine callback.
- [ ] Has exactly one canonical picture that carries the claim.
- [ ] Names its one buried body and its routine parts.
- [ ] A target reader, given only the chapter, can (a) state the idea in their own words and
      (b) attempt the convince-yourself unaided.

**Per book:**
- [ ] **The re-derivation test:** a reader who finishes can reconstruct the central result from the
      spine + `ΔW = δxᵀ`, without the text.
- [ ] **The inevitability test:** the TOC reads as forced — each chapter is needed by a later one; cut
      any and something downstream breaks (Law 8 + Law 9).
- [ ] **The honesty test:** the open-problems and corrections are as prominent as the wins.

## 11. Anti-patterns (explicitly forbidden)

- The 1,200-page survey: breadth over depth, everything mentioned, nothing owned.
- Definition-dumping / jargon-first (violates Laws 1, 8).
- Foundations taught for their own sake — every Part I/II topic must be *used* in Part III or it is cut.
- Three disconnected result-chapters: Part III must be one story via the running example (§3).
- A "limitations" graveyard at the end: honesty is distributed in-text (§8, §9), not quarantined.
- Result-snapshot prose with untraceable numbers (violates §9 and lab policy).

## 12. Production plan

**Write a vertical slice first — do not draft breadth-first.** The slice proves the format end-to-end:

1. **Ch 0** (the mystery / summit) — sets hook + promise + running example.
2. **Ch 3** (SVD) — proves the foundations format on the hardest-to-make-beloved math chapter.
3. **Ch 9** (encoded vs used) — proves the spine-as-definition turn.
4. **Ch 12** (green dashboard) — proves the summit pays off and the running example lands.
5. **Ch 16** (the GD derivation) — proves "show the discovery" on real math.

Review the slice against §10; only then fan out to the remaining chapters in TOC order.

**Figures to design first** (the master figure + the four that carry Part III): the stack-with-fault-line
(redrawn per Part), the green dashboard, the asymmetry (two towers), the gain/routing/out-of-span split
with the null band, the outer-product → in-span/full-rank cartoon.

**Voice trial:** draft Ch 0 twice — once austere, once with full narrator — and keep the one a stranger
would read for pleasure. Voice is chosen here and frozen.

---

*This spec is itself held to Law 9: if a section here never changes how a chapter gets written, cut it.*
