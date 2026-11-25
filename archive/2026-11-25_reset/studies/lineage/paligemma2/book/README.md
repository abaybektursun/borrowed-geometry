# The Measure Is Not the Mechanism

*What fine-tuning does to a pretrained model — and why our instruments miss it.*

This directory holds the book drafted from `research/2026-06-01_textbook_spec.md`.
The spec is the contract; every chapter must pass its ten laws (§4) and acceptance
criteria (§10). Numbers trace to `research/2026-05-31_conceptual_lessons.md` §7 and
each workstream (App. D).

## Build status

Vertical slice first (spec §12), then fan out in TOC order.

| Ch | Title | Part | Slice? | Status |
|----|-------|------|--------|--------|
| 0  | An AI that passed every test it had failed | 0 | ✓ | drafted |
| 1  | A layer is a vector it makes | I | | drafted |
| 2  | Directions mean things | I | | drafted |
| 3  | The one tool: SVD | I | ✓ | drafted |
| 4  | Transformers in one idea | I | | drafted |
| 5  | Learning is editing weights | I | | drafted |
| 6  | Features | II | | drafted |
| 7  | Geometry & distribution | II | | drafted |
| 8  | Computation & capability | II | | drafted |
| 9  | Encoded vs used | II | ✓ | drafted |
| 10 | The experiment | III | | drafted |
| 11 | The asymmetry | III | | drafted |
| 12 | Preserved-but-lost (the green dashboard) | III | ✓ | drafted |
| 13 | No new features, full-rank rewrite | III | | drafted |
| 14 | The distribution is not the capability | III | | drafted |
| 15 | What "re-weighting" actually is | III | | drafted |
| 16 | Why gradient descent produces this shape | III | ✓ | drafted |
| 17 | Instrument-blindness (the synthesis) | III | | drafted |
| 18 | The vocabulary, nuanced | IV | | drafted |
| 19 | A second witness | IV | | drafted |
| 20 | What we don't know | IV | | drafted |
| 21 | How not to fool yourself | IV | | drafted |

Appendices A (notation/SVD), B (exercises), C (reproduce), D (provenance): **drafted.**

**Full v1 draft complete (22 chapters + 4 appendices, ~38k words).** Vertical slice (Ch 0, 3, 9, 12,
16) written and self-reviewed first; remainder fanned out in TOC order. Consistency swept: the
in-span/out-of-span read-side/write-side distinction is read-side-qualified throughout; all headline
numbers (0.93 / 0.16 / 25%↔53% / 58%↔0% / 18× / eff-rank ~1440 / 0/300 / R_cap 0.98↔0.30) match
`research/2026-05-31_conceptual_lessons.md` §7.

Next iterations (refinement, not gaps): (1) figure assets — currently ASCII placeholders per spec §12;
(2) a full re-read pass against spec §10 acceptance tests per chapter; (3) voice trial on Ch 0
(austere vs narrator) per spec §12.

## The spine (recite it)

> A model has things it **holds** (representation: read off activations) and things
> it **does** (function: computed by weights). They can move independently. **The
> measure is not the mechanism.**

## The running example (one property, carried end-to-end)

> *Can the model answer a free-standing factual question?* — followed through the
> output distribution, the features/geometry, the weights, and the behavior.
