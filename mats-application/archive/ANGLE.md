# The angle — SAE/crosscoder blindness to skill (as of 2026-08-31)

## The one-line thesis
Model-diffing with sparse dictionaries (SAEs/crosscoders) can call a fine-tuned model "unchanged"
while it has actually lost a capability — because dictionaries capture **knowledge** (the feature
representation, which is preserved) but not **skill** (the readout computation, which broke).

Definitions we can defend:
- **Knowledge** = what the model can produce through several independent readouts (direct text
  likelihood, free generation, a probe, use as a step in a harder question). Readout-invariant.
- **Skill (the trivial kind here)** = the one format-specific step, e.g. emitting the answer as a
  letter. Readout-specific; it can break on its own.

## The grounded observation (why this is real, not hypothetical)
In our fine-tuning lineage, a crosscoder matched ~100% of the base model's features
[verify exact % at artifact], yet the fine-tuned model answers MMLU at chance. Features intact,
ability gone. The diff would tell a safety auditor "nothing important changed."

## The three claims (hypotheses to kill)
1. **The knowledge is still there.** Recover it by multiple non-dictionary readouts at the exact
   checkpoint where the letter answer is dead. Kill: the other readouts drop too → knowledge is
   genuinely gone.
2. **The dictionary is blind to what broke.** The crosscoder says preserved AND (positive control)
   it *does* move when knowledge is genuinely destroyed. So its "preserved" here is meaningful, and
   what it missed is the skill/readout. Kill: the crosscoder also fails to move for genuine knowledge
   loss → it's just insensitive (coarse), and "preserved" means nothing.
3. **What broke is the reader computation, not the representation.** The break localizes to the
   answer-binding step; the SAE is preserved upstream of it and changed downstream; a transcoder that
   models the computation may catch what the SAE missed. Kill: no localized reader change; the
   representation itself moved.

## Novelty — verdict OPEN, with fences (2026-08-31 scoop, PAPERS.md §18)
- **Bare dissociation is published** — Bersia et al. 2607.23379 (Jul 2026) shows knowledge preserved
  / readout broken via probe + ablation. Cite as support; it means the SAE-blindness angle is what
  makes us novel, not the dissociation itself.
- **The blind spot is named but never measured** — transformer-circuits "Stage-Wise Model Diffing"
  (2024) names SAE/crosscoder blindness as a motivation. First to measure it = us.
- **Scope guard** — Batra 2608.09928: SAE diffing sometimes DOES catch the causal change. Scope the
  claim to readout/skill changes, not all changes; pre-empt this paper.

## The confound and its controls (the coarseness objection, solved)
"Crosscoder says preserved" could mean genuinely preserved OR below the tool's resolution. SAEs
quantify their own incompleteness (FVU / loss-recovered; "dark matter" — Engels 2410.14670: a dense
residual sits outside the dictionary). So "features preserved" is scoped to the sparsely-reconstructed
part and says nothing about the reader weights (Liu & Deng 2601.22447). Controls:
1. Multi-readout ground truth that the knowledge is genuinely intact.
2. Positive control: the crosscoder detects a genuine knowledge deletion.
3. Report the crosscoder's fidelity (FVU / loss-recovered) so "preserved" is scoped.
4. Upstream/downstream sweep to show the blindness is structural (blind to readers), not coarseness.

## The rare asset (population + lineage), and the old-model catch
- 24 same-init fine-tunes of one base: does the diff miss the *same* skill loss across all 24?
- 4-model lineage: does the diff stay blind across hops while behavior degrades step by step?
- Catch: the bank is old models. Answered by `SCALE_UP_PLAN.md` (2026-09-01): replicate against
  the shipped Gemma Scope 2 suite on Gemma 3 4B/12B (newest vendor dictionaries in existence),
  recency lane on Gemma 4 12B; the bank stays as the population/lineage evidence only.

## Why Neel cares
This is a red-team of model-diffing utility (his lanes: "method red-teaming", "objectively measuring
interpretability", model diffing), with a real safety consequence: a diff-based audit can miss a
destroyed or hidden capability. It is NOT SAE hill-climbing.

## What we dropped and why
- Pricing table → background/vision only (unclaimed but reads as bookkeeping; too big for 16h).
- "Key/value" metaphor → dropped from writing (too abstract; say "knowledge vs the answer step").
- Differential-relearning / cost-as-classifier (old H3) → de-emphasized; Feng 2506.00688 partly owns
  the phenomenon.
