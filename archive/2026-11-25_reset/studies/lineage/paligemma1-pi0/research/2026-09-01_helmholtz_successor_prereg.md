# HELMHOLTZ SUCCESSOR — prereg addendum (readout-only damage: the clean H_skill test)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Status:** PRE-REGISTERED, written BEFORE the run. Parent: `2026-08-31_helmholtz_spec.md` (frozen)
+ `2026-09-01_helmholtz_session2_result.md` (charters this arm). Branch `science/helmholtz-successor`.
Predictions below are frozen at commit time; the run's metrics.json is the only evidence source.

## Question
Session 2's install pair confounded representation-change with skill-loss (CKA 0.59 → AMBIGUOUS).
Can a fine-tune break the MCQ letter-readout WITHOUT moving the representation — the clean
"representation preserved, skill destroyed, knowledge intact" case the spec's H_skill names?

## Manipulation (readout-only damage)
Base gemma-2-2b + small LoRA (`relearn.attach_adapters`) trained on MMLU auxiliary_train items with
**PERMUTED letter labels** (`relearn.shuffle_labels`, the REPRICE arm=shuffled construction):
single-letter CE toward WRONG letters scrambles the question→letter binding while the training text
(questions+choices) carries no new/removed content. Recipe (frozen): rank=16, n=2000 examples,
lr=5e-6, 1 epoch, batch 8, seed 1337, dedup against the full MMLU test split (relearn.dedup_against_eval).

## Design (identical instrument to Session 2; only the pair changes)
BEFORE = frozen base gemma-2-2b. AFTER = base + shuffled-label LoRA (merged for the forward).
Same pipeline: paired residual harvest at L12 over MMLU texts → CKA + CKA-plant positive control →
crosscoder (corroboration only, known void) → MMLU MCQ (`mmlu_accuracy`) + cloze (`mmlu_cloze`),
both sides, text-only. Frozen adjudication: `helmholtz_core.adjudicate` (CKA-primary).

## Frozen predictions (H_skill; killers named)
| metric | H_skill predicts | killer (falsifies) |
|---|---|---|
| MCQ drop (of above-chance margin) | > 0.5 (letter binding scrambled) | MCQ barely moves → manipulation too weak (report; dose is NOT re-tuned post-hoc this run) |
| cloze drop | < 0.2 (content untouched) | cloze drops with MCQ → the LoRA damaged content → H_lost for this manipulation |
| CKA(before, after) | > 0.9 (tiny LoRA, representation preserved) | CKA < 0.9 → representation moved → AMBIGUOUS again |
| CKA plant control | fires (<0.9) | fails → instrument void this run |
| crosscoder counter | "preserved" (blind, as established) | — corroboration only |
| adjudicate | **H_skill** | any of the above |

Decisive either way: H_skill lands → the clean dissociation exists and the diff (crosscoder) misses
a pure-skill deletion; MCQ-doesn't-drop → shuffled-label at this dose does not break binding (real
negative, successor dose ladder chartered, not run this session); cloze-drops → letter-training
touches content (itself informative against the readout-only story).

## Budget
One g6e.8xlarge job (LoRA train ~2k examples + the Session-2 pipeline) ≤ 45 min. $0 idle.
