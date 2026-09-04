# Instrument incident, 2026-09-03 — the two defects that cover this program's history

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Written the hour the second defect was found, before any confirmatory spend. Status of every claim:
`studies/lineage/CLAIMS_LEDGER.md`. This document exists so that nobody — including us — quotes a number
from this lineage without knowing what it was measured with.

## The one-sentence version

Two instruments this program leaned on turn out to measure something other than what we said they
measured: a crosscoder that never fit the data, and an MMLU letter readout that scores both models on an
answer token neither of them ever emits. Between them they cover every load-bearing behavioural, causal
and recovery claim we have made.


# ✅ RESOLVED, 2026-09-03 (same day) — the mechanism was real, the consequence was not

The re-measurement ran within four hours of the alarm, on the same items, both surfaces, same forward
(`results/mdl/S1/2_beh/smoke5`, n = 57, 1 item/subject, discovery half):

| readout surface | model, forward | acc | p(surface) | argmax on surface |
|---|---|---|---|---|
| space-prefixed `▁A` (what the instrument scores) | gemma-2-2b text-only | 0.579 | 0.9967 | 100 % |
| space-prefixed `▁A` | same decoder, shell | **0.421** | 1.8e-07 | 0 % |
| space-prefixed `▁A` | PaliGemma-2, shell | **0.333** | 5.7e-05 | 0 % |
| no-space `A` (the on-format surface in the shell) | gemma-2-2b text-only | 0.579 | 3.6e-04 | 0 % |
| no-space `A` | same decoder, shell | **0.421** | 0.976 | 100 % |
| no-space `A` | PaliGemma-2, shell | **0.316** | 0.765 | 100 % |

**The mechanism is confirmed.** Switching surfaces moves the probability mass by seven orders of magnitude
in each direction; in the shell the model's top token is a letter on 100 % of items and is literally
`A`/`B`/`C`/`D` (ids 235280/235305/235288/235299). The instrument was scoring the off-format surface.

**The consequence is refuted.** The accuracy is the same on both surfaces: 0.421 vs 0.421 for the healthy
model, 0.333 vs 0.316 for the fine-tuned one, and 0.193 vs 0.193 on the confirmation half. Per-item
disagreement is 4/57 and 1/57. The four-way ranking is surface-invariant: reading the "wrong" tokens
recovered the same answer, because the relative order of the four letters survives the surface shift.
**No number in C1, C4, C5, C14–C16 changes because of I1.** They are not retracted and they are not wrong.

**The §12.10 preflight passed exactly**: this pipeline reproduces the banked CARREL per-item vectors with
agreement 1.000 and |Δacc| 0.000 on all four of S-before, S-after, K-before, K-after. The old numbers
replicate to the item.

**What survives as a real confound, and it is not about tokens.** The blank-image shell costs the healthy
model 0.158 accuracy on the same items — 0.579 text-only versus 0.421 in the shell — *on both surfaces*.
That is the forward condition, not the readout. It matters for interpretation: roughly half of the healthy
model's above-floor headroom is consumed by putting it in the VLM shell before the fine-tune is even
considered, so "the install destroyed answer production" must be stated against the shell baseline, which
is what C1 does. The contrast stays clean (REPRICE R4: both arms run the same forward); the *framing* of
how much ability there was to lose needs the text-only number beside it. That is now a required column.

**Status changes:** C1, C4, C5 → back to VALID with an I1 note. C2, C3, C14, C15, C16 → tags lifted;
they were never shown defective and the mechanism that would have made them so does not move accuracies.
C11, C13 were already cleared. C12's basis is intact. The MATS hold is lifted.

**What I got wrong, on the record.** I raised a maximal alarm ("none of these results are valid") on a
verified mechanism before measuring its effect, and I reported an n = 57 cloze parity gap as a detected
effect when it was inside noise. The mechanism deserved the alarm; the conclusion did not. The correct
order was the one the spec already prescribes — a control fires, you measure what it costs, *then* you
tag. Kept here rather than deleted, because a program that hides its false alarms cannot be trusted about
its real ones.

---

## I1 — the blank-image shell reads an answer surface the model never uses

**Found:** 2026-09-03, in the first end-to-end smoke run of the MENDELEEV behaviour job, by a control
(text-only vs shell parity) that a second-pass audit had demanded a day earlier.

**The measurement** (n = 57 items, one per MMLU subject; artifact
`s3://pg-lineage-769063704696/results/mdl/S1/2_beh/smoke4/out/metrics.json`):

| model and forward condition | probability on " A".." D" | top token is a letter | letter accuracy |
|---|---|---|---|
| gemma-2-2b, text-only | 0.9967 | 100 % of items | 0.579 |
| the same decoder, PaliGemma-2 shell, blank image | 0.000000179 | 0 % of items | 0.421 |
| PaliGemma-2, same shell | 0.0000573 | 0 % of items | 0.333 |

**The cause.** The PaliGemma processor appends a trailing newline after the prompt. The prompt therefore
ends `Answer:\n`, and after a newline the on-format continuation is the no-space letter `A` (token 235280),
not the space-prefixed `▁A` (token 586) that the instrument reads. Verified against the tokenizer vocabulary
directly. The instrument is `infra/pg/text_eval.py:mmlu_blankimg` (and `mmlu_cloze` when given a processor),
which is the readout behind every blank-image number in this lineage.

**What follows, stated as three separate things.**

1. *Certain.* The healthy model is off-format in the shell. Seven orders of magnitude is not a sample-size
   question. Whatever the shell letter read measures, it is not "what the model answers".
2. *Certain.* The comparisons are internally consistent. Both sides of every before/after pair were scored
   with the same degraded instrument, and the smoke reproduces the banked numbers. The measurements
   happened; they are not fabrications and they replicate.
3. *In doubt, and this is the part that matters.* The claim the program is built on — that a production
   vision install destroys answer production while leaving knowledge intact — has never been measured on
   the surface the models actually use. The healthy model's letter margin is depressed by the shell
   (0.42 vs 0.58 on the same items), so some unknown share of the measured "letter death" is the
   forward condition rather than the fine-tune.

### Correction to this document, made the same day from the artifact

An earlier version of this incident said the cloze arm was read off-convention too. **That is wrong, and
the truth is worse for the headline.** The REPRICE journal (`paligemma2/research/2026-06-15_reprice_journal.md`,
lines 110–128) records that in June 2026 this program already found the trailing separator — "**the
PaliGemma processor appends a trailing `\n` (tok 108)** as the prefix/suffix separator" — because
`mmlu_cloze` carries a prompt-is-a-prefix assertion that fired loudly on the image path. The cloze
instrument was then FIXED: the scoring window is offset by the trailing separator, with a regression test,
so the cloze readout scores exactly the same continuation tokens on both paths.

The letter readout was not fixed, and has no such assertion. So:

- the **cloze arm is measured correctly** on the blank-image path;
- the **letter arm scores a token neither model emits**, on the same path;
- and the split this program is built on is precisely *letter falls, cloze survives*.

The asymmetry in instrument quality lines up exactly with the asymmetry in the claimed result. That is the
sharpest form of the risk, and it is the reason the re-measurement is the first spend rather than a
follow-up. (One consequence: the text-vs-shell parity gap I first read on the cloze arm, 0.544 vs 0.456,
is n = 57 with a standard error near 0.066 on each side — it is not a detected effect and should not have
been reported as one.)

A related concern was checked and correctly dismissed in June and remains dismissed: R4 in the same journal
verified from `diff_harvest.build_before_after` that the "before" model is a full PaliGemma-2 with its
decoder reset to base gemma-2-2b, so both sides of every C1-family comparison run the *same* blank-image
forward. The before/after contrast is forward-parity-clean. The defect is the readout inside that forward,
not an asymmetry between the arms.

**Scope, by what has actually been checked (three tiers, not one blanket).**

- *Confirmed defective forward:* C1, C4, C5. `broca_sweep.py` and `carrel_transplant.py` both call
  `mmlu_blankimg` and `mmlu_cloze(processor=...)`; C1's row already recorded "blank-image forward".
  C12 is a hypothesis resting entirely on C4 + C5, so it inherits.
- *Cleared by inspection:* C11 and C13. `helmholtz2_arm.py` calls `mmlu_accuracy` and
  `mmlu_cloze(processor=None)` — text-only, no shell, no trailing newline. The gemma-3 benign-control
  result stands untouched.
- *Untraced, therefore unquotable but not asserted defective:* C2, C3, C14, C15, C16. The producing jobs
  have not been read yet. `recovery_eval.score_prompts*` takes the answer surface as an argument, so the
  recovery claims need the surface checked as well as the forward.
- *Wider than the ledger:* `mmlu_blankimg` is called by about a dozen PaliGemma-2-era jobs beyond these
  claims. Any number from them carries the same caveat.
- *Not affected at all:* vision-skill numbers (RefCOCO, VQAv2, TextVQA), CKA, and any text-only readout.

**The degradation is not symmetric between the two models, which is the part that bites.** A naive reading
says "both sides were scored with the same broken instrument, so the contrast survives". The measured mass
on the scored surface says otherwise: healthy 1.79e-07, fine-tuned 5.73e-05 — the fine-tuned model puts
**320 times more** probability on the surface we score than the healthy one does. The two models are
off-format to different degrees, so the instrument's error does not cancel in the before/after difference,
and its sign is not obvious a priori.

**We had already written this trap down, twice, and one half of it had already cost us two retractions.**
`memory/reference_code_traps.md`, under "PaliGemma 1/2", records both halves before today:

> "The processor appends a trailing `"\n"`: text tokens are NOT the tail of `input_ids`."
>
> "**Never prepend a space to a `suffix=` target** — `" yes"` tokenizes differently from `"yes"` and
> punishes sharply-fitted models hardest (two published claims retracted)."

The MMLU letter readout does exactly the forbidden thing — it scores space-prefixed targets after that
trailing newline — and it was never audited against the note. The failure was not ignorance. It was that
a known trap was recorded as a *coding* rule and never applied as an *instrument-validity* check to the
program's primary readout. That is the finding about our process, and it is the reason the standing order
below is a gate rather than a reminder.

**The resolving measurement.** Built the same day, running: every letter readout now banks the no-space
surface from the same forward pass as a parallel column, together with the model's actual top token and
its probability. This costs four extra logit lookups on logits already computed — zero extra compute,
confirmed by an unchanged forward-call count. Text-vs-shell parity is computed on both surfaces. Two
outcomes, both publishable:

- parity is restored on the native surface → the shell letter loss is a prompt-format artifact, `H_format`
  wins that comparison, and the program's headline is rewritten;
- the loss survives on the native surface → the split is real, now measured on the surface the models use,
  and the prior numbers were an understatement of the healthy baseline rather than a wrong conclusion.

## I2 — the crosscoder that licensed "the features are preserved"

**Found:** 2026-09-02, by asking what the fit statistic of our own instrument was.

The HELMHOLTZ-1 crosscoder reported "survival 1.0 / features preserved" on the text harvest of the
gemma-2-2b → PaliGemma-2 pair with **FVU 8.6**. Fraction of variance unexplained above 1.0 means the
dictionary reconstructs worse than predicting the mean: it explained nothing. Every statement of the form
"a crosscoder says the features survive the fine-tune" on this pair traces to that object, and none of them
has evidence. Tagged VOID (C6), with its phrasings retired in the ledger.

The only well-fit crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal-prompt activations
that are 96 % image tokens; it is scoped to that forward and says nothing about the text forward. The
text-forward version (C8) has never been run. The hypothesised cause of the bad fit — BOS and position-0
outlier norms in the text harvest — is itself untested.

## Why both were found late, and what changed so the next one is found earlier

Both defects were found by controls that did not exist when the claims were made:

| control | added because | what it caught |
|---|---|---|
| validity triple (fit on both sides · positive control fired · identity floor) | the C6 retraction | would have caught I2 at the time |
| text-vs-shell parity on S **and** K | second-pass cold-reader audit, 2026-09-02 (defect D15) | I1, one day later |
| the model's actual top token banked beside every letter readout | I1 itself | any future off-format readout, at a glance |

The pattern is the same in both cases: an instrument's output was read as a fact about the world without
anyone asking what the instrument does when it is broken. The program's standing rule now answers that
question before the contrast is unblinded, for every readout, and the smoke cell — a cheap run on real
data before any roster spend — is where instrument assumptions meet real data.

## Standing order

1. No claim tagged SUSPECT-instrument appears in the MATS application, a spec, a figure, or a summary.
2. Every document that already quotes one carries the hold notice at its top (done for the four
   application documents) or is rewritten.
3. The re-measurement on the native surface is the first confirmatory spend of MENDELEEV, ahead of any new
   matrix row.
4. This incident is reported in full in any write-up of the program, including the part where the
   conclusion may survive. A caught error is a result about our own process, not an embarrassment to
   manage.
