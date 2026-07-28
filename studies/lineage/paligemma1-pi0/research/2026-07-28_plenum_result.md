# PLENUM — result

> **Status: IN EXECUTION.** This document is filled from artifacts as they land. Every number here
> is recomputed from `metrics.json` / weights / `git`, never from a prior summary. Cells that have
> not been measured say so; none is left to be inferred from silence.
>
> Spec: `2026-07-28_plenum_program_spec.md` · Journal: `2026-07-28_plenum_journal.md`
> Branch `science/plenum`. **This result is not DONE until the §9 step-10 critic pass has run and
> its findings are folded or rebutted in writing.**

## 1. What was asked

Does what a fine-tune destroys follow from **what it was trained on**? PLENUM measures the whole
lineage map uniformly — one battery, one shell, one install path — instead of by per-experiment
selection, and converts the map into a prediction ledger: every behavioural cell is predicted from
frozen rules *before* it is measured.

## 2. The instrument, and what it cost to make it honest

Three defects were found and fixed before any verdict was read. They are recorded first because
each one is a place where a result could have been produced that looked fine and meant nothing.

| # | defect | how it would have lied | fix |
|---|---|---|---|
| 1 | `G_identity` was the bare inequality `same_seed_cos > cross_stream_cos` | passes on a 0.01 margin of sampling noise — an SAE gate that cannot fail | requires discrimination (margin ≥ 0.15) AND self-consistency (≥ 0.50), each failing on its own |
| 2 | the law's LOO dropped a ROW, not a UNIT | a unit's other five faculties predict its sixth — scores by memorising the unit mean, which is the claim under test | `loo_r2_grouped`; on a pure unit-effect grid it gives R² −0.13 where row-LOO gives +0.02 |
| 3 | H_similarity used an absolute threshold | mean-pooled gemma-2b cosines are anisotropic (all in [0.895, 1.000]); the rule labelled 168/168 cells `retained` and could not lose | within-unit rank at matched sparsity to H_recipe — the two now differ only in WHICH faculty, on 44/168 cells |

A fourth was found by the MDE itself and is in §3.

**Instrument checks that passed.** The law fit recovers a planted membership effect (ΔLOO 0.87,
p_perm 0.002) and does **not** fire on a null membership predictor (p 0.80) or pure noise (p 0.68).
All 24 recipe descriptors are cite-verified claim-level against their model cards, with 23 distinct
evidence lines over 24 units.

## 3. P1 and the RefCOCO framing defect

**P1 passed digit-for-digit.** The forced-choice readout, generalized from VQAv2 to four tasks,
reproduced the LACUNA banked read exactly: `pg1 | vqav2 | real = 0.7747` (banked 0.7747),
`gray = 0.7107` (banked 0.7107), ppl anchor 22.42582860877315 against 22.42583.

Then it crashed on RefCOCO: `lcp=261 lcs=0`. RefCOCO and COCO prompts already end in a newline;
PaliGemma's processor appends its own. Adjacent, they tokenize together; separated by a candidate,
they do not — so the shared suffix the scorer requires vanishes. The G0 data gate had missed it by
tokenizing text only, which is not the path the scorer takes; it now drives the real processor.
`fc_prompt` strips the prompt's own trailing newline, uniformly across every unit including CEILING
and FLOOR, and is a **no-op for VQAv2** — so P1 remains a valid check rather than being redefined by
the fix.

## 4. Results

*(filled from artifacts as arms land)*

### 4.1 Arm 1 — an instrument result that lands before any unit result

**The forced-choice readout has no power on grounding.** With the native prompt and the framing
handled in continuation extraction, the CEILING itself sits on its own floor:

| readout · task | PG1 (CEILING) | matched-ΔW (FLOOR) | chance | N1 power gate |
|---|---|---|---|---|
| forced choice · VQAv2 | 0.7747 (gray 0.7107) | 0.2220 | 0.25 | **passes** (gap ≈ 0.55) |
| forced choice · RefCOCO | 0.2613 (gray 0.250) | 0.2693 | 0.25 | **fails** — gap −0.0080 [−0.0393, +0.0240] |
| generation · RefCOCO | 0.2600 (gray 0.029) | 0.0000 | — | **passes** (gap +0.26) |

*Source: `results/plenum_mde3`, n=1500, choice-seed 20260728; VQAv2 CEILING/FLOOR reproduce the
LACUNA banked read exactly. Recompute from the artifact, not from this table.*

PG1 localizes well under generation, so a ceiling at chance is a statement about the **readout**,
not about PG1: ranking four 4-token `<loc>` strings by length-normalised logprob asks a different
question than emitting a box, and it carries no signal. Every grounding forced-choice cell
therefore terminates as **`VOID / N1_power_gate`** — for every unit, including the ceiling. This is
the gate doing its job, and it is why the label is withheld rather than recorded as `consumed`:
with the ceiling inside the band, `consumed` would have been true of PG1 too.

The map anticipated this by carrying `behavior/{faculty}/forced_choice` and
`behavior/{faculty}/generation` as separate probes, so grounding is read on generation, where both
faculties have range. The aggregator routes each faculty to whichever readout passes N1, and that
routing is mechanical, not chosen after the fact.

**MDE and law: measurement in progress**, on the generation readout for grounding and forced choice
for VQA. No pattern is claimed here yet.

### 4.2 Arm 2 — the feature layer

*pending*

### 4.3 Arm 3 — action, the film, and the U3c recipe intervention

*pending*

### 4.4 Arm 4 — mechanism

*pending*

## 5. The §11 pre-registered prediction grid

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | MDE 2×2 cross-survival pattern | anti-diagonal / uniform / same-order / unpatterned | | |
| 2 | law ΔLOO(membership \| ‖ΔW‖, similarity) | >0 (H_recipe) / ≤0 | | |
| 3 | per-cell prediction score (sealed registry vs measured) | reported whole-grid | | |
| 4 | T6 on forced-choice | >0 graded / collapses | | |
| 5 | R5b vs R5 forced-choice | ≈ (H_embed-carries-generation) / R5b collapses | | |
| 6 | emergent_frac(install) vs seed floor | ≈0 (no-new) / >0 / VOID | | |
| 7 | feature survival π0 vs π0.5 mm streams | present-unread / erased / VOID | | |
| 8 | savings(π0), savings(π0.5) | installed / generic-VLM / no-transfer | | |
| 9 | film order statistic onset−acquisition | consume-first / co-timed / install-first / undefined | | |
| 10 | U3c − U3 faculty sparing at matched competence | >0 (recipe-causal) / ≈0 / VOID-feasibility | | |
| 11 | π0.5 retention locus | interface / mid-stack / distributed | | |
| 12 | embed-swap both directions | sufficient / partial / inert | | |
| 13 | gates + VOIDs fired | enumerated | | |
| 14 | `pending` count at closeout | **must be 0** | | |

## 6. Scope and what is NOT claimed

*(filled at closeout; the IFF bar — predictive ∧ novel ∧ practical — gates what is ASSERTED, and a
diagnostic-only finding does not meet it)*

## 7. Critic pass

**NOT YET RUN.** §9 step 10 is mandatory: an adversarial pass by a different model on the frozen
result bundle, folded or rebutted in writing, with every downstream artifact regenerated afterwards.
Until that has happened this document is not DONE, and it says so rather than implying completeness.
