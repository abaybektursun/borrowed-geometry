> ## ⚠ 2026-09-04 — the drafts here are STALE. The project they describe (MCQ-vs-cloze / BROCA / matrix) is
> archived: the decomposition and its repair divergence are published (Feng et al. 2506.00688; SEFE 2505.02486),
> see `studies/lineage/2026-09-04_DIRECTION_CLOSEOUT.md` §1. Reusable: `FORM.md` (the nine questions) and
> `NEEL_INTERESTS.md` (lanes; the new wave sits in "narrow-finetuning traces", "model diffing", "J-Lens
> variants/limits"). Stale: `DRAFT_FORM_ANSWERS.md`, `GOOGLE_DOC.md`, `MATRIX_PROGRAM.md`. The form allows an
> extension to Sept 11; the new wave's answers are written after its first result, in `studies/vla-trace/`.

# MATS application (Neel Nanda stream) — index and checklist
> ## ✅ 2026-09-03 — instrument alarm raised and resolved the same day; no number in this document changed.
> A control found that the blank-image MMLU letter readout scores an off-format token surface (the image
> processor appends a newline, so the model answers with the no-space letter). Re-measured on both surfaces,
> same items, same forward: the accuracies are identical (healthy 0.421 vs 0.421; fine-tuned 0.333 vs 0.316;
> confirmation half 0.193 vs 0.193) because the four-way ranking is surface-invariant, and the pipeline
> reproduces the banked per-item vectors exactly. The claims stand.
> One real caveat survives and belongs in any write-up: the blank-image shell itself costs the healthy model
> 0.158 accuracy (0.579 text-only → 0.421 in the shell, on both surfaces), so the shell baseline is not the
> model's unconstrained ability and install claims should carry the text-only number beside them.
> A separate, older defect is unaffected and still stands: the crosscoder behind "the features are preserved"
> had FVU 8.6 and is VOID (C6). Detail: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.



Deadline **Fri Sept 4, 11:59pm PT** (form: `FORM.md`). Updated 2026-09-02.

## The question, in the applicant's words
As a model gets fine-tuned into a production model, does it preserve the *skill* and the
*knowledge* behind a capability (MMLU)? Does the answer change with scale, since capacity and
capability change the dynamics? And at every scale, how much fine-tuning on MMLU does it take to
get the skill and the knowledge back? This has mechanistic implications (where and how a
fine-tune changes a network) and safety implications (if we want a model to forget dangerous
things, is the knowledge gone or only unreadable — and how cheaply does it come back?).

## Live files (only these)
| file | what it is |
|---|---|
| `GOOGLE_DOC.md` | the write-up to paste into the shared Google Doc — exec summary, raw items, main write-up |
| `DRAFT_FORM_ANSWERS.md` | the nine form answers, matching the doc |
| `MATRIX_PROGRAM.md` | the research program (rows, columns, confound register, gates, order, cost) |
| `FORM.md` | the form's exact fields and timeline (read live 2026-08-30) |
| `NEEL_INTERESTS.md` | Neel's stated interests, to position in his vocabulary |
| `../studies/lineage/CLAIMS_LEDGER.md` | every load-bearing claim with status; the doc cites these IDs |
| `archive/` | superseded: the SAE-blindness angle, the gemma-3 scale-up plan, the two 08-30 sweeps, pricing notes |

## Submit checklist
0. Re-verify C1, C4, C5 (and C14 if quoted) at the artifacts in the ledger. Never quote C6 as a
   result (VOID); C8 must be called untested.
1. Google Doc ← `GOOGLE_DOC.md`; exec summary first, raw items second; fix headings.
2. Share "Anyone with the link → Viewer"; copy link.
3. Form ← `DRAFT_FORM_ANSWERS.md` (9 answers) + doc link; tick both checkboxes.
4. You fill: resume, LinkedIn, availability, "Why Neel's stream" (3-sentence draft at the end of
   `GOOGLE_DOC.md`).
5. Nothing from the running program is imported into the doc as a result.

## After submitting — the program (order and cost in `MATRIX_PROGRAM.md` §4)
- Rows 1–2 gap cells (~$5), incl. the graft column on gemma-1 → PaliGemma-1 and the PaliGemma-2
  10B behaviour cells (scale within a row).
- Row 3 Qwen3-4B → Molmo2 → MolmoAct2 (~$10) with the recovery curve.
- NOETHER Wave 1 (~$7).
- Row 4 DeepSeek V4-Flash-0731 → Vision-Exp (~$100, needs top-up; configs verified first).
- Instrument column last (C8 test $3; shipped-SAE transfer; aligned diffs if C12 holds).

## Housekeeping
- `git pull` main (behind origin); commit `mats-application/` and `studies/lineage/CLAIMS_LEDGER.md`
  by name.
- Remove merged worktrees after confirming PRs #129–#131 on main.
- Reconcile README / RESEARCH_INDEX with the 23 contradictions in `scratchpad/matrix_audit.md`.
