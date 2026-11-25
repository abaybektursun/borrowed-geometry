# MENDELEEV — closed 2026-09-04

Closed by the user's decision after the literature check. Not paused, not parked: **closed.**
Compute stopped and verified at $0; all background loops terminated; no Vast rentals.

## The question

Does converting a language model into a vision-language model destroy its knowledge, or only its
ability to answer in the expected format? We measured MMLU two ways on the same 285 sealed questions —
letter answers (MCQ) and options-hidden answer-text scoring (cloze) — across three model lineages.

## Why it is closed

**1. The phenomenon was already published, two years ago.** VILA (CVPR 2024, https://arxiv.org/abs/2312.07533) Table 3:
Llama-2 MMLU **46.0 → 28.8** after image-text pre-training (https://arxiv.org/abs/2312.07533), with a
section on recovering it. We were not
first and did not check.

**2. The field solved it, and published the null we then measured.** Molmo2's own report
(https://arxiv.org/abs/2601.10611) Table 19 runs our exact contrast: base **72.2 → 72.2**. Vision training costs nothing on
MMLU when text is kept in the training mix. Our own cleanest rows agree — Qwen3→Molmo2 loses 0.031 on (`mdl_metrics/3b_S/metrics.json`)
MCQ, Molmo2→Molmo2-ER loses 0.025. (`mdl_metrics/3c-ER_S/metrics.json`)

**3. Our version of the effect is measured on checkpoints nobody uses.** Both Gemma rows end at
PaliGemma `-pt` weights, which Google's own cards describe as "not designed to be used directly, but to
be transferred (by fine-tuning)". No MMLU number for any PaliGemma checkpoint exists in either paper or
any card — verified, zero occurrences of the string.

**4. The rows that showed the effect all failed their own instrument checks.** 105 cells invalidated
across 6 rows. Every row with large measured loss fails a validity gate; every row passing every gate (`mendeleev_roster.json`)
shows ≤ 0.03 loss. That correlation is what a real effect looks like when it is not there. (`mdl_metrics/*_S/metrics.json`)

**5. The one distinctive claim rests on one unstable cell.** "MCQ dies, cloze survives" is a different
claim from VILA's and would have had practical value. It survives on row 2 discovery at K_lost 0.452 — (`mdl_metrics/2_S/metrics.json`)
which becomes **0.574** under plain-sum cloze scoring instead of per-token-mean (`2026-09-02_mendeleev_journal.md` 12:50), crossing its own
threshold, and carries a reproducibility band of [0.369, 0.535] that straddles it. The control written (`mdl_metrics/2_K/metrics.json` controls.preflight_c1)
to detect exactly this failure (`k_shuffle_null`) is provably blind: replacing the scorer with "always
pick the longest option" still passes it.

## Final state

| | |
|---|---|
| roster | 328 cells — 58 DONE, 141 VOID, 7 FAILED, 24 unrun, 79 PARKED, 19 stranded RUNNING (`mendeleev_roster.json`) |
| surviving rows | 3a, 3b, 3c-ER, ctrl-g2 — all nulls, one lineage plus one control |
| invalidated | 1a, 2, 2-10B, 5, 5c, ctrl-g1 |
| compute | $0 at close (`pg ps` empty, no Vast rentals) |

**The four surviving rows, on the sealed half:**

| hop | MCQ | cloze | source |
|---|---|---|---|
| Qwen3-4B Base → Instruct | 0.7825 → 0.7614 | 0.4947 → 0.4912 | `mdl_metrics/3a_S/metrics.json` |
| Qwen3-4B Instruct → Molmo2-4B | 0.7614 → 0.7298 | 0.4912 → 0.5123 | `mdl_metrics/3b_S/metrics.json` |
| Molmo2-4B → Molmo2-ER | 0.7298 → 0.7053 | 0.5123 → 0.5053 | `mdl_metrics/3c-ER_S/metrics.json` |
| Gemma-2 2B → Gemma-2 2B Instruct | 0.5649 → 0.6105 | 0.4632 → 0.4596 | `mdl_metrics/ctrl-g2_S/metrics.json` |

All four rows: `studies/lineage/cross-lineage/results/mdl_metrics/<row>_S/metrics.json`, confirmation half, n = 285.

Nothing here loses anything. Two further caveats attach: `k_shuffle_null` is meaningless on all of them,
and our absolute levels read **2–5 points high against six of six published vendor numbers**, all in the (journal 2026-09-04 12:45)
same direction — a systematic bias, most likely our equal-per-subject averaging.

## The failure that mattered

Not the bugs. **Nobody spent two hours on the literature before spending a day on GPUs.** That check is
free and it would have killed or redirected this on day one. Everything downstream — seventeen decision
rules that could not fail, a blind null control, a scoring rule that manufactures the effect, a result
document with two retracted claims — was expensive symptom management on a question that was already
answered.

Secondary: work was ordered by what would run rather than by what would decide. Four control rows banked
before the first install row; the spec's own Minimum Decisive Experiment banked **last**, eighteen hours (S3 artifact timestamps)
after the first control.

## What is worth keeping

Infrastructure and audit machinery, all of it built today and all of it general:

- **Derived-value audit** (`infra/pg/matrix_audit.py`, gates every launch) — every registry field with a
  machine-readable source is compared against it. Catches a wrong pin, parameter count or cache flag at
  commit time. Four hand-maintained values were deleted and derived instead.
- **Gate registry** — 16 gates, 28 clauses, each declaring an input that must make it fail, coverage (`infra/pg/matrix_audit.py`)
  re-derived by AST so a gate cannot be added without one.
- **Launch provenance** — every cell stamps the commit and time; failures classify against the current
  `infra/` tree, so "stale, requeue" and "real recurrence, fix first" are distinguishable.
- **Sample capture** — every readout banks the real prompt, prediction, candidates and scores.
- **Weight cache** — 18 repos, 414 GB, seeded and verified in production. (`s3://pg-lineage-769063704696/weights/hf/hub/`)

## Transferable lessons

1. **Check the literature before the compute.** Two hours would have saved a day.
2. **A check that cannot fail is worse than no check**, because it is trusted. Seventeen were found here,
   and two more were introduced by the code written to fix them.
3. **Construct the input that makes a check fail, run it, show the failure.** Asking "is the check
   present?" is satisfied by a stamp in a JSON file.
4. **Guard code is critical-path code.** Three defects in infrastructure written to protect long jobs
   cost three packs — more than any single science bug.
5. **A stub whose dimensions all match cannot exercise the ragged path.** Weight-free dry-runs passed
   before and after two defects that killed real runs.
6. **Family resemblance is not a measurement.** Three sibling models declared three different library
   versions.
7. **Report absolute scores, not fractions of a margin.** The ratio hides the number the reader needs and
   explodes when the denominator is thin.
