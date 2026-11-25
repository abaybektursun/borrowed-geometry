# RELEARN

**Purpose.** Measure whether general English text (wikitext-103, no question-answer format) restores π0's MMLU cloze
accuracy, and which trained parameters that needs: an affine map after the final norm, the last three decoder layers, or
adapters on all 18 decoder layers. π0's language decoder (ROBOT-HOP) is relearned with LoRA at 1M, 4M and 16M tokens
against a word-order-shuffled control, a random-decoder floor and the gemma-2b parent; PaliGemma-1's decoder (VLM-HOP)
gives the matched VLM hop on the same parent. The old program read answer-letter accuracy after MMLU-format relearning,
which measured the answer format; this study reads cloze accuracy first.

**Status (2026-11-03).** SPEC v1.2 is a pre-registration draft, **not frozen**: critic read 1 (B1–B10, F1–F13, N1–N10) and
critic read 2 (findings 1–18) are applied. No code, no runs, no numbers. Freeze order: session S-A step 1 writes the code,
the offline gate passes with samples written and the NEW/REUSED record is re-verified; then the user tags
`relearn-freeze-v1.0`; then J1a launches.

**Roster.** 45 checkpoints (41 trained + 4 budget-0 objects): run 0 / unrun 45 / parked 0.

## Directory map

| path | what it is | state |
|---|---|---|
| `SPEC.md` | the pre-registration: objects, measurement, gates, frozen rules, runbook, cost | draft v1.2 |
| `GRID.md` | the empty prediction grid, one row per hypothesis × readout × rung, with a predicted column | empty until the unblind |
| `CLAIMS.md` | the claims record, one line per load-bearing claim | PLANNED (C19, C20 CUT) |
| `README.md` | this file | live |
| `literature_2026-11-02.md` | the literature memo (39 queries), copied unchanged | historical |
| `review_2026-11-03_critic_v1.md` | critic read 1 of SPEC v1 (B1–B10, F1–F13, N1–N10), copied unchanged; applied in v1.1 | historical |
| `review_2026-11-03_critic_v2.md` | critic read 2 of SPEC v1.1 (2 BLOCKS-FREEZE, 4 FIX-BEFORE-S-A, 12 NOTE), copied unchanged; applied in v1.2 | historical |
| `JOURNAL.md` | dated entries from the first launch; predictions before the unblind | created in S-A |
| `HANDOFF.md` | state, open jobs and the next action at each session end | created in S-A |
| `results/<run>/` | per-run artifacts synced from S3 `out/`: `metrics.json`, per-item files, `samples/`, `sealed/` (F) | created by jobs |
| `figures/` | F1–F6 (SPEC §10) | created in S-C |
| `RESULT.md` | the result, written after the critic's read | created in S-C |

Infrastructure notes (budget, launches, incidents) go under `infra/aws_pg/operations/relearn/`, never here.
