# RELEARN

**Purpose.** Measure whether general English text (wikitext-103, no question-answer format) brings back π0's MMLU cloze
accuracy, and where the recovered content is read: at the final readout (an affine refit after the final norm), in the
last three decoder layers, or across the whole body. π0's language decoder (ROBOT-HOP) is relearned with LoRA at 1M, 4M
and 16M tokens against a token-shuffled control, a random-decoder floor and the gemma-2b parent; PaliGemma-1's decoder
(VLM-HOP) gives the matched VLM hop on the same parent. The old program read answer-letter accuracy after MMLU-format
relearning, which measured the answer format; this study reads cloze accuracy first.

**Status (2026-11-02).** SPEC v1 is a pre-registration draft, **not frozen**. No code, no runs, no numbers. The cell is
written in session S-A by a later agent after the user's freeze tag `relearn-freeze-v1.0`.

**Roster.** 46 checkpoints (41 trained + 5 budget-0 objects): run 0 / unrun 46 / parked 0.

## Directory map

| path | what it is | state |
|---|---|---|
| `SPEC.md` | the pre-registration: objects, measurement, gates, frozen rules, runbook, cost | draft v1 |
| `GRID.md` | the empty prediction grid, one row per hypothesis × readout × rung | empty until the unblind |
| `CLAIMS.md` | the claims record, one planned line per load-bearing claim | all PLANNED |
| `README.md` | this file | live |
| `literature_2026-11-02.md` | the literature memo (39 queries), copied in before the freeze | to be added |
| `JOURNAL.md` | dated entries from the first launch; predictions before the unblind | created in S-A |
| `HANDOFF.md` | state, open jobs and the next action at each session end | created in S-A |
| `results/<run>/` | per-run artifacts: `metrics.json`, per-item files, `samples/`, `sealed/` (F) | created by jobs |
| `figures/` | F1–F6 (SPEC §10) | created in S-C |
| `RESULT.md` | the result, written after the critic's read | created in S-C |

Infrastructure notes (budget, launches, incidents) go under `infra/aws_pg/operations/relearn/`, never here.
