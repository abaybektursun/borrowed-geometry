# STAGEDIFF — index

Post-training stage diff on the Qwen3-4B-Instruct → Molmo2 → MolmoAct2 lineage. Which part of a
stage's weight change carries its plain-text capability loss: output head and norm, an additive trace,
or the workspace itself.

| file | status | what |
|---|---|---|
| `SPEC.md` | LIVE draft, to be frozen at `stagediff-freeze-1` | the pre-registration |
| `PROJECT.md` | LIVE | hour ledger, cell roster, gates, infrastructure checklist, deliverable mapping |
| `checks/CHECKERS.md` | LIVE | checker-subagent protocol and briefs; reports land in `checks/reports/` |
| `CLAIMS.md` | LIVE | claims ledger and citation checks |
| `JOURNAL.md` | LIVE | milestones, predictions, sample checks |
| `handoff/` | per session | executor handoff files |
| `results/` | after W4 | verdict outputs, registry, figures |

Rules of the house apply (`CLAUDE.md`): one writer per file, fail loud, a number without an artifact
does not exist, GPU work only through the launcher, laptop analysis on banked JSON only.
