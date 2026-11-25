# STAGEDIFF — index

**CLOSED.** Read [`CLOSEOUT.md`](CLOSEOUT.md) first: bottom line, findings with artifacts, refutations, instrument
limits, spec defects, open items. Nothing below is live.

Post-training stage diff on the Qwen3-4B-Instruct → Molmo2 → MolmoAct2 lineage. Which part of a
stage's weight change carries its plain-text capability loss: output head and norm, an additive trace,
or the workspace itself.

| file | status | what |
|---|---|---|
| `SPEC.md` | FROZEN at `stagediff-freeze-1` = `8515b32a`; §15 amendment log (entry 20 = the post-unblind review addendum) | the pre-registration |
| `PROJECT.md` | closed; hour ledger §1 never filled | cell roster, gates, infrastructure checklist, deliverable mapping |
| `checks/CHECKERS.md` | closed | checker-subagent protocol and briefs; reports land in `checks/reports/` |
| `CLAIMS.md` | closed; final tags S-1..S-14 | claims ledger and citation checks |
| `JOURNAL.md` | closed | milestones, predictions, sample checks |
| `handoff/` | closed | executor handoff files |
| `PLAN_2026-09-05_REMEDIATION.md` | closed | the review findings and their fixes |
| `CLOSEOUT.md` | the record | read first |
| `results/` | final render | verdict outputs, registry, figures |

Rules of the house apply (`CLAUDE.md`): one writer per file, fail loud, a number without an artifact
does not exist, GPU work only through the launcher, laptop analysis on banked JSON only.
