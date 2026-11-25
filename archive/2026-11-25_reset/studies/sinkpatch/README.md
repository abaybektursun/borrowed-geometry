# SINKPATCH — index

**CLOSED.** H_sink refuted at all three hops; see [`../stagediff/CLOSEOUT.md`](../stagediff/CLOSEOUT.md) §1.6, §2, §4.7.
The "first-position (attention-sink)" framing below came from a misreading of the STAGEDIFF banks' position 0
(the first content token, not the start token); the study tested both positions.

Successor to STAGEDIFF. Does restoring the parent's first-position (attention-sink) residual state in a
robot-fine-tuned MolmoAct2 checkpoint return the plain-text capability the fine-tune lost, beyond a
random-position patch and beyond an output-distribution calibration?

| file | status | what |
|---|---|---|
| `SPEC.md` | pre-registration; FROZEN at `sinkpatch-freeze-1` = `d14d6da9` (2026-09-07 04:15Z) before the first launch | hypotheses, measurement, arms, frozen rules, grid |
| `JOURNAL.md` | closed | milestones, predictions before unblinding, sample checks |
| `CLAIMS.md` | closed | claims ledger |
| `results/` | verdict run 2026-09-07 04:48Z | `w7/` cells, `review/bank_shift.json` (Direction 2), `verdict/`, `RESULTS.md`, figures |
| `handoff/` | per session | executor handoff (`S1.md`: done, checkers answered) |
| `checks/reports/` | done | CK-1 PASS, CK-6 FLAG answered, CK-7 FLAG answered |

Checker briefs: `studies/stagediff/checks/CHECKERS.md` (CK-1, CK-6, CK-7 reused). House rules: `CLAUDE.md`.
