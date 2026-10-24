# already-clean: index of study files and what is live (SPEC_D1 §10)

Written 2026-10-23 at closeout (session S6). "Frozen" files change only by dated amendments; "live" files are appended to.

| file or directory | state | what it is |
|---|---|---|
| `SPEC_D1.md` | frozen at tag `already-clean-freeze-2026-10-20` (dc18799a); dated amendments after it, listed in §0; §11 filled 2026-10-23; §12 and §14 closeout records 2026-10-23 | the spec: question, measurement, rules, runbook, grid |
| `JOURNAL.md` | live (append only; UTC headings from `date -u` since 2026-10-21T18:00Z) | the dated record of every decision, number and incident; the PREDICTIONS section is never edited |
| `DATA_CONTRACT.md` | frozen with the code it describes | file formats, paths and invariants of harvest, explain and verdict |
| `CHECKS.md` | record | literature queries and findings (ABSTRACT level); §13 status in `checks/literature_W5.md` when present |
| `DIRECTIONS.md`, `IDEAS.md`, `THEORIES.md` | parents, not edited by this study after 2026-10-19 | the ranking, the ideas and the theories the spec came from |
| `checks/` | checker reports (`CHECKERS.md` brief; `W1-W3.md`; `W4-W5.md`; `closeout_W5.md`; `literature_W5.md`) | read-only sanity checks after each wave, answered in the journal |
| `handoff/` | one file per session, `S1.md` … `S6.md`; `judge_incident_log.txt` | record state, open jobs, exact next action, resume steps |
| `runbook/` | scripts as run | chunking and import for the manual backend, the per-chunk audit guards, the W5 command, the center-probe copy-back |
| `verify/` | W0 verification record | `VERIFY.md`, `HARVEST.md`, `EXPLAIN.md`, `REVIEW_EXPLAIN.md` |
| `walkthrough/index.html` | draft, uncommitted local edits (not part of the record) | a reader's walkthrough |
| results (explain worktree `bank/w5/`; `s3://pg-lineage-769063704696/results/neurons/w5/`) | final (sixth unblind run, 2026-10-24T02:28Z, metrics sha256 002108c3…); runs 1–5 kept beside it as `bank/w5_run<n>_<utc>` and under `s3://…/results/neurons/` | `verdict/metrics.json`, `verdict/grid.md`, `verdict/samples/`, `figures/` (svg, pdf/, png/), `RESULTS.md`, `REGISTRY.md` |
| `results/` | copies, 2026-10-24 (sixth run, figures redrawn 03:22Z with the §6.4 null on F4) | `RESULTS.md`, `REGISTRY.md`, `figures/` (svg, pdf/, png/), `README.md` naming the source and hash |
| data banks (explain `bank/w1`, `bank/w2c`, `bank/w3`, `bank/w4`; harvest `bank/neurons/`) | sealed inputs, read by the instrument | harvests, explain directories, clusters, judgments, the per-checkpoint probe |
| code | `neurons/explain` 5a313c46, `neurons/harvest` bca491a9 | `infra/pg/neurons_*.py`, `infra/aws_pg/jobs/neurons_*.py`, prompts with SHA-256 in each `manifest.json` |
