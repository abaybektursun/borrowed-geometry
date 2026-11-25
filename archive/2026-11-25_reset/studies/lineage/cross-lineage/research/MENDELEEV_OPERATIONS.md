# MENDELEEV operations runbook — read this first, then do your brief

Worktree `/Users/abaybektursun/projects/ntm-frozen-gemma-mendeleev`, branch `science/mendeleev` (pushed).
Spec `studies/lineage/cross-lineage/research/2026-09-02_mendeleev_spec.md` (FROZEN, tag
`mendeleev-freeze-20260903`). You are an operator agent: **do your brief, report short, change nothing
the brief does not name.** Never edit the spec, the frozen rules (`infra/pg/matrix_core.py`), the
predictions, or the claims ledger — those are the lead's.

## Rule 0 — ONE WRITER PER FILE. NON-NEGOTIABLE.

Two agents editing one file in one worktree WILL lose work. It happened three times on 2026-09-03: staged
hunks were swept into other agents' commits, one agent had to hand-rebase its change onto another's version
mid-flight, and an "exclusive ownership" grant was issued for a file another agent was already editing.
This is not a coordination problem to be managed with care; it is a mechanism problem with a mechanism fix,
and the project's own instructions already required it ("never work on the shared main worktree — always
create `../{repo}-{name}`").

- **Every agent that WRITES code gets its own git worktree** (the launcher's `isolation: "worktree"`), or it
  waits until it is the only writer. No exceptions for "it's a one-line fix".
- **Read-only agents** (audits, analyses, status) may share a worktree freely — they write nothing.
- **The roster JSON and the journal are append-target files with a live writer** (the auto-fill loop). An
  agent that must edit either says so, and the loop is STOPPED first. Never edit them alongside a running
  loop.
- "Re-read immediately before writing" is NOT coordination. It narrows the race; it does not remove it.
- If you find yourself needing a file outside your assignment, REPORT it. Do not edit it.

## Hard rules
1. **Never run models, downloads, builds or training on this laptop.** It is a control plane. Local work
   = git, small text edits, `python -m …` weight-free dry-runs, `aws s3 cp` of small JSON, analysis of
   banked JSON artifacts.
2. AWS: profile `fuelos`, region `us-east-1`, explicit on every call. No other profile.
3. **Never poll `job.log`** (multi-MB; it has filled the laptop disk before). Poll `out/metrics.json`,
   `out/events.jsonl`, `out/pipeline_status.json`, or the `STATUS` marker. Intervals ≥ 2 min.
4. Fail loud. No try/except that hides. If something is wrong, report it — do not paper over it.
5. Commit with specific file names (never `git add -A`), push to `origin science/mendeleev`.
6. A number is quotable only with real-inference samples behind it (spec §12.11).

## Which interpreter runs what (settled 2026-09-03 — read before reporting a dry-run)

Two agents reported opposite results for `python -m infra.aws_pg.jobs.matrix_behaviour --dryrun` (one
PASS, one dead on `probe_readout`'s `import torch`). **Both were right about different interpreters.**
Nobody fabricated anything. This laptop has three:

| interpreter | version | torch | roster/launcher tools | job dry-runs |
| --- | --- | --- | --- | --- |
| `.pgvenv/bin/python` (symlink → `../ntm-frozen-gemma/.pgvenv`) | 3.14.2 | **no** (control plane, by design) | yes | **no** — dies at `import torch` |
| `python3` = `/opt/homebrew/bin/python3` | 3.14.2 | torch 2.11.0 (CPU) | yes | **yes, all PASS** |
| `/usr/bin/python3` (Xcode) | 3.9.6 | no | not used | no |

So, verbatim:

```
.pgvenv/bin/python scripts/matrix_check.py                              # roster headline
.pgvenv/bin/python scripts/matrix_launch.py fill --attempt <tag>        # launch/collect/plan (no torch needed)
/opt/homebrew/bin/python3 -m infra.aws_pg.jobs.matrix_behaviour --dryrun   # PASS (row-2 smoke, 25 column records)
/opt/homebrew/bin/python3 -m infra.aws_pg.jobs.matrix_graft --dryrun       # PASS (2-layer stub pair)
/opt/homebrew/bin/python3 -m infra.aws_pg.jobs.matrix_recovery --dryrun    # PASS (identity, rec/GB/SUB, 7a ladder)
/opt/homebrew/bin/python3 -m infra.pg.matrix_models --dryrun               # PASS (18 rows, 28 repos)
```

Rules that follow, so no future agent's pass is unreproducible:
- **Quote the interpreter with the result.** "dry-run PASSES" is not a report; "`/opt/homebrew/bin/python3
  -m … --dryrun` PASSES" is. A bare `python3` is the Homebrew one on this laptop; a bare `python` does
  not exist.
- The dry-runs need **torch only** — transformers is absent from every local interpreter and none of them
  needs it. A dry-run that dies on `import transformers` is a real defect, not an environment quirk.
- **Never pip-install into `.pgvenv`.** Its lack of torch is the control-plane guarantee; the fix for a
  dry-run is the other interpreter, never an install.
- `infra.aws_pg.jobs.noether_sweep` has **no** `--dryrun` (it requires `--out` and loads real weights).
  There is no weight-free local check for it; do not report one.

## The two lanes
**AWS** (4 slots: 32-vCPU G quota ÷ 8 vCPU per `g6e.2xlarge`; types `g6e.2xlarge,g6e.4xlarge` only):
```
python scripts/matrix_launch.py fill --attempt <tag>     # launch queued packs into every free slot
python scripts/matrix_launch.py collect --session S1     # read STATUS markers, mark DONE/FAILED
./infra/aws_pg/pg ps                                     # live instances ($0 when empty)
./infra/aws_pg/pg reconcile                              # exit 1 = failed/stalled, 2 = complete, 0 = in flight
```
`fill` is idempotent and stops at the first capacity failure. **The L40S pool is frequently dry**; that is
not a defect, retry every ~2 min. Instances self-terminate; an EventBridge reaper is the backstop.

**Vast** (Hopper only, 3 h cap per rental, program ceiling `infra/vast/budget.json` = $30):
```
python scripts/matrix_vast.py plan --session S3 --pack 1a_beh+1a_graft
python scripts/matrix_vast.py rent --session S3 --pack 1a_beh+1a_graft --offer <ID>
vastai show instances
```
Pick the offer with the lowest `work=$…` (cost per unit work), not the lowest $/hr. Always
`yes | vastai destroy` (a bare destroy prompts and aborts with exit 0) and re-check `show instances` after
any create — a create that reports failure can still leave a billing ghost. The watchdog daemon
(`cd infra/vast && python3 -u watchdog.py`) enforces bounds; the lead runs it.

## The roster is the single source of truth
`studies/lineage/cross-lineage/results/mendeleev_roster.json` — one record per cell.
```
python scripts/matrix_check.py            # FIRST LINE of every report: run/unrun/parked over all 328 cells
python scripts/matrix_check.py --write-status   # ONLY this regenerates the tracked MENDELEEV_STATUS.md
python scripts/matrix_check.py --launch S2   # refuses if the previous session has no HANDOFF
```
Statuses: NEW, RUNNING, DONE, FAILED, VOID, PARKED. 56 cells are parked: row 4 (no qualifying Blackwell
offer at the $12 cap), rows 7b and 5b (HF licence not accepted on the account — a user action), the 10B
graft (memory). Parked is not skipped: it is reported.

## Folding results
```
python scripts/matrix_verdicts.py --row 2 --pull    # pull metrics, apply the frozen rules, write verdicts
python scripts/matrix_report.py --pull              # pull samples.json, render the sample report
```
Verdicts come ONLY from `infra/pg/matrix_core.py`. Never compute a threshold by hand.

## What to report back (≤ 25 lines unless the brief says otherwise)
1. First line: the roster headline from `matrix_check.py`.
2. What you launched / collected / fixed, one line each.
3. **Anomalies, confounds and warnings** — anything that looks wrong, any gate that fired, any number
   that surprised you. This is the most valuable part of your report; do not omit it to look tidy.
4. What you did NOT do and why.

## Context that saves you time
- Wave-1 jobs were force-killed and everything re-runs, because sample capture (§12.11) landed after they
  started and a record without samples is not quotable.
- All 24 previously-DONE cells were flipped to NEW so the whole matrix comes from one pipeline; each keeps
  `reproduces: [claim ids]`, making them replications of the prior claims.
- An instrument alarm was raised and resolved on 2026-09-03: the blank-image letter readout scores an
  off-format token surface, but accuracies are surface-invariant, so no claim changed. Every letter
  readout now banks both surfaces. Detail: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.
- Known real confound to keep in view: the blank-image shell costs the healthy model 0.158 MMLU accuracy
  versus text-only, about half its above-floor headroom (spec confound 32).
