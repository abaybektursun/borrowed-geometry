# Session 2 — execution, freeze, unblinding

What ran, what it said, what is still moving, and the exact next command. Numbers here are pointers; the
artifacts are the record and `results/RESULTS.md` is generated from them.

## Cells run

| cell | prefix | outcome |
|---|---|---|
| preflight | `preflight/11` | exit 1 in `g0` — CUDA illegal memory access on the first graph-enabled call after the latency stage's graph/eager alternation (A17). Its latency stage is the artifact A17 cites. |
| preflight | `preflight/12` | exit 0, `ready_for_gates`, loop 1/5 — and its polarity stage exposed the vertical mirror (A18). |
| preflight | `preflight/13` | exit 1 on the alignment gate's horizontal clause (A19). Its loop stage swept all four render transforms: **5/5 at 180°**, 1/5, 1/5, 0/5. |
| preflight | `preflight/14` | **green** — `ready_for_gates` and `ready_for_loop`, no blockers. The prefix every session read. |
| gates | `gates/1` | **frozen** `m` = 0.11022475826579249 at 2026-09-09T07:37:42Z, tag `depthanchor-freeze-1`. G4a pass 24.09, G4b reduced 1.66, rule 1 `read` = false. |
| contrast | `contrast/1` | **unblinded**: label **H_epi**, `m_matches_frozen` true, cross-session 120/120 identical grids. |
| loop | `loop/spatial/1` | all 7 arms 10/10. |
| loop | `loop/object/1` | all 7 arms 10/10. |
| loop | `loop/goal/1` | exit 1 at rollout 54 — the model closed its depth block after 99 codes. Kept: its 54 rollouts are the reproducibility measurement against `goal/2`. |
| loop | `loop/goal/2` | C-normal, C-shuffle, C-far, C-near 10/10; C-const, C-fresh, C-stale 9/10. |
| loop | `loop/10/1` | exit 1 at rollout 54 — a state where neither the predicted path nor the end-effector projects into the image. |

## Still moving when this was written

- `loop/10/2` — the long-horizon suite, re-run with the no-target-cells guard. ~95 min.
- `ungated/1` — the EXPLORATORY cell with the depth gate forced to 1.0 (SPEC §6's dated addendum, not
  pre-registered, cannot change the label). Queued behind G-instance capacity.

## Unrun and parked

- Nothing pre-registered is unrun. §9.2's human sample check was folded into the instrument document and the
  banked samples rather than run as its own cell.
- `figures/1` waits on `loop/10/2` for F7–F9; the contrast session has already drawn F1, F2, F3, F5, F6.
- The critic pass is done (a different model, twelve findings, two defects fixed). Its findings and their
  dispositions are in the journal under 2026-09-09 09:40Z.

## The next commands, in order

```bash
# 1. when loop/10/2 and ungated/1 are terminal
bash scripts/depthanchor_pull.sh results/depthanchor/loop/10/2 loop/10/2
bash scripts/depthanchor_pull.sh results/depthanchor/ungated/1 ungated/1

# 2. redraw every figure from the banked artifacts (F1-F9 + the gallery)
bash scripts/depthanchor_launch.sh figures 1

# 3. regenerate the result document and the consolidated verdict
./.pgvenv/bin/python scripts/depthanchor_report.py --work /tmp/da_report

# 4. the closeout, and the exploratory addendum written as one
```

## What a reader should check first

`results/contrast/1/out/aggregate.json` `power`: the paired intervals' half-widths against the
depth-ablation ceiling. That one block decides whether H_epi is a result or an absence, and it is the
number the whole design exists to produce.
