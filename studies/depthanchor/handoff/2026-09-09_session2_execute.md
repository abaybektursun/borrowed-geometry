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

## The rest, as they landed

| cell | prefix | outcome |
|---|---|---|
| loop | `loop/10/2` | C-const, C-far, C-fresh, C-near, C-normal, C-stale 10/10; C-shuffle 9/10. Three steps in the whole suite had no aimed cells and were counted. |
| ungated | `ungated/1` | EXPLORATORY (SPEC §14): gate forced to 1.0 on all 4,440 calls, shuffle ratio 0.001153 against its own margin 0.1153 — 1.33× the trained-gate ratio, not 55×. Label still H_epi. |
| figures | `figures/1` | exit 1 — matplotlib refused a −1.1e-16 error bar at a rate of exactly 1.0. Fixed at the source. |
| figures | `figures/2` | F1–F9 and the gallery, on a g5.xlarge. |

## Where it ended

**H_epi, closed.** `CLOSEOUT.md` has the answer, `results/RESULTS.md` every number with its artifact,
`results/INSTRUMENTS.md` what each instrument is against. The claims record has no PLANNED rows left. The
critic pass (a different model) is in the journal at 2026-09-09 09:40Z with its findings and dispositions.

## Unrun and parked

- Nothing pre-registered is unrun. §9.2's human sample check was folded into the instrument document and the
  banked samples rather than run as its own cell.
- The contrast session draws F1, F2, F3, F5 and F6 in-session and cannot draw F4, F7, F8 or F9 — it has no
  VQ-VAE loaded for the decoded strips and no loop artifacts yet. `figures/2` draws all nine.
- The critic pass is done (a different model, twelve findings, two defects fixed). Its findings and their
  dispositions are in the journal under 2026-09-09 09:40Z.

## To reproduce any of it

```bash
# the offline gate, no GPU, no weights: every rule against planted physics, all five branches
./.pgvenv/bin/python -m infra.aws_pg.jobs.depthanchor_dryrun --out /tmp/da_dryrun

# regenerate the result document and the consolidated verdict from the banked artifacts
./.pgvenv/bin/python scripts/depthanchor_report.py --work /tmp/da_report

# redraw every figure (needs only the depth references, so a g5.xlarge)
bash scripts/depthanchor_launch.sh figures 3
```

Every session refuses to launch unless `preflight/14`'s verdict says ready, and takes its CUDA-graph
setting, its per-cell frame count and its budget from that preflight's own latency measurement.

## What a reader should check first

`results/contrast/1/out/aggregate.json` `power`: the paired intervals' half-widths against the
depth-ablation ceiling. That one block decides whether H_epi is a result or an absence, and it is the
number the whole design exists to produce.
