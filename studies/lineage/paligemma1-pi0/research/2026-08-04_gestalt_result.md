# GESTALT — result (OUTCOME-BLIND TEMPLATE; filled only at unblind, whatever lands)

> Status: TEMPLATE — no cell below is filled before its arm's banked artifact exists. Every
> number cites its artifact (S3 prefix + file + commit). Baseline discipline: no number is
> quoted from prose or logs; the aggregate recomputes from banks.

Spec: `2026-08-04_gestalt_program_spec.md` (frozen @ `1c7ae99`, sha `61e15b65…`).
Journal: `2026-08-04_gestalt_journal.md` (freeze block; FR-1..FR-9; frozen analysis rules;
defect ledger). Sealed predictions: `gestalt_sealed_predictions.json`
(sha256 `4c1b7c91…`, committed at freeze BEFORE any Arm-D artifact).

## Question → Setup → Results (Allen-Zhu register)

**Question.** Do PG1-lineage residual streams carry shape content beyond the second moment
(Arm S); if so, does fine-tuning preserve the shape while behavior floors (Arm D); and does the
one exact geometric object in the fleet — π0's flow-matching field — develop under co-training
and admit a behavior-certified compression (Arm F)?

**Setup.** Splat instrument = MPPCA (rank r=2 frozen at dry-run) + the frozen reconstruction
rule + splat-swap at the residual site; every statistic computed against the moment-matched
Gaussian twin. Sites L9/L14; fidelity = VQAv2 soft-acc on 800 frozen discovery items. Field
probes = training-marginal points on banked LIBERO frames; F1 nulls per FR-3; F2 gate per FR-7.

### Numbered results (one declarative sentence each; caveats after, never woven in)

- **Result 1 (Arm S, site L9).** — *pending unblind*
- **Result 2 (Arm S, site L14 / branch).** — *pending branch*
- **Result 3 (Arm D, π0 vs sealed HIGH).** — *pending branch*
- **Result 4 (Arm D, π0.5 gradation).** — *pending branch*
- **Result 5 (Arm F F1, U3c−U3 at matched step).** — *pending*
- **Result 6 (Arm F F2, the field's Borges ratio).** — *pending*

## Prediction grid (spec §10, 1:1)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | S: real-vs-twin K-curve separation (site 1) | H_shape / H_no-shape | | |
| 2 | S: site 2 replication | same / split | | |
| 3 | D: π0 splat survival vs sealed HIGH prediction | preserved / destroyed / VOID | | |
| 4 | D: π0.5 gradation | graded / not | | |
| 5 | F1: U3c−U3 field diff vs FR-3 nulls | develops / inside band | | |
| 6 | F2: field Borges ratio | ≪1 / ≈1 (both results) | | |
| 7 | riders (boundary-cliffs; deadlock-boundary) | exploratory notes | | |
| 8 | gates + VOIDs fired | enumerated | | |
| 9 | defect ledger count + classes (executor scoreboard) | reported | | |

## Gates ledger (filled as they run; source = each job's metrics.json)

| gate | artifact | outcome |
|---|---|---|
| Offline P1–P4 + F-logic (6 runs; D1–D6 folded) | `results/gestalt_offline6` | PASS, r_frozen=2 |
| ppl anchor (harvest) | `results/gestalt_arm_s/out/harvest_pg1/metrics.json` | |
| P1-at-scale / P2-at-scale / P3-identity (MDE) | `results/gestalt_arm_s/out/mde_s9/metrics.json` | |
| P5 self-swap (field) | `results/gestalt_field*/out/metrics.json` | |
| P4 nonzero-width band (Arm D) | `results/gestalt_diff/out/metrics.json` | |
| P6 sealed predictions predate Arm-D artifacts | git history (freeze `1c7ae99`) | structurally satisfied |

## Artifact registry (figure/number → generating script + inputs; DISCOVERY/CONFIRMATORY tags)

| artifact | script | inputs | tag |
|---|---|---|---|
| `gestalt_s_curve_site9.{png,pdf}` | `jobs/gestalt_figures.py` | `aggregate.json` | |
| `gestalt_s_diff_site9.{png,pdf}` | `jobs/gestalt_figures.py` | `aggregate.json` | |
| `gestalt_f1_steps.{png,pdf}` | `jobs/gestalt_figures.py` | `aggregate.json` | |
| `gestalt_f2_ladder.{png,pdf}` | `jobs/gestalt_figures.py` | `aggregate.json` | |
| `gestalt_d_survival.{png,pdf}` | `jobs/gestalt_figures.py` | `aggregate.json` | |

## What we don't know (filled at closeout)

- *pending*
