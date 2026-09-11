# DEPTHOFF — claims record

One line per load-bearing claim, with the artifact that decides it and a status tag. Prose cites the ID. A
claim contradicted by its own artifact is retagged the day it is found (`CLAUDE.md` provenance 2).

Written at freeze, before any rollout. Every row starts **PENDING**.

| id | claim | artifact | status |
|---|---|---|---|
| **O-1** | The released checkpoint reaches at least 90 % pooled success on standard LIBERO under our loop, so the instrument reproduces the released policy's behaviour (published per suite: 98.4 / 100 / 98.0 / 96.6) | `results/verdict.json` `decided.gates.G-instrument` | PENDING |
| **O-2** | Swapping in another task's agentview collapses success below 50 %, so the closed loop is sensitive to what it sees | `decided.gates.G-control` | PENDING |
| **O-3** | The run-to-run noise floor: ON against an identical re-run in the same process, as a discordant count out of the paired episodes | `decided.gates.G-floor` | PENDING |
| **O-4** | ON2's flip rate is below DEPTHANCHOR's cross-instance 7.4 % (4 of 54), because the pairing is same-process | `decided.gates.G-floor` vs `depthanchor/results/loop/*` | PENDING |
| **Z-1** | ZERO (the 36 per-layer scalars forced to 0) took effect: the realized scalar is 0.0 on every call, against ≈0.018 for ON | `loop/*/*/out/metrics.json` `stages.summary.realized_gate_median` | PENDING |
| **Z-2** | Forcing the depth scalars to 0 changes pooled LIBERO success by no more than the frozen 5-point margin, on paired episodes | `decided.arms.ZERO.rule1` | PENDING |
| **Z-3** | Forcing the scalars to 0 flips no more episodes than an identical re-run does | `decided.arms.ZERO.rule2` | PENDING |
| **N-1** | NOGEN emitted no depth block: every call returns an empty grid, so `n_short_grid_calls` equals the call count. **Corrected 2026-09-11 from the first banked episodes** — the pre-registered version read the realized scalar and expected null, but the gate head still computes a value from pooled NON-depth states (NOGEN reports ~0.0179) and simply has no depth positions to multiply. The scalar is therefore not evidence either way; the empty grid is | `loop/*/*/out/rollouts.json` `meta.n_short_grid_calls` vs `meta.calls` | PENDING |
| **N-2** | Not generating the depth block at all changes pooled LIBERO success by no more than the frozen 5-point margin | `decided.arms.NOGEN.rule1` | PENDING |
| **N-3** | Not generating the depth block flips no more episodes than an identical re-run does | `decided.arms.NOGEN.rule2` | PENDING |
| **C-1** | The measured inference cost of the depth block, as a per-call wall-clock ratio **ON2 ÷ NOGEN** on one L40S. **Replaces the 4.4× figure quoted in DEPTHOPEN's SPEC §1, which has no artifact in this lineage.** Quoted against ON2 rather than ON because conditions run ON, ON2, ZERO, NOGEN within each episode and ON absorbs warm-up — the first episode showed ON 47 s against ON2 26 s for bit-identical work | `verdict.json` `latency._depth_cost` (`multiple`, with `ordering_contaminated`) | PENDING |
| **C-2** | On episodes both conditions complete, the removal arms reach success in no more steps than ON, so "no loss" is true of the trajectory and not only of the outcome | `verdict.json` `steps_to_success` | PENDING |
| **P-1** | The design is powered: the deciding half-width is at or below the frozen 5-point margin for each removal arm. If not, the arm reads `underpowered` and **is not** reported as evidence of no effect | `decided.arms.*.rule1.deciding_half_width` | PENDING |
| **P-2** | Pairing is real: every condition has the same paired episode count, and no half-populated episode is included | `verdict.json` `n_paired_episodes`, `dropped_unpaired` | PENDING |

## Claims this study does NOT make, registered at freeze

- That depth is useless to a VLA in general. LIBERO is a tabletop at a fixed camera; a `no_loss` here
  licenses "droppable on LIBERO with this checkpoint" and nothing wider.
- Anything about the DROID or YAM checkpoints, or about LIBERO-plus.
- That ZERO and NOGEN measure the same thing. They do not, and they are never pooled.
- Anything about seed-averaged success. The flow-matching seed is fixed at 0 throughout, which is what
  makes the pairing tight and what removes seed variation from the question.
- That a drop smaller than 5 points is absent. ON sits near ceiling; the study resolves 5 points, not 1.
