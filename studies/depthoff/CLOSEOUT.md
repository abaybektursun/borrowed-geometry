# DEPTHOFF — closeout

**The answer: `MolmoAct2-Think-LIBERO` completes just as many LIBERO tasks with its depth block switched off
entirely — 195 of 200 against 194 of 200 — and that saves 54.5 % of per-call inference time.** On 200
episodes paired by task, initial state and seed, not generating the depth block moves the success rate by
**−0.50 points [−3.50, +2.50]**, inside the frozen 5-point margin, and flips no more episodes than re-running
the identical configuration does (9 against the floor's 6, McNemar p = 1.000). The pre-registered rule
returns **`no_loss`**, and that verdict is robust: **none** of the 200 episodes, flipped individually, would
change it.

**The loop is not blind, which is what makes that non-vacuous.** Swapping another task's image into the same
policy on the same episodes takes it from 194/200 to **0/10**. So the camera image is decisively load-bearing
and the depth block built from it is not. Same loop, same episodes: corrupt the image and success collapses;
delete the depth block and success is unchanged.

**But "switched off" has to mean not generated.** Forcing the 36 per-layer scalars to zero while still
generating the block costs **2.1392 s/call against ON's 2.1571** — no saving at all — and it is the *worse*
condition on every axis: 191/200, 13 flipped episodes against the floor's 6, and a median **+8 steps** to
reach success. Its verdict is **`inconclusive`**, not equivalent.

## What was run

Five conditions on the released checkpoint at revision `593d25fcd3150e38eb05812fc3f9adb02927ec83`, standard
LIBERO, 4 suites × 10 tasks × 5 banked initial states = **200 paired episodes**, every condition on the same
task, the same initial state and the same flow-matching seed, all run back to back in one process.

| condition | what changes | success | s/call |
|---|---|---|---|
| **ON** | nothing — the released deployment path | **194/200 (97.0 %)** [93.6, 98.6] | 2.1763 |
| **ON2** | the same path again — the noise floor | 196/200 (98.0 %) | 2.1571 |
| **ZERO** | the 36 per-layer depth scalars forced to 0; block still generated | 191/200 (95.5 %) | 2.1392 |
| **NOGEN** | `enable_depth_reasoning=False` — no block generated | **195/200 (97.5 %)** [94.3, 98.9] | **0.9803** |
| **BROKEN** | another task's agentview image — positive control | **0/10 (0.0 %)** | — |

ON's 97.0 % sits against the released per-suite figures 98.4 / 100 / 98.0 / 96.6; per suite ours are
98 / 100 / 96 / 94 %, so the instrument reproduces the released policy and no suite collapsed.

## The frozen rules, and what they returned

| arm | ON − arm | 95 % interval | half-width | discordant | rule 1 | rule 2 | **verdict** | single flips that would change it |
|---|---|---|---|---|---|---|---|---|
| **NOGEN** | −0.50 pts | [−3.50, +2.50] | 3.00 | 9/200 (p = 1.000) | `no_loss` | `within_noise_floor` | **`no_loss`** | **0 of 200** |
| **ZERO** | +1.50 pts | [−2.00, **+5.00**] | 3.50 | 13/200 (p = 0.581) | `inconclusive` | `real_effect` | **`inconclusive`** | 9 of 200 |

ZERO's upper bound lands *exactly* on the 5-point margin, so the rule cannot call it equivalent. The critic
established what that knife-edge is and is not: it is **not** a bootstrap artefact — the exact 97.5th
percentile is deterministic given the discordance counts (8 ON-only, 5 ZERO-only, n = 200 puts it at diff = 10,
i.e. 5.0 points), reproduced at 2,000,000 resamples across 500 seeds — but it **is** movable by a single
episode: one fewer ON-only win and the bound is 4.50 and the verdict is `no_loss`. So ZERO's ambiguity is a
property of the data, not of the RNG, and it is reported as fragile rather than resolved.

**Rule 3's strict branch was not amended.** Before unblinding I predicted this branch might be too strict,
tested it, and left it alone. It then fired on ZERO. Amending it after seeing which branch an arm landed in is
the post-hoc shaping the freeze exists to prevent, so the frozen label stands and both components are reported
beside it: ZERO is equivalent on the rate within the margin *and* distinguishable from a re-run on individual
episode flips.

## Three things the study found that it was not looking for

**1. Silencing and removing are different operations, and only one is useful.** ZERO keeps the depth
positions in the sequence carrying nothing; NOGEN emits no block. ZERO costs the same as ON (no compute saved)
and perturbs behaviour more — 13 flips against 9, +8 median steps against 0, and the worse rate. This
replicates DEPTHOPEN's *offline* finding that a zeroed-but-present prefix perturbs the action expert more than
an absent one (0.022 against 0.0094 in action deltas), now at the behavioural level on a different checkpoint.
It is why SPEC §1 refused to pool these two arms, and the refusal earned its keep.

**2. The depth pathway changes how the policy moves, not whether it finishes.** Against the matched
re-run null, ZERO moves the trajectory a median **+8 steps [6, 9]** and NOGEN **+2 [1, 3]** — both intervals
exclude zero. So the instrument *can* see the depth pathway; it just does not see it in the outcome. This is
the sharper statement, and it is only available because the readout was registered mid-run while success was
still a complete tie — every condition level and zero discordant pairs at that point, recorded in
`JOURNAL.md` at the time — so it cannot have been shaped around an outcome.

**3. Every loss was a timeout, not a mistake.** Of the episodes where ON succeeded and an arm did not: ZERO
**8 of 8**, NOGEN **4 of 4**, and even the identical re-run **2 of 2** hit the step cap. Removing depth makes
the policy slower and occasionally slow enough to miss the horizon. That is a mechanism, not a shrug — and it
is why the trajectory finding and the outcome finding are consistent rather than in tension.

## The cost number, which this lineage has been asserting without an artifact

DEPTHOPEN's SPEC §1 quotes a **4.4×** inference cost for depth on this model. I traced it: there is **no
artifact behind it anywhere in this lineage**. Measured here, per action call, median wall clock on one L40S:

| condition | s/call | |
|---|---|---|
| ON2 (depth on) | 2.1571 | |
| ZERO (generated, silenced) | 2.1392 | **no saving** |
| NOGEN (not generated) | **0.9803** | **2.20× cheaper, 54.5 % saved** |

So the real figure is **2.20×**, about half the asserted 4.4×. Quoted against ON2 rather than ON because ON
runs first in every episode; at this sample size the choice is inconsequential (ON gives 2.22×, and a paired
Wilcoxon on per-episode ON-vs-ON2 seconds/call gives p = 0.97, no detectable warm-up). Wall clock on one GPU,
not FLOPs.

## What this licenses, and what it does not

**It licenses** a deployment change on LIBERO with this checkpoint: set `enable_depth_reasoning=False` at
inference, keep the task success you had, halve the per-call cost. And it licenses the mechanistic reading
DEPTHANCHOR and POSTCHECK could only reach in action-delta terms — the depth grid this model emits is not
load-bearing for its behaviour — now in the currency a practitioner cares about, completed tasks.

**It does not license** any claim that depth is useless to a policy in general. LIBERO is a tabletop at a
fixed camera. Nothing here tests a task whose solution requires 3-D geometry — occlusion, containers, reaching
past an obstacle — and the honest reading of BROKEN's collapse is that the *camera image* is load-bearing while
the depth block distilled from it is not, on these tasks. Whether depth would matter where geometry is
required is untested and is a different experiment.

## Limits, stated rather than buried

- **Saturation.** ON sits near ceiling with only ~3 points of downward headroom. The study resolves a 5-point
  drop; it cannot resolve a 1-point one.
- **One seed per episode.** The flow-matching seed is fixed at 0 throughout. That is what makes the pairing
  tight and it means nothing here speaks to seed-averaged success.
- **ZERO is unresolved, not equivalent.** Nine of 200 episodes separate `inconclusive` from `no_loss`.
- **The noise floor is real.** An identical re-run flips 6 of 200 episodes (3.0 %) on the outcome, and
  reproduces ON's step count exactly in only **88 of 200** pairs (44 %; median difference 1 step, largest
  281). The loop is outcome-stable and path-unstable. An early claim that it was bit-deterministic was drawn
  from a single episode and is retracted in `JOURNAL.md`.
- **`libero_10` is the weakest suite** (ON 47/50) and the one where a long horizon gives a slower policy most
  room to time out. ZERO's losses concentrate there (4 of its 8).
- **Per-suite verdicts are not verdicts.** At 50 pairs even perfect agreement leaves a 7.1-point bound, wider
  than the margin. Only the pooled 200 decides. Three of the four suite jobs report `cancelled_control` rather
  than `underpowered` in their own summaries, because the positive control ran only in `libero_object`; no
  published number quotes a per-suite verdict.

## Provenance

Frozen at `depthoff-freeze-1` before any rollout, with the decision rules as code
(`infra/pg/depthoff_rules.py`) and 21 planted cases forcing every branch in both directions. Every number
above appears in `results/verdict.json`, generated from the banked rows by `scripts/depthoff_report.py`;
`results/RESULTS.md` and all five figures are generated from that file and nothing is hand-entered.

An independent model recomputed all eight items of `handoff/critic_prompt.md` from `rollouts.json` with its
own code, and additionally re-ran `depthoff_rules.decide()` on its own independently-built outcome arrays,
reproducing `verdict.json`'s entire `decided` dict with full dict equality. It confirmed every number and
raised three findings, all three adopted above: claim C-2 was false as worded for ZERO and is now split by
arm; the one-episode fragility of ZERO's verdict was nowhere stated and is now measured (`P-3`); and the
inferential limit of the positive control was being used as a bare gate rather than argued, and is now argued
explicitly in `RESULTS.md` and in this document.

Cost: about **7 GPU-hours** over 2 wall-clock hours on 4 × `g6e.2xlarge`, 810 rollouts. The binding
constraint was g6e **capacity**, not money — the first launch was refused on all types.
