# DEPTHOFF — can the released policy's depth pathway be switched off at inference?

**Written before any number exists.** Frozen at tag `depthoff-freeze-1`. The decision rules are code
(`infra/pg/depthoff_rules.py`), gated on planted numbers in both directions before the first rollout.

## 0. The question, and why it is not already answered

DEPTHANCHOR established that `MolmoAct2-Think-LIBERO`'s action expert does not read its depth grid:
shuffling all 100 cells moves the action by 0.000868 of what swapping the image does, against a frozen
margin of 0.11. That is an **open-loop** statement about action deltas. The obvious next question — does
the policy still *complete tasks* with the depth pathway switched off — was never measured.

What exists, and why each is not the answer:

| prior cell | what it measured | why it does not answer this |
|---|---|---|
| DEPTHANCHOR `loop/*` C-normal | 40/40 closed loop | reference only; no removal arm |
| DEPTHANCHOR `loop/*` C-shuffle | 39/40 | shuffle, not removal. Offline, removal moves the action **73×** more than shuffle (0.0637 vs 0.000868 of the RGB ceiling), so shuffle's null says nothing about removal |
| DEPTHANCHOR offline `gate0` | removal moves the action 1.66× the seed floor | action delta, not task success |
| POSTCHECK P3 | same, on rendered frames | SPEC §7 excluded closed-loop episode counts by design |
| DEPTHOPEN r4 | our own trained arms, 0/200 | arms cannot do the task; says nothing about the release |

DEPTHANCHOR states its own limit plainly: *"Four suites at ceiling can only refuse a collapse: a Wilson
interval separates from 10/10 at 4/10 per suite and 32/40 pooled."* At 40 episodes the resolution is about
±20 points. This study exists because that is not good enough to say "no loss", and because DEPTHANCHOR
measured a **run-to-run flip rate of 4 of 54 rollouts (7.4 % [2.9, 17.6])** on two runs of the *identical*
configuration — a noise floor that any equivalence claim must clear.

**Decision named.** If the policy completes as many tasks with the depth pathway off as on, then the depth
block can be dropped at inference: a deployment change, with a measured latency saving. If it completes
fewer, the pathway is load-bearing for behaviour despite contributing almost nothing to the action delta,
which is the more interesting result and contradicts nothing we have published.

## 1. Conditions

All on `allenai/MolmoAct2-Think-LIBERO` at revision `593d25fcd3150e38eb05812fc3f9adb02927ec83`, the
released weights, unmodified except where a condition says otherwise. Standard LIBERO, not LIBERO-plus.

| condition | what changes | what it is for |
|---|---|---|
| **ON** | nothing — the released deployment path (`enable_adaptive_depth=True`, cache threaded) | the reference, and the instrument check against the published rates |
| **ON2** | nothing; a second identical run | **the noise floor.** The null every removal arm is compared against. Without it, GPU nondeterminism is indistinguishable from an effect |
| **ZERO** | the 36 per-layer depth scalars forced to 0.0 (`actor.force_gate(0.0)`) | the *matched* removal: the depth token positions stay in the sequence carrying nothing. Sequence structure is unchanged, so only depth content is removed |
| **NOGEN** | `enable_depth_reasoning=False` — no depth block generated at all | the *deployment* removal: this is what a user would actually ship, and the only one that saves compute |
| **BROKEN** | the agentview image replaced by another task's frame, depth pathway normal | **positive control.** If the closed loop does not collapse here, it is not sensitive to its input and every equivalence verdict below is cancelled |

ZERO and NOGEN are **not** the same operation and are not pooled. DEPTHOPEN measured them differing by
2.3× in action delta on an ungated arm; a zeroed-but-present prefix perturbs the expert more than an absent
one. Reporting only one would hide that.

## 2. Sampling and pairing

4 suites × 10 tasks × **5 initial states** (the suites' own banked init states 0–4) = **200 episodes per
condition**, pooled. One instance per suite. BROKEN runs on `libero_object` init state 0 only, 10 episodes.

Pairing is the design: every condition sees the **same** task, the **same** initial state, and the **same**
flow-matching seed (the actor's `manual_seed(0)`, which is already what every DEPTHANCHOR call used). An
episode is one paired unit across conditions. Every comparison is within-pair. Pairing needs no margin,
which is the lesson DEPTHOPEN paid for.

Horizons and settle steps are DEPTHANCHOR's, unchanged: 220 steps for spatial/object/goal, 520 for
`libero_10`, 10 no-op settle steps. The 180° render transform is read from the banked orientation artifact,
never defaulted.

## 3. Readouts

- **R1 success rate** per condition, Wilson interval, pooled and per suite.
- **R2 paired difference** rate(ON) − rate(X) for X in {ON2, ZERO, NOGEN}, with a paired bootstrap 95 %
  interval over episodes (10,000 resamples, episodes as the unit).
- **R3 discordance** — the count of episodes where ON and X disagree, split into ON-only-success and
  X-only-success, with McNemar's exact test.
- **R4 latency** — median seconds per model call and per episode, per condition. NOGEN minus ON is the
  measured inference saving, the number this lineage has been quoting without an artifact.
- **R5 steps to success** on the pairs both complete — a secondary check that "success" is not hiding a
  degraded trajectory.

## 4. Frozen decision rules

Implemented in `infra/pg/depthoff_rules.py`. Each has a floor, a ceiling and a cannot-decide branch.

**G-instrument (runs first, blocks everything).** ON's pooled rate must be ≥ **0.90**. The published
per-suite rates are 98.4 / 100 / 98.0 / 96.6. Below 0.90 → `broken`, and no other rule is read.

**G-control.** BROKEN's rate must be ≤ **0.50**. Above it → `insensitive`, and every equivalence verdict is
cancelled. This is the registered input that makes the equivalence claim fail.

**G-floor.** ON vs ON2 discordance is the noise floor `d_null`. It is reported, not gated — but rule 1 may
not call a difference real unless it exceeds `d_null`.

**Rule 1 — the rate, per removal arm.** δ = **5 points**, frozen. Let `[lo, hi]` be the paired bootstrap
interval on rate(ON) − rate(X) in points.
- `no_loss` if `hi < δ` **and** `lo > −δ` **and** the half-width ≤ δ.
- `loss` if `lo > +δ`.
- `gain` if `hi < −δ`.
- `underpowered` if the half-width > δ. **An interval wider than the margin can never return `no_loss`.**
  This is the clause that stops an equivalence claim being read out of a wide interval — the same error
  DEPTHOPEN's room clause caught in its ratio rule.

Why δ = 5 points: DEPTHANCHOR's own run-to-run flip rate was 7.4 % on unfixed conditions, and a drop from
~98 % to ~93 % would be a real regression a deployer would care about. δ is frozen before any rollout and
is not revisited.

**Power, computed before the run.** With paired binary outcomes the interval half-width is
`1.96 × 100 × sqrt(d) / n` points, where `d` is the discordant count. At n = 200:

| discordant of 200 | half-width | can it decide δ = 5? |
|---|---|---|
| 0 (bootstrap degenerate → discordance bound) | 1.89 | yes |
| 5 | 2.19 | yes |
| 15 | 3.80 | yes |
| 25 | 4.90 | yes, barely |
| 30 | 5.37 | **no** |

So 200 paired episodes decides the question up to a flip rate of about **13 %**. DEPTHANCHOR measured
7.4 % [2.9, 17.6] — comfortable at the point estimate, **not** at the upper end of its interval. Two things
follow, both registered here:

1. ON and ON2 run in the **same process on the same instance**, where DEPTHANCHOR's 7.4 % was measured
   *across* instances. Same-process determinism should put `d_null` below that, and ON2 measures it rather
   than assuming it.
2. **Pre-registered extension, takeable once.** If rule 1 returns `underpowered` for either removal arm,
   the study extends to initial states 5–9 (400 paired episodes, covering a flip rate to 26 %) and re-reads
   once. This is written before any number exists; it is not a response to a result. Any further extension
   would be an exploratory deviation and would be dated and labelled as one.

**Pre-registered contingency if a suite cannot be launched** (written 2026-09-10 while `libero_10` was still
retrying against `InsufficientInstanceCapacity`, before any result existed). Power by pooled episode count:

| pooled pairs | bound at 0 discordant | max discordant still powered |
|---|---|---|
| 50 (one suite) | 7.14 pts | **none — cannot decide at all** |
| 100 (two suites) | 3.70 pts | 6 (6.0 %) |
| 150 (three suites) | 2.50 pts | 14 (9.3 %) |
| 200 (four suites) | 1.88 pts | 26 (13.0 %) |

So the question is still decidable on **three** suites provided discordance stays under about 9 %, and on two
provided it stays under 6 %. If `libero_10` never gets capacity the study reports on the suites it has and
states the missing one as a scope limit — `libero_10` is the long-horizon suite and the one where depth is
most plausibly load-bearing, so its absence weakens the claim in a specific, nameable direction rather than
uniformly. It is recorded as cancelled with its reason, never dropped silently. The pooled verdict is not
read below 100 pairs.

**Rule 2 — the flip floor.** `real_effect` only if the bootstrap interval on `d_test − d_null` excludes 0.
If ON-vs-ZERO disagrees no more often than ON-vs-ON2 does, the manipulation changes outcomes no more than
re-running the same configuration does, which is the strongest available form of "no loss".

**Rule 3 — the verdict.** `no_loss` requires rule 1 `no_loss` **and** rule 2 `no real effect` **and**
G-control passing. Anything else reports its own branch verbatim. `underpowered` is never written as
"confirmed no effect" — POSTCHECK's base-model cell and DEPTHOPEN's three arms are the precedents.

## 5. Threats, and what is done about each

| threat | why it bites | control |
|---|---|---|
| the suites are saturated, so a ceiling hides a drop | 98 % leaves 2 points of headroom downward only | δ is 5 points and the interval must be tight enough to see it; `underpowered` fires otherwise |
| GPU nondeterminism looks like an effect | DEPTHANCHOR saw 7.4 % flips on identical runs | ON2, measured in the same job, same session, same weights |
| NOGEN changes sequence structure, not just depth | the expert sees a shorter prompt | ZERO is the matched arm; the two are reported separately and never pooled |
| LIBERO does not require depth | a tabletop at a fixed camera may not need geometry | stated as scope. This study cannot say depth is useless in general, only that it is droppable **on LIBERO with this checkpoint** |
| the closed loop is insensitive to everything | would make every null trivial | BROKEN, and G-control cancels the study if it passes |
| success is binary and coarse | a policy could succeed more slowly | R5 steps-to-success on concordant pairs |

## 6. Scope, stated before the result

One checkpoint, standard LIBERO, 200 episodes per condition, one seed per episode. No claim about DROID or
YAM checkpoints, about LIBERO-plus, or about depth reasoning in VLAs generally. The published comparison is
against the released rates, not against our own trained arms, which cannot do the task.

## 7. Runbook

1. Offline dry run — the whole pipeline minus the model forward, green locally.
2. `depthoff-freeze-1` tagged with the rules and their planted-number tests passing.
3. One job per suite, 4 in parallel. `libero_object`'s job also runs BROKEN.
4. G-instrument read first, from ON alone. If it fails, stop and fix the instrument.
5. Fill the grid, run the rules, draw the figures.
6. A different model reads the artifacts before anything is written.
7. Write-up, then the claims record.

## 8. Budget

~50 s per rollout measured by DEPTHANCHOR's closed loop (280 rollouts in 3–5 GPU-hours). 200 rollouts per
suite instance ≈ 2.8 h, plus BROKEN's 10. Four `g6e.2xlarge` in parallel ≈ **12 GPU-hours**. Capacity, not
cost, is the binding constraint — every DEPTHOPEN launch in its second half needed a retry loop.
