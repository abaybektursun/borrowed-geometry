# DEPTHOFF — what the critic reads, and what would make each claim wrong

`CLAUDE.md` requires a different model to read the artifacts before any result is closed. This brief is
written **before the arms' numbers exist**, so it cannot be shaped around them.

Read only artifacts: `studies/depthoff/results/loop/*/*/out/{metrics.json,rollouts.json}` and
`results/verdict.json`. Do **not** take a number from `RESULTS.md`, `CLOSEOUT.md`, `JOURNAL.md` or this
file — those are the things being checked.

## The six things most likely to be wrong

1. **`no_loss` must never be read out of a wide interval.** For each removal arm check
   `decided.arms.<arm>.rule1.deciding_half_width` against `frozen.delta_points` (5.0). If the half-width
   exceeds 5, the verdict must be `underpowered`, and the write-up must **not** call that arm equivalent.
   DEPTHOPEN's three arms and POSTCHECK's base-model cell are the precedents for this exact error.
2. **The per-suite verdict is not a verdict.** Each suite banks 50 paired episodes; at 50 pairs even
   perfect agreement leaves a 7.1-point bound. Confirm that every quoted verdict comes from
   `results/verdict.json` (pooled, n≈200) and **not** from a suite job's own
   `stages.summary.decided`, which is `underpowered` by construction. If the write-up quotes a per-suite
   verdict, that is a finding.
3. **ZERO must have actually taken effect.** Check `stages.summary.realized_gate_median.ZERO` is `0.0`
   and `ON` is ≈0.018 in every suite job. A ZERO arm reporting ~0.018 means `force_gate` did not apply and
   the arm measured nothing.
   **NOGEN is the opposite of what this brief originally said, and the correction is load-bearing.** NOGEN
   also reports ≈0.0179, because the gate head still computes a value from pooled NON-depth states and just
   has no depth positions to multiply it into. So the realized scalar is NOT evidence about NOGEN in either
   direction. The evidence that the depth block is absent is `meta.n_short_grid_calls == meta.calls` — every
   call returned a grid whose length is not 100, i.e. empty — against 0 for ON. Check the write-up uses that
   and not the scalar.
4. **Pairing must be real.** Every entry in `decided.rates` except `BROKEN` must have identical `n`, and
   `n_paired_episodes` must equal that `n`. Check `dropped_unpaired` is either empty or consists of whole
   episodes — a half-populated episode silently included would break every paired interval.
   **And check the five initial states are distinct.** `depthanchor_libero.rollout` selects
   `init_states[episode % len(init_states)]`, so a task shipping fewer than 5 banked states would **wrap and
   silently duplicate** starts rather than fail — inflating the apparent sample without adding information.
   LIBERO ships 50 per task, so this should hold, but verify it from the rows rather than assuming: for each
   task, the 5 episodes' step counts and outcomes under ON should not repeat in the pattern a wrap would
   produce (ep0 == ep5 == ...). This was noticed after the jobs launched, so it is a post-hoc check on the
   artifacts rather than an assertion in the job.
5. **The positive control must have fired.** `gates.G-control.verdict` must be `pass`, i.e. BROKEN ≤ 50 %.
   If BROKEN did not collapse, the closed loop is not sensitive to its input and **every** equivalence
   verdict in the study is cancelled, however clean it looks. Check the write-up says so rather than
   burying it.
6. **The instrument must reproduce a known number.** `gates.G-instrument` reads ON's pooled rate against a
   0.90 floor; the published per-suite rates are 98.4 / 100 / 98.0 / 96.6. An ON rate far below those is
   the instrument, not the depth pathway. Also check ON's per-suite rates individually — a pooled pass
   hiding one collapsed suite would matter.

## The rules, recomputed independently

`decided.*` comes from `infra/pg/depthoff_rules.py`. Recompute at least these by hand from
`rollouts.json` and say whether they agree:

- rule 1 per removal arm: the paired difference, its bootstrap interval, the discordance bound, and which
  branch that combination selects
- rule 2 per removal arm: the discordance gap against the ON-vs-ON2 floor, and whether its interval
  excludes zero
- the ON-vs-ON2 noise floor itself, and whether it is smaller than DEPTHANCHOR's cross-instance 7.4 %
  (4 of 54). It should be — same process, same instance — and if it is **larger**, the pairing is not doing
  what §2 claims and that is a finding
- McNemar's exact p on each discordant table

## What must be stated as a limit, not buried

- **Saturation.** ON is near ceiling, so there are only a couple of points of downward headroom. The study
  can detect a 5-point drop; it cannot detect a 1-point one. Check this is stated.
- **One seed per episode.** The flow-matching seed is fixed at 0 throughout. That is what makes the pairing
  tight, and it also means the study says nothing about seed-averaged success.
- **LIBERO may not need depth.** A tabletop at a fixed camera is not a test of whether depth ever matters.
  `no_loss` here licenses "droppable on LIBERO with this checkpoint", nothing wider. Any sentence
  generalising past that is a finding.
- **ZERO and NOGEN are different operations** and must not be pooled or averaged. Check the write-up keeps
  them separate and explains why (a zeroed-but-present prefix vs an absent one).
- **The measured depth cost is wall-clock on one L40S**, not FLOPs, and it is a per-call median. If the
  write-up quotes it as a general inference multiple, that is over-reach. Separately: if any document still
  quotes the old **4.4×** figure, that number has **no artifact** in this lineage and must be replaced by
  `latency._depth_cost` or deleted.

## Two ways this study could be fooling itself

- **The loop is too easy.** If BROKEN collapses but ZERO and NOGEN do not, the honest reading might still
  be that these tasks are solvable from the wrist camera and proprioception alone, with the agentview image
  barely used either. The check that distinguishes them: BROKEN swaps the agentview only, so if BROKEN
  collapses, the agentview *is* load-bearing and the depth block specifically is not. Confirm that argument
  is made from the artifact and not asserted.
- **Equivalence from a saturated ceiling.** Two conditions both at 100 % are equivalent in a way that
  carries little information. Check `steps_to_success` — if the removal arms reach success in materially
  more steps, "no loss" is true of the outcome and false of the trajectory, and both belong in the
  write-up.
