# DEPTHOPEN — what the critic reads, and what would make each claim wrong

`CLAUDE.md` requires that a different model read the artifacts before any result is closed. This is the
brief for that pass. It is written **before** the arms' numbers exist, so it cannot be shaped around them.

Read only artifacts: `studies/depthopen/results/**/out/metrics.json` and the JSON beside them. Do not take a
number from `RESULTS.md`, `JOURNAL.md`, or this file — those are the things being checked.

## The five things most likely to be wrong

1. **The margin is per arm, and it must be.** Rule 1 compares each arm's shuffle ÷ RGB-ceiling against
   **that arm's own** `m` (95th percentile over frames of seed floor ÷ ceiling), never against DEPTHANCHOR's
   frozen 0.11. Check `stages.r2.m` differs between arms and that `decided.reads.<arm>.m_arm` equals the
   arm's own. A shared margin would make a reading arm and an inert one look alike.
2. **"No room" must not be read as "does not read".** For each arm check
   `stages.r2.ratio_to_seed_floor.remove.point` against 3. If it is below 3, rule 1 must say `no room`, and
   the write-up must not call that arm inert. POSTCHECK's base-model cell is the precedent.
3. **G-inject.** `stages.r2.g0_max` must be under 1e-4 for every arm. If identity replay does not reproduce
   the arm's own action, every ratio in that arm's row is measuring the injection path rather than the edit.
4. **The gate numbers must come from the arm's own export, not from the release.** `stages.r1` should report
   `n_layers` 36, and `init_bias_declared` must match that arm's row in SPEC §2 (−4.0 for A0 and A2, 0.0 for A1 and A3). **A4 has no gate at all**, so its R1 must report `present: false` and zero gate tensors — an A4 row carrying a bias would mean the flag did not take. An arm whose R1 reports the released checkpoint's 0.018 sigmoid would mean the readout read the
   wrong checkpoint.
5. **Equal budget.** Every arm's `stages.train` must show the same `steps`, `device_batch_size`,
   `global_batch_size` and `seed`. §2 is an equal-steps, equal-data, equal-seed comparison; a difference
   there invalidates every contrast, including H_open.

## The rules, recomputed independently

`decided.*` in `verdict.json` is computed by `infra/pg/depthopen_rules.py`. Recompute at least these by hand
from the artifacts and say whether they agree:

- rule 1 per arm: point above `m`, interval excluding `m`, removal ÷ floor above 3
- rule 2: does the reported clause follow from the per-arm verdicts
- rule 3, if it ran: the Newcombe interval on the camera difference, the banked run-to-run flip rate from
  `r5/released/camera/{1,2}`, and the standard-LIBERO gap in points

## What must be stated as a limit, not buried

- **Scale.** `steps × device_batch_size` samples per arm against the release's 10k × 32 = 320,000. The
  results document must carry the measured ratio, and no arm may be compared with the released checkpoint.
- **One seed.** §2 allows two if timing permits. If only one ran, §8's threat "arm differences may be seed
  noise" must appear in the write-up.
- **A6.** Two SPEC clauses were replaced by realized-update readings (the loss is unreadable with W&B off;
  the FSDP gradient hooks never fire). Check that both replacements are described where the gate results
  are, not only in the journal.
- **A5.** Every sample carries the depth prefix (`--style_robot_action=0.0`), which is not the makers'
  published mix. It applies to all arms identically; check that it is stated.

## Two ways this study could be fooling itself

- **The gate opens but nothing downstream changes.** R1 says the gate is open, R3 says attention lands on
  the depth positions, and R2 still says the action does not move. That is a real and interesting outcome —
  POSTCHECK measured exactly it on the released checkpoint — but it must not be written as "the channel is
  open" without R2's number beside it.
- **A0 reads too.** If the control also reads the grid at our scale, the released checkpoint's inertness is a
  property of their training scale or data rather than of the architecture, and §6 rule 2's own branch says
  so. Check that the write-up takes that branch rather than the H_open headline.
