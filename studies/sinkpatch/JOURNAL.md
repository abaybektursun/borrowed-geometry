# SINKPATCH journal

One entry per milestone: date · what changed · why · what is open. Predictions are written before
unblinding under a `PREDICTIONS` heading. Never backfilled.

## 2026-09-06 · spec drafted, no launches
- Bank layout checked before drafting: the STAGEDIFF trace banks hold content positions 0..4 AFTER the start
  token (`capture`: `idx = p + bos_offset`). The "position-0 shift" of the STAGEDIFF record is the first content
  token (absolute position 1); the start token's state was never banked. Per-position mean norms at layers 4/12/
  20/31 for all seven checkpoints were seen during that check (table in SPEC §0) — P3 is therefore DISCLOSED,
  not held out; P1, P2, P4, P5 were written without any measurement of their quantities.
- Open: `infra/pg/sinkpatch.py`, the job, dry-run, freeze tag, launches.

### PREDICTIONS (copied from SPEC §1, written before any launch)
- P1 R(bos_parent) at H5′ > at H5 on B3 (scored windows); refuted if LIBERO recovers as much as DROID.
- P2 position-0 (start-token) state relative shift orders H4 < H5 < H5′ (band median).
- P3 (disclosed) first-content-token mean-state relative shift from the banks orders H4 < H5 < H5′.
- P4 R(bos_parent) at H4 < 0.25.
- P5 G1 identity passes; R(bos_random) < −0.5 at every hop.
