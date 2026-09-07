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

## 2026-09-07 04:15Z · freeze and first launch
- Dry-runs green: `python -m infra.pg.sinkpatch` (identity exact; the hook writes only the named position; the all-position
  all-layer patch reproduces the parent's last-layer residual; planted bias recovered; temperature grid) and
  `python -m infra.aws_pg.jobs.sinkpatch_hop --dryrun` (metrics / per_item / samples for all 14 arms × 2 readouts, G1 and G3
  stamped). Pre-tag edit: G0 tolerance two items (SPEC §15.2).
- Tag `sinkpatch-freeze-1` = `d14d6da9` on commit `8086b574` at 04:15Z. Launch of `results/stagediff/w7/sink-H5p/1` started
  04:15Z through `stagediff_launch.sh w7 1` (W7_HOPS=H5p); H5 and H4 follow once H5p's metrics.json shows G0/G1.
- Direction 2 run (`scripts/sinkpatch_banks.py` → `results/review/bank_shift.json`), read against P3 (disclosed): band-median
  relative shift of the mean FIRST-CONTENT-TOKEN state — H1 0.99 (the sink leaves the first token when the start token
  arrives: norm ratio 0.02, massive fraction 1.00 → 0.00), H2 0.19, H3 0.75, **H4 1.56**, H5 0.24, **H5′ 0.97**; positions
  1..4 move 0.10–0.36 at every hop. **P3 REFUTED**: the insulated hop moved the first-content-token state most, LIBERO
  least; the ordering is H5 < H5′ < H4, not H4 < H5 < H5′. The "massive fraction" at that position rises 0.05 → 0.10 (H4)
  → 0.11 / 0.12 (H5 / H5′). The start-token state itself is still unmeasured (P2 waits for the cells).
