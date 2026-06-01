# 2026-04-15T05:28Z — rh_s1337 done, frozen_both_s42 launched

## `exp/A5_frozen_rh_s1337` — COMPLETE

50k steps. Commit `5468f9b` on branch.

**Final eval (step 49999)**:

| L10   | L20   | L30   | L40   | L60   | L80   | L100  | L120  |
|-------|-------|-------|-------|-------|-------|-------|-------|
| 0.031 | 0.044 | 0.311 | 0.357 | 0.427 | 0.442 | 0.455 | 0.474 |

**Best checkpoint** (final_best record): best_L20=0.000 best_L30=0.227 best_L60=0.409 best_avg_ood=0.388.

The model drifted slightly between the best checkpoint (around step ~38-40k) and the final step 49999 eval — L20 went from 0.001 → 0.044, L30 from ~0.23 → 0.311. Late-stage overtraining or local optimization drift. Same pattern appeared in baseline A5 seed 1337 (which had L30=0.303 at 50k, higher than mid-training best). Seed-1337 instability is an optimization artefact both in baseline and frozen-read.

## Four-way frozen-heads comparison (so far)

| run | final L20 | final L30 | final L60 | final L120 | baseline L30 | Δ vs baseline |
|---|---|---|---|---|---|---|
| rh_s42 (done) | 0.000 | 0.146 | 0.338 | 0.433 | 0.137 | +0.009 |
| rh_s1337 (done) | 0.044 | 0.311 | 0.427 | 0.474 | 0.303 | +0.008 |
| wh_s42 (step 48k) | 0.000 | 0.131 | 0.347 | 0.440 | 0.137 | −0.006 |
| wh_s1337 (step 48k) | 0.000 | 0.313 | 0.421 | 0.475 | 0.303 | +0.010 |

**Δ range across all four single-head freezes: [−0.006, +0.010] on L30.** Within any reasonable seed variance estimate. **Both NTM heads are vestigial in A5.**

## `exp/A5_frozen_both_s42` — LAUNCHED

Claimed a free slot (rh_s1337 finished, slot open). Freshly branched from `exp/A5_frozen_wh_s42` with `freeze_read_head: true` added alongside `freeze_write_head: true`. Both heads frozen at random init.

- Worktree: `ubuntu@192.222.50.115:~/bg-both-42`
- tmux: `A5_frozen_both_s42`
- ETA: ~3.5 h under 3-way contention (wh_s42 + wh_s1337 still running, both near step 50k — they'll finish in ~5 min and contention will briefly drop to 1-way until frozen_both also loads Gemma)
- Branch: `exp/A5_frozen_both_s42` @ f118c51

**Falsifier prediction**: if frozen-both ALSO reproduces baseline A5 length gen, the NTM memory apparatus is entirely vestigial. If frozen-both fails (stuck on training range or no OOD gen), one of the heads was load-bearing after all, just redundantly with the other head.

## Still running

- wh_s42 (~step 49764, final eval imminent, finishes in ~1 min from 05:25Z = ~05:26Z already)
- wh_s1337 (~step 49968, finishes within 30 seconds of 05:25Z)
- A5_frozen_both_s42 (just launched, loading Gemma weights)

GPU was 35 GB / 98% at 05:25Z (already dropping from 54 GB as rh_s1337 freed its memory).

## Next wakeup

1200s (20 min) — frozen_both should be at ~step 4000-5000 by then (first or second eval), wh_s42/wh_s1337 should be fully finished, GPU should have stabilised to 3-way contention again. Verify no OOM on the new launch and commit any pending results.
