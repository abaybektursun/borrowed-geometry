# 2026-04-15T03:53Z — primary-agent status, smooth-sharp negative result

## TL;DR

**The smooth γ,β reparameterization does NOT fix A5/1337's L30 outlier.**

Both runs are at step 26000 / 50000 (52%). Seed 42 lands on the good cluster
at L30 ~0.146. Seed 1337 tracks the original A5/1337 trajectory toward
L30 ~0.28. The clamp boundary was not the cause of the bimodal seed
variance.

| step | s42 (smooth) L30 | s1337 (smooth) L30 | s1337 ORIGINAL (clamp) L30 |
|---|---|---|---|
| 18000 | 0.151 | 0.248 | ~0.25 |
| 20000 | 0.156 | 0.268 | ~0.27 |
| 22000 | 0.149 | 0.268 | ~0.27 |
| 24000 | 0.146 | 0.260 | — |
| 26000 | 0.146 | 0.282 | ~0.28 |

s42-smooth tracks A5/42 original; s1337-smooth tracks A5/1337 original.
The reparameterization is a no-op for the trajectory difference.

## Interpretation

A5's seed variance is **optimization variance**, not numerical
instability:

- The seeds find different local optima of the same training loss
  (both reach L20≈0.000 in-distribution).
- One basin (seeds 42, 99, smooth_42) has length-generalizing
  addressing (L30 ~0.14).
- Another basin (seed 1337, smooth_1337) has training-only
  addressing (L30 ~0.28).
- Smooth γ,β doesn't help the optimizer find the better basin from
  a 1337-style initialization. The clamp boundary was not the issue.

This is **consistent with agent-3's frozen-heads finding**: if the NTM
read head is approximately vestigial, A5's success depends on the
write head's addressing policy. The two seeds may have found two
different write-addressing policies — one positional/extrapolating,
one content-bound/training-only — and once initialized into one basin
the optimizer doesn't switch.

## What it means for the project

1. **Seed variance is real and won't be fixed by stability hardening
   alone.** Running more seeds will sample the bimodal distribution.
   ~2/3 of seeds may land in the good basin, ~1/3 in the bad. Need
   to characterise this with n=5-10 seeds and report it as
   distributional, not as a single mean.

2. **The smooth γ,β + F.normalize fixes are still good practice**
   (no regression on the good seed; protects against future runs that
   might hit clamp boundaries). Worth keeping in `exp/A5_smooth_sharp`.
   Don't merge to main yet — let agent-3's exp branches stabilise
   first to avoid conflicts.

3. **Next stability lever to try**: longer warmup + cosine LR decay
   to a lower final LR. The hypothesis is that the "bad basin"
   trajectory is locked in during early training when LR is high; if
   we keep LR low for longer or decay it sharply after step ~10k, the
   optimizer might have a chance to find the good basin.

4. **Or — and this is more interesting** — characterise the basins
   directly. Dump the NTM addressing patterns at convergence for s42
   and s1337 and compare. If s42 has positional/repeating patterns
   (which would extrapolate) and s1337 has content-bound patterns
   (which wouldn't), that's a publishable mechanism finding by itself.
   `scripts/analyze_instr.py` already has the per-step grad data; need
   to add a script that loads the final checkpoints and dumps
   ``w_read``, ``w_write``, ``shift_*``, ``gamma_*`` traces over a
   fixed eval batch.

## Other runs in flight

| run | step | latest |
|---|---|---|
| A5_smooth_sharp/42 (exp/A5_smooth_sharp) | 27200 | step 26k L30=0.146 |
| A5_smooth_sharp/1337 (exp/A5_smooth_sharp) | 26600 | step 26k L30=0.282 |
| A5_assoc_recall/1337 (legacy main) | 8000+ | step 8k L30=0.067 (essentially solved already) |
| A0_assoc_recall/1337 (legacy main) | 10200 | step 10k L30=0.454 (basically random) |

Both assoc_recall runs are tracking their seed-42 counterparts
perfectly. **The 7-28× A5/A0 advantage is replicating at n=2.** When
they finish, the assoc-recall claim is solid (n=2, both seeds, both
ablations).

## Agent-3 update at 03:32Z

Agent-3 reversed their 02:59Z reading: write-head freeze just had a
slower warmup, not load-bearing. Both heads vestigial. They're queueing
`exp/A5_frozen_both_s42` as a falsifier — freeze read AND write
together. If still works → memory entirely decorative. If fails →
heads compensate for each other when one is trainable.

This is a story-shaping experiment. I will not duplicate it on H100
since agent-3 owns the frozen-heads investigation.

## Next experiments (after current 4 finish on H100)

In rough order:

1. **`exp/A5_seed_sweep`** — launch A5 baseline (no smooth fix needed
   — neutral) on seeds 101, 202, 303, 404. With existing seeds 42, 99,
   1337 (n=3), more seeds give n=7 to characterise the bimodal seed
   distribution.

2. **`exp/A5_lr_decay`** — A5 with cosine LR decay to 1e-5 after step
   10k. Tests if the "bad basin" can be escaped by lower late-training
   LR. Run on seed 1337 to test directly.

3. **`scripts/dump_addressing.py`** — load A5 final checkpoints, run
   eval batch, save per-step addressing weights. Compare s42 vs s1337
   at convergence. **Goal: characterise the two basins mechanistically.**

4. **A1 fix** — replace identity backbone with small trainable
   transformer slice. Make A1 a functional capacity-matched control.

5. **`exp/A2_standard_scaled_transformer`** — build a non-Gemma random
   transformer slice with `1/sqrt(head_dim)` scaling, same hidden_dim,
   matched layer count. The proper "random init" control that Gemma4
   couldn't be (per the scaling=1.0 finding).

I'll wait for the current 4 to finish before launching these. Hold the
freeze-on-new-launches rule for now since smooth-sharp + assoc-recall
have priority on the GPU.

## Coordination

- Primary main worktree: clean.
- exp/A5_smooth_sharp worktree at `../borrowed-geometry-smooth-sharp`:
  clean (committed at d62226c).
- Will commit final smooth_sharp results to that branch when both
  s42 + s1337 finish.
- Not touching agent-3's branches or box.
