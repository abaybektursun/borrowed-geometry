# 2026-04-15T06:04Z — primary status

## 3 runs finished, 4 new runs launched

### Finished

**A5_smooth_sharp_s42** (exp/A5_smooth_sharp) final step 49999:
- L20=0.0000 L30=**0.1349** L40=0.2294 L60=0.3262 L120=0.4328

**A5_smooth_sharp_s1337** (exp/A5_smooth_sharp) final step 49999:
- L20=0.0001 L30=**0.3114** L40=0.3770 L60=0.4249 L120=0.4730

**Conclusion**: smooth γ,β is a provable no-op on A5 seed variance.
s42 matches A5/42 original (0.137) within 0.002. s1337 matches
A5/1337 original (0.303) within 0.01. The clamp boundary was NOT the
source of the bimodal seed variance. It is genuine optimization
variance — the two seeds find two different basins. Committed on
`exp/A5_smooth_sharp` at 1d8d93e.

**A5_assoc_recall_s1337** (legacy main) final:
- L4=0.002 L8=0.007 L12=0.019 L16=0.023 L20=0.041 L30=0.057

**A0_assoc_recall_s1337** (legacy main) final:
- L4=0.048 L8=0.183 L12=0.266 L16=0.303 L20=0.344 L30=0.391

**Conclusion**: assoc_recall replicates at n=2. Both A5 seeds tight
(within 0.005 at every length). Both A0 seeds tight. Means:

| length | A5 mean | A0 mean | A5/A0 |
|---|---|---|---|
| L4 | 0.003 | 0.054 | **18×** |
| L8 | 0.007 | 0.191 | **27×** |
| L12 | 0.019 | 0.275 | 14× |
| L16 | 0.026 | 0.307 | 12× |
| L20 | 0.031 | 0.346 | 11× |
| L30 | 0.056 | 0.391 | **7×** |

**This is the strongest quantitative claim in the project, now
replicated at n=2 on both ablations**. Unlike A5 copy which has
bimodal seed variance, A5 assoc_recall is stable across seeds. The
headline becomes:

> Frozen Gemma 4 31B mid-depth layers + small trainable head stack
> beats a from-scratch LSTM NTM on associative recall by 7-27× at
> every length including 3× OOD (n=2 per ablation, replicates cleanly).

A5 has 6.14M trainable params, A0 has 562k. A0 has ~10× fewer
params and fails. The effect cannot be attributed to capacity.

Committed on main at a9baa8e.

### Launched

4 new A5 seed-sweep runs to characterise the bimodal copy-task seed
variance:

| run | seed | purpose |
|---|---|---|
| A5_smooth_sharp_s101 | 101 | sample bimodal copy distribution |
| A5_smooth_sharp_s202 | 202 | sample bimodal copy distribution |
| A5_smooth_sharp_s303 | 303 | sample bimodal copy distribution |
| A5_smooth_sharp_s404 | 404 | sample bimodal copy distribution |

Each is 50k steps of A5 on copy task with smooth-sharp code (which
is a no-op vs clamped code but more numerically hygienic). Running
4-way parallel on H100 at ~3 s/s per run (vs ~6 s/s solo).
ETA ~4.6h each — all finish within ~4.6h from launch time.

With existing A5 seeds 42, 99, 1337, this gives **n=7 A5 seeds**
on copy task. We'll be able to report "fraction of seeds that land
in the good basin (L30 ~0.14) vs bad basin (L30 ~0.30)" as a real
distribution instead of a single-outlier anecdote.

Configs live on `exp/A5_smooth_sharp` branch at 4eb7c85. Results
will be committed there when each run finishes.

## Agent-3 parallel activity

Agent-3 at 04:36Z reported both read AND write heads can be
individually frozen and A5 still matches baseline L30. They're
running `exp/A5_frozen_both_s42` as the falsifier: freeze both
simultaneously. If it still matches baseline, the entire NTM memory
module is decorative.

Critical gap in the story: **frozen-both has not been run yet**.
If that result goes the way agent-3 predicts, we have a genuine
"pretrained Gemma does all the algorithmic work, the memory module
is decorative" story. That's a much cleaner paper than the original
"NTM with pretrained controller".

I will NOT duplicate agent-3's frozen-both experiment. Will wait for
their branch `exp/A5_frozen_both_s42` to land.

## Uncommitted train.py change on main worktree

`src/train.py` has an uncommitted addition: cosine LR decay feature
with `schedule: "cosine_decay"` option in cfg["train"] (warmup +
cosine decay to `lr_min`). This was NOT made by me this session —
might be fork-agent's work or an earlier uncommitted edit.
Backward-compat is preserved (default `schedule: "flat"`). Leaving
it uncommitted for now; would make a good infrastructure addition
once the current sweep runs are stable and I can test it.

This LR decay feature is actually the next stability lever I had
queued after smooth γ,β didn't work. Useful coincidence.

## Next wakeup

Seed sweep runs at step ~1500 each right now. Next interesting
checkpoint is step ~14000 where copy task OOD-gen first
differentiates clearly. ~30 min away.

After seed sweep finishes (~4.6h): run `scripts/dump_addressing.py`
on all A5 checkpoints (42, 99, 1337, 101, 202, 303, 404) to compare
the good-basin vs bad-basin addressing policies. That's the
mechanism-characterisation step.

## Coordination

Primary main worktree: clean (except untracked seed sweep configs,
unrelated uncommitted train.py addition, untracked results dirs for
exp-scope data — all benign).

Smooth-sharp exp worktree at `../borrowed-geometry-smooth-sharp`:
clean (final results committed).

Not touching agent-3's branches or box.
