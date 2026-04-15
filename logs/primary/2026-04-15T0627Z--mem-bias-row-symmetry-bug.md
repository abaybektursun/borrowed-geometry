# 2026-04-15T06:27Z — BUG FOUND: NTM mem_bias init is a row-symmetric fixed point

## TL;DR

Every A5 run in this project trained with NTM memory that was
**mathematically unable to learn anything**. The memory was in a
degenerate row-symmetric fixed point from step 0 and stayed there.

The model still solves copy + assoc_recall because **frozen Gemma +
input encoder + FiLM adapter + decoder do all the work**. The NTM
memory apparatus is a fancy no-op.

## The bug

`src/ntm.py`:
```python
self.mem_bias = nn.Parameter(torch.full((N, M), 1e-3))
```

All 128 memory rows initialized to the SAME vector. Softmax-based
NTM addressing has a mathematical symmetry: if all rows are
identical, content addressing produces uniform weights, uniform
writes update all rows equally (preserving identity), read is the
memory average (a fixed vector). The memory is stuck.

## How we found it

Ran `scripts/dump_addressing.py` on A5_smooth_sharp/{42, 1337}
checkpoints after the smooth-sharp experiment finished. Output:

```
w_read.min  = 7.812500e-03   w_read.max = 7.812500e-03   (= 1/128)
w_write.min = 7.812500e-03  w_write.max = 7.812500e-03
max deviation from 1/128 (read):  0.000000e+00
max deviation from 1/128 (write): 0.000000e+00
```

**Every memory weight at every step in every batch is exactly
1/128 with zero deviation.** Diagnostic ran on both the good-basin
seed (s42, L30=0.137) and the bad-basin seed (s1337, L30=0.303).
Both uniform.

## What this explains

1. **Agent-3's frozen-heads findings**. Freezing read / write heads
   doesn't hurt because they were already in a degenerate
   configuration at init. Agent-3's frozen_rh and frozen_wh runs
   matching baseline isn't "the heads happened to be vestigial" —
   it's "the memory architecture can't escape uniform addressing
   from this init, regardless of whether the heads are trainable".

2. **A5's "only 1.3-1.8×" advantage over A0**. We've been comparing
   A5-with-broken-memory to A0-with-working-LSTM. A5 may have a
   dramatically larger advantage once the memory actually functions.

3. **A5's seed variance**. The bimodal L30 (0.137 vs 0.303) comes
   entirely from the FiLM adapter + decoder, since the memory is
   identical across seeds (always uniform). Different adapter
   policies → different length gen. Fixing the memory might
   collapse the seed variance to a single basin.

4. **Smooth γ,β being a no-op**. The reparameterization smooths the
   gradient path through γ and β, but γ and β act on the sharpening
   of content-addressing weights. If those weights are uniform by
   symmetry (nothing to sharpen), smoothing the gradient path
   changes nothing. That's why the smooth-sharp experiment was
   provably no-op.

## The fix

Standard NTM implementations (Graves 2014) init memory with random
values per row to break symmetry. One-line change:

```python
# Before:
self.mem_bias = nn.Parameter(torch.full((N, M), 1e-3))
# After:
self.mem_bias = nn.Parameter(torch.randn(N, M) * 0.01)
```

## Next experiment queued: exp/A5_mem_init_fix

Launch plan when one of the current 4 seed-sweep runs finishes:

1. Create worktree `../borrowed-geometry-mem-init`, branch
   `exp/A5_mem_init_fix`.
2. Patch `src/ntm.py` with `torch.randn(N, M) * 0.01`.
3. Smoke test locally (CPU, check that dump_addressing shows
   non-uniform weights on an untrained model).
4. Rsync to H100, launch on seeds 42 + 1337 + 99.
5. Compare to the crippled-memory baseline.

**Predictions** (to falsify):
- Memory becomes functional: `dump_addressing` shows non-uniform
  weights post-training.
- L30 improves significantly on seed 42 (from 0.137 to something
  lower, maybe 0.08 or less if the memory actually helps copy).
- Seed 1337 converges to similar L30 as seed 42 (seed variance
  collapses because memory is doing the work, not the adapter).
- A5 vs A0 ratio grows from 1.3× to 3-10× at L30 if memory helps.

If the above happens: we have a much stronger paper story.
If A5 L30 doesn't improve: **the NTM memory isn't contributing
anything even when functional** — the pretrained Gemma + adapter
does all the work. That's also a publishable finding, just a
different one.

Either way, this experiment is the single highest-value next
action.

## Seed sweep runs continue

A5_smooth_sharp seeds 101, 202, 303, 404 still running on the
crippled memory. They'll give us distributional data on the
bimodal seed variance, which is still useful as a pre-fix
baseline. Not killing them.

## What I will NOT do

- Not killing the sweep runs — they're providing pre-fix seed
  distribution data.
- Not patching main's src/ntm.py — mem_bias init change is
  experiment-scope, belongs on exp branch.
- Not touching agent-3's box or branches.
- Not pushing memory-fix to main until the experiment validates
  it.

## Timing

- Write this log + commit: now.
- First seed-sweep finish: ~4h from now.
- Launch mem_init_fix at that point.
- ETA mem_init_fix results: ~6-7h from now.

Still within overnight window. User may wake up to "we found and
fixed a major bug, here's the new A5 with functional memory" or
"we found the bug, the fix doesn't help, so the memory was
unnecessary — the paper is cleaner than expected".
