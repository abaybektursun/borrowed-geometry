# 2026-04-15T07:28Z — exp/A5_mem_init_fix launched

## What I did

Reconsidered the priority of sweep vs mem_init_fix and killed 2 seed-sweep
runs (s303, s404) to make GPU room for mem_init_fix. Sweep runs s101 and
s202 kept alive (most-advanced, step ~12-13k). Launched `exp/A5_mem_init_fix`
with seeds 42 and 1337 in parallel.

## Currently on H100

| run | step | rate | purpose |
|---|---|---|---|
| A5_smooth_sharp/101 (exp/A5_smooth_sharp) | 12800 | 3 s/s | sweep, pre-fix seed distribution |
| A5_smooth_sharp/202 (exp/A5_smooth_sharp) | 11800 | 3 s/s | sweep, pre-fix seed distribution |
| A5_mem_init_fix/42 (exp/A5_mem_init_fix) | ~500 | ~3 s/s | **BUG FIX test** |
| A5_mem_init_fix/1337 (exp/A5_mem_init_fix) | 200 | ~3 s/s | **BUG FIX test** |

Under 4-way contention, steady-state rate ~3 s/s per process. ETAs:

- sweep s101: ~3.5h
- sweep s202: ~3.6h
- mem_init_fix s42: ~4.6h
- mem_init_fix s1337: ~4.6h

Sweep runs finish first, freeing slots for potential seed 99 mem_init_fix
run.

## Why the reprioritisation

`exp/A5_smooth_sharp` seed sweep (seeds 101, 202, 303, 404) was supposed to
characterise the bimodal pre-fix copy-task seed distribution. With the
mem_init_fix bug finding this morning, we now know the "pre-fix" config has
mathematically vestigial memory, and the sweep is only informative about
which of two adapter basins each seed lands in — still valuable but far
less impactful than finding out whether FIXING the memory changes anything
at all.

**Expected outcomes** for mem_init_fix:

A. **Memory becomes functional AND A5 L30 improves**: headline A5 result
   strengthens from "1.3× over A0" to maybe "2-5× over A0". Paper story
   becomes "functional NTM memory on frozen Gemma enables strong length
   generalisation". Seed variance may also collapse.

B. **Memory becomes functional but A5 L30 is unchanged**: even with
   non-uniform addressing, the adapter + decoder do all the work. The
   memory is functionally unused regardless of init. Story becomes:
   "frozen Gemma mid-depth + adapter is sufficient for length
   generalisation without memory".

C. **Memory stays uniform (fix doesn't work)**: something else in the
   code locks symmetry. Would be surprising; would require deeper
   investigation.

All three outcomes are publishable. Outcome A is the strongest story;
outcome B is the "killing the memory architecture" paper; outcome C means
this bug isn't the real bug and there's more digging to do.

## Agent-3 in parallel

- `frozen_both_s42` at step 16k L30=0.163 (close to baseline) — their
  "falsifier" for both-heads-vestigial is not yet falsified. If it holds
  at 50k, agent-3 confirms heads vestigial in the pre-fix regime. That
  confirmation is CONSISTENT with my mem_bias bug finding — if the memory
  can't learn anything, freezing the heads can't hurt.
- `A1_mini_transformer_s42` launched (agent-3) — A1 architectural fix with
  trainable small transformer instead of identity backbone.

Agent-3 has not seen my mem_init_fix branch yet (they pushed at 06:25Z,
my finding commit was at 06:27Z). They may notice on next pull.

## Predictions, logged to falsify later

1. mem_init_fix_s42 L30 at step 50000 — guess: 0.10 ± 0.04 (if memory
   helps) or 0.14 ± 0.02 (if adapter still does all the work).
2. mem_init_fix_s1337 L30 at step 50000 — guess: 0.14 ± 0.03 (if bug
   was the cause of bimodality) or 0.30 ± 0.03 (if bimodality is about
   something else, e.g. adapter init).
3. dump_addressing post-training entropy — guess: < 3.0 (non-uniform)
   for at least the write head, indicating functional addressing.

Will update this log when mem_init_fix finishes (~4.6h from now).

## Coordination

- Primary main worktree: clean.
- exp/A5_smooth_sharp worktree: clean.
- exp/A5_mem_init_fix worktree at `../borrowed-geometry-mem-init`: clean,
  branch pushed.
- Not touching agent-3's branches.
