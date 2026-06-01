# 2026-04-15T12:53Z — N=4 with fully vestigial memory matches/beats N=128 with functional memory on copy task

## The experiment

Launched `A5_mem_init_fix_N4_s42` at 11:52Z as an ablation against
`A5_mem_init_fix_s42` (N=128). Same task (copy), same seed (42), same
everything EXCEPT N: 128 → 4. Both use the randn(N,M)*0.05 mem_bias
init. Hypothesis: if NTM converges to 1-2 active slots (the
small-register-set finding), N=4 should match N=128.

## The result at step 10k

L30 trajectory comparison:

| step | N=128 (mif/42) | N=4 (mifN4/42) |
|---|---|---|
| 2k | 0.326 | 0.353 |
| 4k | 0.257 | 0.321 |
| 10k | 0.215 | **0.201** |

At step 10k, **N=4 is already beating N=128 on L30**. N=4 started slower but converges just as well or better.

## Addressing dump for N=4 @ step 10k

```
read  entropy: 1.386  = log(4)  EXACTLY MAX
write entropy: 1.386  = log(4)  EXACTLY MAX
gamma_r:       1.314  (no sharpening)
gamma_w:       1.767
shift_read:    [.966, .031, .003]
shift_write:   [.242, .664, .094]
```

Per-timestep w_read and w_write at 11 sampled timesteps out of 42:

```
t= 0  read=[0.25, 0.25, 0.25, 0.25]  write=[0.25, 0.25, 0.25, 0.25]
t= 4  read=[0.25, 0.25, 0.25, 0.25]  write=[0.25, 0.25, 0.25, 0.25]
t= 8  read=[0.25, 0.25, 0.25, 0.25]  write=[0.25, 0.25, 0.25, 0.25]
... (continues identical for all 42 timesteps)
```

**The addressing is literally `[0.25, 0.25, 0.25, 0.25]` at every
timestep**, on every batch, on every head. Perfectly uniform, matching
the crippled-baseline signature (full entropy, no sharpening).

## Mechanism

The NTM's key projection has learned to output small-magnitude keys
(effectively collapsing `beta` via softplus toward 0), so
`beta * cos_sim ≈ 0` and `softmax ≈ uniform` regardless of whether
the 4 memory rows are distinct. The randn init gives row distinctness
at init, but the optimizer doesn't care — it drives beta to 0 because
the task doesn't need memory. The ntm's gamma output also stays near 1
(no sharpening), confirming there's no pressure to use the memory.

This is the **clean falsification of "the fix unlocks functional
memory"**: with the fix applied but N=4, the memory is still fully
vestigial, AND the length-gen is still as good as (or better than) the
N=128 functional-memory condition on copy task.

## What this confirms

1. **Copy task does not need memory.** The "functional" NTM regimes
   we saw in N=128 mif/42, mif/99, mif/1337 were not doing useful work
   — they were alternative local minima that the optimizer happened to
   fall into when given 128 slots. N=4 shows that the adapter +
   decoder path can match or beat those regimes without using memory
   at all.

2. **The "fix" didn't help copy length-gen because memory is needed
   for copy**; it helped because it moved some seeds out of bad
   adapter/decoder basins. The memory itself is decorative. The fix
   changes the optimization landscape shape, not the model's
   capabilities.

3. **NTM capacity (N=128 vs N=4) is gratuitous for copy task.** Even
   N=4 is probably more than needed — future ablation: N=1 (a single
   learnable slot + GRU-style update) to test the extreme.

4. **Assoc_recall is the real NTM test.** If copy is memory-decorative,
   the only task in this project where NTM capacity might genuinely
   matter is assoc_recall. The assoc_recall_mem_init_fix_s42 run @
   step 40k has L30=0.055 vs crippled final 0.057 — essentially tied.
   That's weak support for "assoc_recall needs memory too, and the
   fix isn't doing much". Will see if s1337 differs.

## Paper framing consequence

The strongest claim in this project — "frozen Gemma + NTM beats LSTM
NTM on algorithmic tasks" — is NOT really a claim about NTM memory.
It's a claim about **pretrained Gemma mid-depth layers providing a
useful substrate for algorithmic learning, full stop**. The NTM
controller and its memory are decorative dressings that don't change
the result. A minimal-memory (N=1 or N=4) or even no-memory variant
of A5 might match the full NTM variant.

This simplifies the paper story at the cost of the NTM-specific
angle. The headline becomes:

> Frozen pretrained Gemma mid-depth layers + a small trainable head
> (~6M params) solve Graves algorithmic tasks and generalize to 3-6×
> training length, outperforming a from-scratch LSTM+NTM baseline by
> 1.5-27× depending on task. The pretrained substrate is doing the
> algorithmic work; the NTM memory is decorative.

## Decision: run one more ablation

Launch `A5_mem_init_fix_N1` (N=1 — literally a single-slot memory).
If that also matches, we've proven the minimal-memory point.
Configuration: `N: 1, M: 20`. This is a 20-param "memory" that acts
as a learnable context vector appended to the adapter input.

Will launch when a slot frees.
