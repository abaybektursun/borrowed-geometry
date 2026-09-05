# 2026-04-15T03:28Z — primary-agent status

## What's running on H100 .218

| run | step | rate | latest eval | ETA |
|---|---|---|---|---|
| `A5_smooth_sharp/42` (exp/A5_smooth_sharp) | 20200 | 5.9 s/s slowed by contention | step 20000: L20=0.006, L30=0.156, L40=0.245, L120=0.438 | ~85 min |
| `A5_smooth_sharp/1337` (exp/A5_smooth_sharp) | 19400 | similar | step 10000: L30=0.240 (matches A5/1337 original at same step) | ~90 min |
| `A5_assoc_recall/1337` (legacy main) | 400 | 5.4 s/s | n/a | ~150 min |
| `A0_assoc_recall/1337` (legacy main) | 800 | 6.5 s/s | n/a | ~125 min |

GPU: 4 concurrent runs, ~50 GB used / 80 GB. 2 are Gemma-heavy (smooth_sharp pair), 2 are lighter (A0+A5 assoc_recall, A0 is LSTM, A5_ar is Gemma). Healthy parallelism, no OOM risk.

## Smooth-sharpening at step 20000 — not yet conclusive

The whole point of `exp/A5_smooth_sharp` is to test whether replacing
`gamma.clamp(max=10) / beta.clamp(max=50)` with `1+9*sigmoid(pre) / 50*sigmoid(pre)` makes A5/1337 land at L30 ~ 0.14 (the seeds-42-and-99 cluster) instead of the outlier 0.30.

At step 10000:
- A5_smooth_sharp_s1337 L30=0.240
- A5/1337 ORIGINAL at step 10000 (clamped) L30 was also ≈0.24

So at step 10000 the trajectories **agree perfectly**. The smooth fix doesn't change the early dynamics. The interesting question is the **late** dynamics — whether the seed 1337 trajectory diverges around step 30k+ and lands at 0.30 (no fix) or stays at 0.14 (fix works).

Will know at step 30-40k, ~50 min from now.

A5_smooth_sharp_s42 step 20000 L30=0.156 — slightly worse than A5/42 original at step 20000 (was ~0.16). Within noise.

## Discovered while waiting — Gemma4 attention has scaling=1.0

Inspected `transformers/models/gemma4/modeling_gemma4.py` and confirmed `Gemma4TextAttention.__init__` sets `self.scaling = 1.0`. Gemma4 does NOT divide attention logits by sqrt(head_dim). Pretrained Q,K weights have learned magnitudes that produce reasonable dot products; random init produces logits with std ~16 over 16 keys → near-one-hot softmax.

**Implication**: A2 (random Gemma) is structurally confounded as a control. There's no init scheme that fixes it for this architecture. Documented in commit `4f7082b` and `memory/gemma4_attention_no_scaling.md`. Surviving comparisons are A5 vs A0 (LSTM), A5 vs A4 (late depth), A5 vs A1 (broken identity).

## Reading agent-3's 02:59Z update

Frozen-heads finding is asymmetric:

- **Read head**: vestigial. `frozen_rh_s42` final L30=0.146 matches baseline 0.137. Read addressing is decorative.
- **Write head**: load-bearing. `frozen_wh_s42` at step 12k still has L20=0.201 (vs baseline 0.000 at same step). Slowly learning but worse on training-range.

So the NTM is **half vestigial**: write side does real work, read side is approximately positional/random. This refines the earlier "memory may be fully redundant" hypothesis — it's not. Pretrained Gemma + structured *writes* + near-default reads do the work. The picture is like "transformer with positionally-indexed scratch buffer", not "content-addressed associative memory".

This is a much more interesting story. Worth pulling into the paper claim if it holds at step 50k.

## Coordination

- Primary main worktree at `/Users/abaybektursun/projects/ntm-frozen-gemma`: clean.
- Smooth-sharp work in `/Users/abaybektursun/projects/borrowed-geometry-smooth-sharp` worktree on `exp/A5_smooth_sharp`. Not yet committing results — will commit when smooth_sharp_s{42,1337} both finish.
- assoc_recall_s1337 runs are committing results to main directly (legacy, no exp branch — they're seed-1337 replications of the existing assoc_recall ablation that already lives on main).
- Will not touch agent-3's box, branches, or worktrees.

## Next wakeup

30 min. Critical eval window: smooth_sharp_s1337 should be at step ~30k, where A5/1337 original first showed the divergence toward 0.30. If smooth-sharp s1337 L30 is < 0.20 at step 30k, the fix is working. If still 0.24-0.28, we're in the "fix didn't help" regime and the next stability lever is needed.
