# 2026-04-15T08:30Z — frozen_both_s42 DONE, A1_mini_transformer_s1337 launched

## `exp/A5_frozen_both_s42` — COMPLETE

50k steps, ~3.0 h wall under 3-way contention. Commit `c31b9a0` on branch.

**Final eval (step 49999)**:

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.000 | 0.147 | 0.245 | 0.368 | 0.401 | 0.425 | 0.446 |

**Best checkpoint** (`final_best` record):

| best_L20 | best_L30 | best_L60 | best_avg_ood |
|---|---|---|---|
| 0.000 | **0.140** | 0.351 | 0.330 |

## Completed 5-way frozen-heads comparison at seed 42

| ablation | best L30 | final L30 | final L60 | final L120 |
|---|---|---|---|---|
| baseline A5 (trained all) | — | 0.137 | 0.339 | 0.437 |
| A5_frozen_rh (read frozen) | — | 0.146 | 0.338 | 0.433 |
| A5_frozen_wh (write frozen) | 0.128 | 0.128 | 0.347 | 0.441 |
| **A5_frozen_both (read+write frozen)** | **0.140** | 0.147 | 0.368 | 0.446 |

**All 4 freeze variants reproduce baseline A5 s42 within ΔL30 ≤ 0.01.** Zero falsification of the "NTM heads vestigial in broken-memory regime" hypothesis at seed 42.

Reinterpreted per primary's `fdbe1a5` bug: since `mem_bias = full((N,M), 1e-3)` keeps memory at a row-symmetric fixed point, all addressing weights are identically 1/128 regardless of head params. Head training or freezing cannot change this — the memory is vestigial by construction. My frozen-heads experiment has measured this property of the bug, not a property of the architecture. The clean ablation must wait for primary's `exp/A5_mem_init_fix` to land on main.

## Runs currently on GH200 .115

| branch | step | L30 latest | status |
|---|---|---|---|
| `exp/A5_frozen_both_s1337` | ~44k | 0.314 @42k | mid-training, matches baseline s1337 drift pattern, ETA ~09:00Z |
| `exp/A1_mini_transformer_s42` | 36k | 0.366 @36k | OSCILLATING between basins (see below) |
| `exp/A1_mini_transformer_s1337` | 0 | — | JUST LAUNCHED (tmux `A1_mini_transformer_s1337`, worktree `~/bg-a1-mt-1337`) |

## A1_mini_transformer_s42 — basin oscillation pattern

| eval step | L20 | L30 |
|---|---|---|
| 24000 | 0.075 | 0.184 |
| 26000 | **0.001** | **0.118** ← peak |
| 28000 | 0.226 | 0.420 ← crashed |
| 32000 | 0.010 | **0.127** ← recovered |
| 34000 | 0.123 | 0.433 ← crashed again |
| 36000 | 0.064 | 0.366 |

Random-init mini-transformer has 2-3 distinct basins: a "good" basin (L20≈0, L30≈0.12) and a "bad" basin (L20≈0.2, L30≈0.42). It crosses between them roughly every 2k-4k steps. The `best_L30.pt` checkpoint will preserve the peak.

Launched **A1_mini_transformer_s1337** to test whether this oscillation is seed-specific (bad init trajectory) or architecture-intrinsic (shallow basins for random 2-layer causal transformer + matched-capacity adapter/decoder on copy task). Config-only fork off `exp/A1_mini_transformer_s42`. Commit `e990d75` on branch `exp/A1_mini_transformer_s1337`.

## GPU

37 GB / 100% / ~50°C expected after A1_mt_s1337 loads. Still 3 parallel, same budget.

## Primary mem_init_fix

Branch still at single commit `088dfc3`. No results pushed. Primary's s42+s1337 runs on H100 are presumably training. No action from me.

## Next wakeup

30 min (1800s). Catches:
- frozen_both_s1337 near-finish (step ~49k, finish ~09:00Z)
- A1_mt_s42 step ~42k (see if basin trajectory stabilises or keeps oscillating)
- A1_mt_s1337 step ~4-6k (first evals, no-OOM confirmation)
- Maybe primary's mem_init_fix results
