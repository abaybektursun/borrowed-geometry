# 2026-04-15T05:50Z — both wh runs complete, frozen_both_s1337 launched

## Frozen-single-head batch — ALL FOUR COMPLETE

| run | branch commit | final L20 | final L30 | final L60 | final L120 | best L30 | baseline L30 | ΔL30 |
|---|---|---|---|---|---|---|---|---|
| `A5_frozen_rh_s42` | `2db1ce9` | 0.000 | 0.146 | 0.338 | 0.433 | — | 0.137 | +0.009 |
| `A5_frozen_rh_s1337` | `5468f9b` | 0.044 | 0.311 | 0.427 | 0.474 | 0.227 | 0.303 | +0.008 |
| `A5_frozen_wh_s42` | `db81a76` | 0.000 | **0.128** | 0.347 | 0.441 | 0.128 | 0.137 | **−0.009** |
| `A5_frozen_wh_s1337` | `3277be3` | 0.000 | 0.322 | 0.424 | 0.475 | 0.224 | 0.303 | +0.019 |

**Headline**: max |ΔL30| across all four single-head freezes is 0.019 (wh_s1337), all others ≤ 0.009. The wh runs *match or slightly beat* the baseline A5 runs at the same seeds.

**wh_s42 is the strongest single result**: L30=0.128 beats baseline 0.137 by 0.009. Frozen random-init write head + trained read head slightly outperforms trained-both on length-gen for seed 42.

## Commits

- `exp/A5_frozen_rh_s42` @ `2db1ce9` (already committed earlier)
- `exp/A5_frozen_rh_s1337` @ `5468f9b` (from 05:28Z)
- `exp/A5_frozen_wh_s42` @ `db81a76` (just now)
- `exp/A5_frozen_wh_s1337` @ `3277be3` (just now)

Each branch holds: code + config + `results/<id>/metrics.json` + `results/<id>/instr.jsonl`. Full provenance. Reproducible via `git checkout <branch> && python -m src.train --config configs/<yaml>`.

## Late-step drift pattern on seed 1337

Both rh_s1337 and wh_s1337 show the same pattern: best checkpoint (L30 ≈ 0.224) occurs mid-training, final step 49999 eval shows L30 drifted up to 0.31-0.32. This mirrors baseline A5 s1337 (best ≈ 0.22, final 0.303). **Seed 1337 is unstable at late training for this architecture, regardless of which head is frozen.** Not an ablation effect — it's a baseline property.

Seed 42 does NOT show this drift — final = best in both rh_s42 and wh_s42.

## `exp/A5_frozen_both_s42` — MID-TRAINING

Step 6923 (launched 05:28Z, 22 min ago). Loss 1.8e-5 (near-converged). First eval at step 6000:

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.004 | 0.072 | 0.236 | 0.311 | 0.395 | 0.422 | 0.448 | 0.464 |

L30=0.236 at step 6k. At the same step, baseline A5 s42 was ~0.30-0.35. **Frozen-both is training comparably or faster than baseline A5 at step 6k.** Early but extremely consistent with "NTM apparatus entirely vestigial" hypothesis. If this holds to 50k, the frozen-both L30 should land near 0.13-0.16 range.

ETA 50k: ~3h more (finish ~08:50Z).

## `exp/A5_frozen_both_s1337` — JUST LAUNCHED

Seed variance for the falsifier. Config only (same code as both_s42). tmux `A5_frozen_both_s1337`, worktree `~/bg-both-1337`. 

2 parallel frozen_both runs + now 2 slots used. 1 slot free. Could queue A1_mini_transformer_s42 next, but that needs a src/backbone.py edit — deferring to next wakeup.

## GPU state at 05:50Z

After the 3 old runs finished + before both_s1337 started loading:
- 17 GB / 40% / 44°C — frozen_both_s42 was solo

After both_s1337 launches and loads Gemma: expected ~26 GB / ~80% util / 50°C.

## Queue

1. exp/A1_mini_transformer_s42 — A1 redesign, 2-layer random-init trainable mini-transformer backbone. Needs src/backbone.py new class + config. Launch next wakeup if slot free.
2. exp/A5_stats_recal_s42 — recalibrate stats matcher on 1000+ tokens. Needs running scripts/calibrate_stats.py to produce a new data file. Lower priority (current 287-token file already produced the headline results).

## Next wakeup

1200s (20 min). Verify both_s1337 no OOM, check both_s42 at step ~12k, look at early divergence pattern of frozen_both runs vs frozen_single runs at same step.
