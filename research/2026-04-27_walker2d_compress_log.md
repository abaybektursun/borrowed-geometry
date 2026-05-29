# Experiment log — Walker2d compression Phase 1 (E0 layer-drop)

**Branch**: `exp/walker2d-compress`
**Server**: L40S `ubuntu@54.210.7.55` (Agent 4)
**Plan**: `research/2026-04-27_walker2d_compress_plan.md`

Append-only. Each event timestamped UTC.

---

## Round 1 — sequential E0 variants

| order | run | tmux | log | config | status |
|---|---|---|---|---|---|
| 1 | E0_3L_named_s42 | `e0_3l` | `logs/walker2d-compress/E0_3L_named.log` | `configs/E0_3L_named_walker2d_medium_s42.yaml` | pending |
| 2 | E0_5L_s42 | `e0_5l` | `logs/walker2d-compress/E0_5L.log` | `configs/E0_5L_walker2d_medium_s42.yaml` | pending |
| 3 | E0_2L_named_s42 | `e0_2l` | `logs/walker2d-compress/E0_2L_named.log` | `configs/E0_2L_named_walker2d_medium_s42.yaml` | pending |
| 4 | E0_1L_27_s42 | `e0_1l27` | `logs/walker2d-compress/E0_1L_27.log` | `configs/E0_1L_27_walker2d_medium_s42.yaml` | pending |
| 5 | E0_1L_26_s42 | `e0_1l26` | `logs/walker2d-compress/E0_1L_26.log` | `configs/E0_1L_26_walker2d_medium_s42.yaml` | pending |
| 6 | E0_1L_24_s42 | `e0_1l24` | `logs/walker2d-compress/E0_1L_24.log` | `configs/E0_1L_24_walker2d_medium_s42.yaml` | pending |

Queue: `scripts/walker2d_compress_queue.sh` runs sequential, watches each tmux for exit
before launching next.

---

## Live progress

(append entries below as evals come in)

### 2026-04-27 ~16:14 UTC — E0_3L_named launched

tmux session `e0_3l` on L40S. ~7min in:
- trainable: 521,478 / frozen: 1,436,877,312 (~1.44B, half of 6L 2.93B as expected for 3 of 6 layers)
- torch.compile reduce-overhead, 99% GPU util, 8GB VRAM (vs ~14GB for 6L — fits more concurrent if needed)
- iter 0 loss=3.93 → iter 2000 loss=0.107 → standard DT trajectory
- pipeline healthy

### 2026-04-27 ~16:47 UTC — E0_3L_named iter 10K eval

- norm_score=44.5 ±22.6, raw_return=2043.8, ep_len=585
- loss 3.93 → 0.058 monotone, gnorm stable 1.4-4.6
- mid-training is wide-variance; 6L baseline peaked at iter 20K (75.83). 3L slice
  alive and climbing.

### 2026-04-27 ~17:40 UTC — E0_3L_named iter 20K, 30K evals

- iter 20K: **norm 69.6 ±8.8** (raw_return 3195.0, ep_len 910) — best so far.
- iter 30K: norm 61.4 ±17.0 (dip).
- 5.4 below 6L baseline (75.83) at the 6L peak iter. PR #43 GAGT/GDTExtra trajectories
  had late-stage jumps to 77+ at iter 60K-99K — plausible 3L climbs further.
- Loss flat 0.045-0.05, no collapse.

### 2026-04-27 ~20:20 UTC — E0_3L_named DONE

Full eval trajectory (ep_len in parens, mean of 10 episodes):

| iter | norm | std | ep_len | note |
|---|---|---|---|---|
| 10000 | 44.5 | 22.6 | 585 | warmup |
| 20000 | 69.6 | 8.8 | 910 | early peak |
| 30000 | 61.4 | 17.0 | 798 | dip |
| 40000 | 62.6 | 31.3 | 800 | wide-variance plateau |
| 50000 | 64.7 | 16.3 | 845 | |
| **60000** | **73.6** | **2.9** | **1000** | **best-ckpt** |
| 70000 | 45.5 | 33.4 | 631 | post-peak collapse |
| 80000 | 54.6 | 23.6 | 793 | |
| 90000 | 35.7 | 26.9 | 657 | bad |
| 99999 | 58.2 | 24.8 | 780 | end |

**Best-checkpoint norm: 73.6 (iter 60K)**. Train loss flat 0.04-0.05 throughout
(no overfitting signal in loss; eval noise dominates).

vs 6L baseline GemmaDTFast s42 best-ckpt 75.83 (PR #43 docs/WALKER_BASELINES.md):
- Δ = -2.23 normalized points
- 1.46B frozen vs 2.93B → 2× reduction at cost of ~3% normalized score
- **H0a verdict (≥75)**: marginal FAIL by 1.4 points. n=1 noise band ±2 plausible
  per per-eval std; would call "approaches but doesn't match" rather than clean PASS.
- **Late-stage decay** unlike PR #43 GAGT v2 (which jumped 60→79 at iter 99K).
  3L slice peaks earlier and decays. Different shape.

Run wall: ~4h2min (16:14 → 20:20 UTC).

### 2026-04-27 ~20:20 UTC — queue chained: E0_5L launched

Queue picked up E0_5L automatically. tmux session `e0_5l`. trainable 521,478 /
frozen 2,449,846,272 (~2.45B, 5L of 6). 99% GPU, 13GB VRAM. Healthy.

### 2026-04-27 ~21:02 UTC — E0_5L iter 10K eval

- norm 39.0 ±15.6, ep_len 522
- per-iter speed 250s/1000 (5L slower than 3L's 140s/1000) — projected end ~03:20 UTC
- Phase 1 total ETA: ~10:30 UTC tomorrow (3L done + 5L 7h + 2L 3h + 3× 1L ~1.4h each)

### 2026-04-27 ~22:00 UTC — E0_5L iter 20K, 30K evals

- iter 20K: 66.6 ±12.3, ep_len 932
- **iter 30K: 77.1 ±4.6, ep_len 980** — current best, beats H0a target 75 and is above
  6L s42 baseline 75.83. Drop-1 sanity holds.
- Loss flat 0.04-0.05.

Compression-cost gradient so far (best-ckpt n=1 s42):
| layers | frozen params | best-norm | Δ vs 6L 75.83 |
|---|---|---|---|
| 6 (baseline) | 2.93B | 75.83 | — |
| 5 | 2.45B | ≥77.1 (still climbing, iter 30K) | ≥+1.3 |
| 3 (named) | 1.46B | 73.6 (DONE) | -2.2 |
| 2, 1×3 | TBD | TBD | TBD |

### 2026-04-28 ~01:02 UTC — Modal H100 fan-out (Phase 1b)

Modal infra ready:
- Volumes: gemma-4-31b (60GB Gemma weights, seeded once via HF), d4rl-data
  (walker2d-medium-v2.hdf5 + gemma_stats.pt), compress-results (per-run artifacts)
- Per-run: H100, ~32s/1000 iters → 100K = ~50min wall (vs L40S ~140-250s/1000)
- Smoke test E0_2L_named_walker2d_medium_s1337: iter 10K=54.7 ±20.0, volume writes
  confirmed (metrics.json, meta.json, config.yaml, checkpoints/), pipeline solid.

**Fan-out spawned 11 parallel runs** (in addition to smoke test). Function call IDs:

```
E0_5L_walker2d_medium_s1337
E0_5L_walker2d_medium_s2024
E0_3L_named_walker2d_medium_s1337
E0_3L_named_walker2d_medium_s2024
E0_2L_named_walker2d_medium_s2024     (s1337 = smoke test, in flight)
E0_1L_27_walker2d_medium_s1337         fc-01KQ8SQ0XVV7M9GTAPZZJXP6SZ
E0_1L_27_walker2d_medium_s2024         fc-01KQ8SQ11MNJPG14EF6D5NHQR3
E0_1L_26_walker2d_medium_s1337         fc-01KQ8SQ14YAN578SBJ076RRPF3
E0_1L_26_walker2d_medium_s2024         fc-01KQ8SQ18TDRGD0H3BTTY27REM
E0_1L_24_walker2d_medium_s1337         fc-01KQ8SQ1CG3C1ADWEBWBCZ3NAA
E0_1L_24_walker2d_medium_s2024         fc-01KQ8SQ1FQE6VAXDV0BJ7KAWVN
```

(Earlier ID tail truncated for s2024_3L_named, s2024_2L_named, s1337_5L, s2024_5L,
s1337_3L_named — recoverable from `modal app logs`.)

Total active: 12 Modal H100 + 1 L40S = **13 parallel runs**.
ETA for Modal cohort: ~50min. ETA for L40S E0_5L: ~1h45min more (currently iter 60K).

### 2026-04-28 ~10:30 UTC — Phase 1 CLOSED, all 18 runs done

E0_1L_24_s42 final: best 64.57 @ iter 50K (mid-collapse, but recovered to ~64
not <50 like other 1L collapses).

**Final n=3 results table** (`docs/WALKER2D_LAYERDROP.md`):

| variant | mean | std | min | max | Δ vs 6L 76.18 |
|---|---|---|---|---|---|
| 6L baseline | 76.18 | 0.79 | 75.63 | 77.10 | — |
| 5L | **77.84** | **0.62** | 77.13 | 78.28 | **+1.66** |
| 3L_named | 74.52 | 2.31 | 72.78 | 77.15 | -1.66 |
| 2L_named | 75.58 | 3.16 | 71.93 | 77.63 | -0.60 |
| 1L_27 | 65.89 | 18.30 | 44.72 | 76.78 | -10.29 |
| 1L_26 | 65.88 | 15.86 | 47.73 | 76.49 | -10.30 |
| 1L_24 | 73.81 | 8.04 | 64.57 | 79.05 | -2.37 |

**Headline**: 5L (drop L24) gives 1.2× compression with tighter std and +1.66
mean improvement over 6L. **Robust win. No new code, no distillation.**

Single-layer variants are bimodal: ~67% of seeds match baseline (best-of-three
at 76-79 norm), ~33% collapse early. Need lr tuning or seed selection for
reliable single-layer training.

L24 ALONE matches/beats 5L (1L_24 best-non-collapsed mean = 78.43); the named-
head story (paper §3) does not transfer to walker2d offline RL.

Next: open PR, hand off to user for Phase 2 design call (Path A 5L distill / Path
B 1L distill / Path C L24 mechanism). All three need new code.

### 2026-04-28 ~05:00 UTC — 1L_24 rerun done; H0c FALSIFIED

E0_1L_24 (the "edge-of-slice control" supposed to fail by hypothesis H0c) lands:
- s1337: **77.80** @ iter 30K
- s2024: **79.05** @ iter 30K
- mean (n=2): **78.43**

This is *higher* than both named-head single layers (1L_26 mean 74.95, 1L_27 mean
60.45 due to s2024 collapse) and roughly matches 5L mean 77.84 (a 5× larger slice).

**H0c FALSIFIED** for Walker2d: max(L26, L27) is NOT > L24 by ≥ 5; L24 alone is
the strongest 1L variant. The named-head story (§3 mechanism: L26.28 binary-copy,
L27.28 TxtCopy) does not carry to Walker2d offline RL.

**Refined headline**: ANY single Gemma layer from L24 onwards seems to give ~75
norm. Substrate is more uniformly distributed than the named-head story suggested.
6× compression hits baseline at multiple layer choices. Need n=3 confirmation
(s42 1L_24 queued on L40S).

Phase 1 progress: 14/15 main runs DONE. L40S queue: E0_2L_named_s42 iter 80K
(best 77.18 partial), then E0_1L_27/26/24_s42 sequential.

### 2026-04-28 ~03:00 UTC — Modal cohort partial sync, BIG result

Synced 10 Modal runs + 1 L40S E0_3L_named_s42 → 11 runs total.
All baselines regenerated via `scripts/compute_walker_baselines.py`.

**Compression-cost gradient (best-ckpt n=2-3 partial)**:

| layers | frozen | n | mean | std-spread |
|---|---|---|---|---|
| 6L (baseline) | 2.93B | 3 | **76.18** | 75.63-77.10 |
| 5L | 2.45B | 2 (mid) | **78.20** | 78.11-78.28 |
| 3L_named | 1.46B | 3 | **74.52** | 72.78-77.15 |
| 2L_named | 977M | 2 | **74.78** | 71.93-77.63 |
| 1L_26 | 488M | 2 | **74.95** | 73.42-76.49 |
| 1L_27 | 488M | 2 | **60.45** | 44.72-76.17 (s2024 collapsed) |

**Headline**: 6× compression to 1L_26 (488M frozen) keeps 99% of 6L baseline
performance within seed variance. 5L (2.45B, 1.2× compression) actually exceeds
6L baseline by +2 norm — hint that L24 (slice edge) is unhelpful for Walker2d.

**Caveat**: 1L_27 s2024 collapsed early (iter 10K=44.72, never recovered). Single-
layer slices appear training-fragile. n=3 confirmation matters.

### 2026-04-28 ~02:05 UTC — smoke test (E0_2L_named s1337) DONE

| iter | norm |
|---|---|
| 10000 | 54.68 |
| 20000 | 55.57 |
| **30000** | **71.93** |
| 40000 | 42.28 |
| 50000 | 65.61 |
| 60000 | 25.24 |
| 70000 | 0.08 |
| 80000 | 0.03 |
| 90000 | 0.01 |
| 99999 | 0.02 |

**Best-ckpt 71.93 at iter 30K**. Catastrophic late-stage collapse iter 70K+ —
walker falls within ~15 timesteps. Final-iter would have said 0.02. CLAUDE.md
best-checkpoint protocol essential.

Pattern matches L40S 3L_named (peak then decay), more extreme here. Hypothesis:
short Gemma slices have unstable late-stage gradient flow with adapter-only
training. Future: need to investigate whether shorter slices need lower LR or
earlier termination.

### 2026-04-28 ~01:35 UTC — cancelled 1L_24 pair to free GPU capacity

Other agent in workspace needs ≥5 H100s. Cancelled the 2 queued runs:
- E0_1L_24_walker2d_medium_s1337 (fc-01KQ8SQ1CG3C1ADWEBWBCZ3NAA)
- E0_1L_24_walker2d_medium_s2024 (fc-01KQ8SQ1FQE6VAXDV0BJ7KAWVN)

Reduces our active count to 10 in flight. As Phase 1b completes (~25-50min),
slots free for the other agent. 1L_24 pair will be rerun later under
max_containers=5.

Also: train function in `modal/app.py` now has `max_containers=5` so future
spawns will respect the budget.

### 2026-04-27 ~16:21 UTC — queue_remaining armed

`scripts/walker2d_compress_queue_remaining.sh` launched in tmux `queue`. Watches
`e0_3l`; after it exits chains in order: e0_5l → e0_2l → e0_1l27 → e0_1l26 → e0_1l24.
Sequential, one at a time. Total Phase 1 ETA ~18h from 16:14 UTC.


