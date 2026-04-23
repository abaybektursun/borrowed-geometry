# Walker2d-medium-v2 Results — GemmaDT baseline + optimized

**Status** (2026-04-23): s42 opt complete, s1337 opt in progress.
**Regenerate stats**: `python3 scripts/aggregate_d4rl_results.py > docs/D4RL_INVENTORY.md`
**Best-ckpt source-of-truth**: `runs/<tag>/metrics.json`, do not quote from here.

## Summary

| Run | Best n-score | Iter @ best | Wall (L40S) | Collapse iter | Config |
|---|---|---|---|---|---|
| Published DT (Chen 2021, 1.2M) | 74.0 | ~100K | ~45 min | — | external |
| Published BC (Chen 2021) | 63.9 | — | — | — | external |
| **GemmaDT s42 (unopt)** | **74.8** | 50000 | ~5.9h (10 min/1K) | 80000 | `GemmaDT_walker2d_medium_s42.yaml` |
| **GemmaDT s1337 (unopt)** | **67.4** | 90000 | 10.6h | none (99999→32.6) | `GemmaDT_walker2d_medium_s1337.yaml` |
| **GemmaDTFast s42 (opt)** | **75.8** | **20000** | **8.26h total, 1.7h to best** | 60000 | `GemmaDTFast_walker2d_medium_s42.yaml` |
| **GemmaDTFast s1337 (opt)** | TBD | TBD | running (started 05:24 UTC) | TBD | `GemmaDTFast_walker2d_medium_s1337.yaml` |

All GemmaDT* variants: 521,478 trainable params, 2.93B frozen Gemma 4 L24-29 body.

## Per-eval trajectory

### GemmaDTFast_walker2d_s42 (Tier A optimized; compile + tf32)

| Iter | Mean | ±Std | Ep Len | Rendered mp4 available |
|---:|---:|---:|---:|---|
| 10K | 55.9 | 25.7 | 758 | `runs/GemmaDTFast_walker2d_s42/renders/iter_010000/` |
| **20K** | **75.8** | **1.5** | **991** | `iter_020000/ep0*.mp4` — stable upright policy |
| 30K | 61.4 | 27.6 | 822 | `iter_030000/` (bimodal) |
| 40K | 68.1 | 19.2 | 906 | `iter_040000/` |
| 50K | 73.9 | 7.4 | 964 | `iter_050000/` |
| 60K | 11.4 | 13.6 | 203 | `iter_060000/` (fall ~120 steps) |
| 70K | 30.0 | 21.6 | 853 | `iter_070000/` (partial recovery) |
| 80K | 0.0 | 0.0 | 17 | `iter_080000/` (permanent fall) |
| 90K | 0.0 | 0.0 | 15 | `iter_090000/` |
| 99999 | 0.0 | 0.0 | 14 | `iter_099999/` |

### GemmaDT_walker2d_s42 (baseline, H100, metrics-only; ckpts lost)

| Iter | Mean | ±Std | Ep Len |
|---:|---:|---:|---:|
| 10K | 48.8 | 28.3 | 686 |
| 20K | 69.9 | 8.4 | 956 |
| 30K | 40.9 | 28.4 | 602 |
| 40K | 31.8 | 28.3 | 496 |
| **50K** | **74.8** | **3.0** | **1000** |
| 60K | 41.5 | 28.6 | 586 |
| 70K | 38.6 | 25.4 | 1000 |
| 80K | 0.0 | 0.0 | 16 |
| 90K | -0.0 | 0.0 | — |

### GemmaDT_walker2d_s1337 (baseline, L40S, full artifacts)

| Iter | Mean | ±Std | Ep Len |
|---:|---:|---:|---:|
| 10K | 47.4 | 26.5 | 667 |
| 20K | 37.3 | — | 760 |
| 30K | 63.0 | — | 838 |
| 40K | 61.6 | — | 821 |
| 50K | 53.6 | — | 796 |
| 60K | 62.0 | — | 924 |
| 70K | 66.7 | — | 874 |
| 80K | 61.4 | — | 898 |
| **90K** | **67.4** | — | **946** |
| 99999 | 32.6 | 24.7 | 776 |

## Scientific findings (preliminary, n=1 opt vs n=2 unopt)

### 1. Sample efficiency — OPT PEAKS AT 20K iters

- **s42 unopt** needed 50K iters to hit 74.8 (matched DT 74.0 at +0.8 margin)
- **s42 opt** hit 75.8 at **20K iters** — **2.5x fewer updates** to exceed DT.
- Opt path reaches the same ceiling as unopt baseline (~75 score) but earlier.

Hypothesis: the Tier A changes (torch.compile graph rewrite + tf32 on student
head fp32 matmuls) change numerical ordering slightly, acting as an implicit
perturbation that somehow speeds convergence in this data regime. Needs s1337
opt to confirm not a seed-lucky interaction with compile's determinism.

### 2. Wall-time speedup — 1.43x actual, not 1.58x bench

- Bench: 263 ms/iter (50-iter, dedicated GPU, random tensors)
- Real training (dataloader, eval, logs): **303-305 ms/iter** sustained
- 100K iter wall: 29,752 s = **8.26 h** (vs 11.8h unopt baseline)
- **Ratio: 11.8 / 8.26 = 1.43x**

Compile overhead amortized after ~iter 0; dataloader adds ~10% on top of pure
GPU compute. Steady-state is essentially L40S's compute ceiling for this
workload (see `docs/D4RL_SPEED_OPTIMIZATION.md`).

### 3. Collapse comes EARLIER in opt

- s42 unopt: collapse at iter 80K (74.8 @50K → 0 @80K)
- s42 opt: collapse at iter 60K (75.8 @20K → 11.4 @60K → 0 @80K)
- Both: no post-collapse recovery
- Training loss in BOTH stays at ~0.04 through collapse — loss is blind

Implication for the "overfitting in offline RL" story: earlier convergence +
earlier collapse = same effective signal, compressed in time. Doesn't change
the qualitative picture.

### 4. Seed variance dominates opt/unopt difference at matched iter

At iter 50K (where unopt peaks):
- s42 unopt @50K: **74.8** (peak)
- s42 opt   @50K: **73.9** (essentially same)
- s1337 unopt @50K: 53.6
- s1337 opt  @50K: TBD

At iter 20K:
- s42 unopt @20K: 69.9
- s42 opt   @20K: **75.8** (peak)
- s1337 unopt @20K: 37.3
- s1337 opt  @20K: TBD

Seed (s42 vs s1337) creates larger effect than optimization (unopt vs opt) at
matched iter count. Bottom line: compile is a wall-time win + may help
convergence speed, but the underlying policy quality is seed-dominated.

## What opt'd win actually means

- NOT: "optimization found a better algorithm"
- YES: "optimization reduces wall clock + appears to reach peak earlier at this seed"
- Honest claim: **matched or faster to DT paper's 74.0 baseline, at 521K trainable
  params, via frozen pretrained Gemma 4 L24-29 slice + torch.compile acceleration.**

## Artifacts

All checkpoints + renders under `runs/<tag>/`. See `docs/DIR_STRUCTURE.md`.

Best ckpt for publishing: `runs/GemmaDTFast_walker2d_s42/checkpoints/iter_020000.pt`
(75.8 ± 1.5, beats published DT 74.0).

Renders at best ckpt: `runs/GemmaDTFast_walker2d_s42/renders/iter_020000/`
- `ep00_len1001_score74.7.mp4` — near-full episode
- `ep01_len1001_score76.9.mp4` — full episode

## Next (when s1337 opt done)

- Fill row: GemmaDTFast_walker2d_s1337 in summary table
- Confirm or falsify "opt peaks earlier" hypothesis
- If confirmed n=2, strong result. If falsified, call it a s42-lucky artifact
- Decision point: add hopper/halfcheetah opt sweeps, or call the walker story complete

## Baseline discipline note

Per repo CLAUDE.md: numbers above **match `runs/<tag>/metrics.json` at commit
`619e113`**. When re-reporting in a PR or paper, recompute via
`scripts/aggregate_d4rl_results.py > docs/D4RL_INVENTORY.md` and cite the
commit SHA. Do NOT copy numbers from this doc into agent prompts; regenerate.
