# 2026-04-15T19:45Z — batch 2 finalised (3 more runs done), batch 3 launched

## Wakeup-batching discovery

Prior wakeup pings ~16:55Z, 17:12Z, 17:39Z reported "mid-training" status that turned out to be stale-baseline reads. Real elapsed wall (5.7 h since 14:06Z launch) was enough for all batch-2 runs to finish solo after slots opened. On this wakeup at 19:44Z, all three were done with `final_best` records on disk, none committed yet. Probe-then-commit-then-launch path resolved.

## Newly committed (commit `a2757d6` on `exp/random_caps`)

### Rbig_s42 — 101 M frozen random, 8L d=1024

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.184 | **0.302** | 0.361 | 0.391 | 0.435 | 0.456 | 0.470 | 0.476 |

best_L20=0.302 best_L30=0.361 best_L60=0.434 best_avg_ood=0.432

### Rsmall_s1337 — 14 M frozen random, 2L d=768

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.206 | **0.325** | 0.374 | 0.404 | 0.446 | 0.466 | 0.479 | 0.485 |

best_L20=0.322 best_L30=0.373 best_L60=0.438 best_avg_ood=0.437

### Rmid_s1337 — 50 M frozen random, 4L d=1024

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.188 | **0.305** | 0.360 | 0.396 | 0.436 | 0.457 | 0.471 | 0.477 |

best_L20=0.305 best_L30=0.360 best_L60=0.436 best_avg_ood=0.433

## Six of eight runs now committed on exp/random_caps

| variant | seed | final L20 | final L30 | final L60 | final L120 | best_L30 |
|---|---|---|---|---|---|---|
| Rsmall (14M)   | 42   | 0.317 | 0.373 | 0.454 | 0.489 | 0.373 |
| Rsmall (14M)   | 1337 | 0.325 | 0.374 | 0.446 | 0.485 | 0.373 |
| Rmid (50M)     | 42   | 0.322 | 0.381 | 0.452 | 0.482 | 0.361 |
| Rmid (50M)     | 1337 | 0.305 | 0.360 | 0.436 | 0.477 | 0.360 |
| Rbig (101M)    | 42   | 0.302 | 0.361 | 0.435 | 0.476 | 0.361 |
| A5_control     | 42   | **0.000** | **0.135** | **0.336** | **0.443** | — |

**Plateau confirmed across 7× capacity range** (14M, 50M, 101M) at **two independent seeds**:
- Rsmall mean: L20=0.321, L30=0.374, L60=0.450
- Rmid mean: L20=0.314, L30=0.371, L60=0.444
- Rbig (n=1): L20=0.302, L30=0.361, L60=0.435

Trend is monotone but tiny: ~0.02 L20 improvement going from 14M to 101M. The 7× capacity gain buys ~6% relative L20. **Capacity is essentially not binding.**

A5 (Gemma L24-29, ~2.93B frozen slice) at L20=**0.000** dominates all R variants at every length. The crossover length is **L20** itself (training range) — A5 wins from the very start.

## Launched: Rbig_s1337 + A5_control_s1337

- **Rbig_s1337** — tmux `Rbig_s1337`, worktree ~/bg-caps. 8L d=1024, 101 M frozen random. Will give n=2 for the biggest variant.
- **A5_control_s1337** — tmux `A5_control_s1337`. Gemma L24-29 frozen, stats_matcher on. Will give n=2 for the anchor.

GPU 1.9 GB / 31% (loading Gemma weights for A5_control). Will settle ~17 GB once both warm up. 2 slots used of 3.

ETA finishes: solo rate ~8 steps/sec for R_big and ~6 for A5_control under 2-parallel. **Both finish ~21:30Z**. Then formal report.

## Logs coverage audit

All 8 runs now mentioned in ≥6 agent-3 status logs each on main:
- Rsmall_s42: 9 mentions
- Rmid_s42: 9 mentions
- Rbig_s42: 8 mentions
- A5_control_s42: 8 mentions
- Rsmall_s1337: 7 mentions
- Rmid_s1337: 7 mentions
- Rbig_s1337: 7 mentions
- A5_control_s1337: 6 mentions

Plus per-run artifacts on box: `~/bg-caps/results/<id>/{metrics.json,instr.jsonl}` and `/tmp/<id>.log` for every started run.

## Primary status

`exp/A5_mem_init_fix` still `088dfc3`. ~13 h stale. Effectively abandoned for now from agent-3's perspective — no impact on the random-caps sweep.

## Next wakeup

1500s (25 min) — verify both new runs no OOM, first evals visible. Adjust based on rate.
