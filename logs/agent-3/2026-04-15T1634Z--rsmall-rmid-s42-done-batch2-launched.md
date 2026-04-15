# 2026-04-15T16:34Z — Rsmall_s42 + Rmid_s42 DONE, Rbig_s42 + Rsmall_s1337 launched

## Finished runs (committed to exp/random_caps @ b653c57)

### Rsmall_s42 — 14 M frozen random, 2 layers d=768

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.205 | **0.317** | 0.373 | 0.403 | 0.454 | 0.476 | 0.484 | 0.489 |

best_L20=0.317  best_L30=0.373  best_L60=0.448  best_avg_ood=0.446

### Rmid_s42 — 50 M frozen random, 4 layers d=1024

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.214 | **0.322** | 0.381 | 0.411 | 0.452 | 0.469 | 0.478 | 0.482 |

best_L20=0.305  best_L30=0.361  best_L60=0.433  best_avg_ood=0.431

### Summary so far vs A5_control (still running)

| variant | params | L20 | L30 | L60 | L120 |
|---|---|---|---|---|---|
| Rsmall_s42 (14M frozen random) | 14 M | 0.317 | 0.373 | 0.454 | 0.489 |
| Rmid_s42 (50M frozen random) | 50 M | 0.322 | 0.381 | 0.452 | 0.482 |
| A5_control_s42 (projected from ~step 36k) | ~Gemma L24-29 | ~0.001 | ~0.15 | ~0.34 | ~0.44 |

**Scaling 14M → 50M did nothing.** L20 went 0.317 → 0.322 (slightly worse), L60 went 0.454 → 0.452 (tied). L30 went 0.373 → 0.381 (slightly worse). The curve flatlines in the 14M-50M band.

R_big (101M) is now the critical remaining point: does 2× more capacity break out of the plateau?

## Launched on freed slots

- **Rbig_s42** — 101 M frozen random, 8 layers d=1024. tmux `Rbig_s42`, worktree ~/bg-caps.
- **Rsmall_s1337** — seed variance for Rsmall (14 M). tmux `Rsmall_s1337`.
- A5_control_s42 still running (step 40434, ~10k remaining, finish ~17:09Z).

GPU 20 GB / 99%. 3 slots full.

## Still queued

- Rmid_s1337 (wait for A5_control_s42 to free a slot)
- Rbig_s1337
- A5_control_s1337

## Primary

No update. `exp/A5_mem_init_fix` still `088dfc3`.

## Next wakeup

1200s (20 min). Verify new launches don't OOM, check first evals, handle A5_control_s42 finish.
