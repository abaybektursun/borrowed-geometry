# 2026-04-16T05:00Z — Rule 110 and depth signals on CA

## Rule 110 (Turing-complete) — A5 14× ahead at step 4000

| metric | A0 | A5 | ratio |
|---|---|---|---|
| L10 | 0.244 | **0.017** | 14.4× |
| L20 | 0.321 | **0.134** | 2.4× |

Crossover happened before step 2000 (faster than Rule 90's step 5-6k).
A5 on R110 converges faster than A5 on R90 — possibly because R110's
output bias (75% ones) gives the optimizer an easier starting gradient.

## A6 (L36-41) on Rule 90 — faster adapter warmup than A5

| backbone | L10 @ step 4k | vs A0 |
|---|---|---|
| A0 LSTM | 0.331 | baseline |
| A5 L24-29 | 0.371 | behind at step 4k |
| **A6 L36-41** | **0.289** | **ahead** |

A6 crosses A0 at step 4k. A5 doesn't cross until step 5-6k. The
post-valley depth advantage from copy task transfers to CA.

## R90 final-run status

| run | L10 | L20 | L30 | step |
|---|---|---|---|---|
| A5 s42 | 0.0001 | **0.001** | 0.286 | 36k |
| A5 s1337 | 0.0001 | **0.003** | 0.267 | 28k |
| A0 s42 | 0.250 | 0.351 | 0.410 | 50k DONE |
| A0 s1337 | 0.224 | 0.325 | 0.405 | 43k |

## Runs in flight (6 processes, 47GB/480GB)

- R90: A5 s42 (36k/50k), A0 s1337 (43k/50k), A5 s1337 (28k/50k)
- R110: A0 s42 (6k/50k), A5 s42 (4k/50k)
- A6 R90: s42 (4k/50k)
