# 2026-04-15T17:12Z — A5_control_s42 DONE, Rmid_s1337 launched

## `A5_control_s42` — COMPLETE (commit `838d9d5`)

**Final eval step 49999**:

| L10 | L20 | L30 | L40 | L60 | L80 | L100 | L120 |
|---|---|---|---|---|---|---|---|
| 0.000 | **0.000** | **0.135** | 0.237 | 0.336 | 0.388 | 0.416 | 0.443 |

Matches broken-memory baseline A5_s42 within rounding (baseline: L30=0.137 L60=0.339 L120=0.437). Confirms A5_control protocol (stats_matcher on, NTM heads frozen, 50k steps) reproduces the existing frozen-Gemma regime.

## Agent-3 capacity sweep so far (all s42)

| variant | backbone | final L20 | final L30 | final L60 | final L120 |
|---|---|---|---|---|---|
| Rsmall_s42 (14M frozen random) | 2L d=768 | 0.317 | 0.373 | 0.454 | 0.489 |
| Rmid_s42 (50M frozen random) | 4L d=1024 | 0.322 | 0.381 | 0.452 | 0.482 |
| Rbig_s42 (101M frozen random) | 8L d=1024 | *in flight, step 12k* | | | |
| A5_control_s42 (Gemma L24-29) | 60 layers, ~2.93B frozen slice | **0.000** | **0.135** | **0.336** | **0.443** |

The A5 number is the anchor. Every R variant so far lands at L20 ≈ 0.32, L30 ≈ 0.37, L60 ≈ 0.45. A5 reaches L20=0, L30=0.135 — on L20 the gap is ~300× (bit_err), on L30 ~2.7×, on L60 ~1.35×. The gap *shrinks with eval length* which is counter-intuitive: frozen Gemma doesn't dominate the extremes, it dominates the parts the R variants can't even fit (training range).

## Rbig_s42 mid-training — still in the plateau

| eval step | L20 | L30 | L60 |
|---|---|---|---|
| 10000 | 0.362 | 0.404 | 0.443 |
| 12000 | 0.355 | 0.400 | 0.445 |

Slow downward trend same as Rsmall/Rmid. Projected final L20 ~0.30, same band. 101M frozen random not breaking out.

## Rsmall_s1337 mid-training — mirrors s42

| eval step | L20 | L30 | L60 |
|---|---|---|---|
| 10000 | 0.365 | 0.401 | 0.463 |
| 12000 | 0.355 | 0.393 | 0.446 |

Same plateau trajectory as Rsmall_s42 at the same step. Seed variance low.

## Launched: `Rmid_s1337`

tmux `Rmid_s1337` on GH200. Just freed slot from A5_control_s42's finish. GPU now 9 GB / 99% (Rmid_s1337 loading, will settle at ~20-25 GB total across 3 parallel).

## Still queued

- Rbig_s1337 (8-layer 101M)
- A5_control_s1337

2 remaining. Will launch as more slots free.

## Primary

No update. `exp/A5_mem_init_fix` still 088dfc3, ~10.7 h stale. Ignore.

## Next wakeup

1500s (25 min). Mid-training checks on all 3 + Rmid_s1337 OOM verification.
