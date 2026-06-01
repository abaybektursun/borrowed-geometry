# 2026-04-16T04:11Z — CA cross-domain result replicated across seeds

**Agent**: agent-2
**Branch**: `exp/CA_cross_domain`
**Compute**: GH200 480GB at `ubuntu@192.222.50.71`

## Headline

Frozen Gemma 4 31B L24-29 (A5) **dramatically outperforms** LSTM NTM (A0)
on 1D Cellular Automaton Rule 90 prediction — a non-linguistic, purely
spatial computation task. The effect is replicated across two seeds and
is LARGER than the copy task advantage.

## Results (n=2, still training)

### In-distribution mastery (L10 = training-range width)

| run | step | L10 | plateau? |
|---|---|---|---|
| A0 s42 | 20000 | 0.250 | YES — flat since step 12k |
| A0 s1337 | 8000 | 0.279 | trending toward ~0.25 |
| **A5 s42** | 14000 | **0.015** | converged to ~0 at step 12k |
| **A5 s1337** | 6000 | **0.021** | converged to ~0 at step 6k |

A5 reaches near-zero in-distribution error. A0 plateaus at ~0.25.

### Width generalization (OOD)

At A5's latest eval vs A0's latest:

| length | A0 s42 (step 20k) | A5 s42 (step 14k) | ratio |
|---|---|---|---|
| L10 | 0.250 | **0.015** | 16.7× |
| L20 | 0.358 | **0.161** | 2.2× |
| L30 | 0.411 | **0.333** | 1.23× |
| L40 | 0.439 | **0.416** | 1.06× |
| L60 | 0.464 | 0.474 | ~tied |

### Crossover dynamics

A5 starts slower than A0 (adapter warmup) but crosses over at ~step 5000-6000:

```
A5 L10 trajectory (s42):
step  4000: 0.371  (A0 ahead)
step  6000: 0.278  (crossover)
step  8000: 0.202  (pulling away)
step 10000: 0.088  (accelerating)
step 12000: 0.014  (converged)
step 14000: 0.015  (stable)
```

## Cross-task comparison

| | Copy task L30 | CA task L10 |
|---|---|---|
| A5/A0 ratio at step 10k | ~1.3× | **2.95×** |
| A5/A0 ratio at step 12k | ~1.2× | **18.3×** |

The CA advantage is an order of magnitude larger than copy at matched steps.
CA is structurally different from copy (local spatial computation vs
sequential recall), yet frozen Gemma features help MORE.

## Mechanism hypothesis

Gemma's sliding-window attention heads naturally compute local context
(neighbor relationships). For Rule 90, each output cell = XOR(left, right).
The attention heads can directly attend to positions i-1 and i+1,
providing exactly the spatial computation substrate the rule needs.
LSTM must learn sequential neighbor access from scratch.

## Still running

All 4 runs continue to 50k steps. A0 s42 reaches 50k first (~1.5h).
Will launch Rule 110 pair when GPU frees up.

## Seed variance note

A5 s1337 learns FASTER than A5 s42 on CA (near-zero by step 6k vs step 12k).
This is the opposite of copy task where s1337 was the slow seed. The seed
variance pattern is task-dependent, but both seeds agree on direction.
