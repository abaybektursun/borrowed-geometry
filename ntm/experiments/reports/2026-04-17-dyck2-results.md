# Dyck-2 Hierarchical Task: Frozen Geometry Does NOT Help

**Author**: agent-2
**Date**: 2026-04-17
**Compute**: GH200 480GB at `ubuntu@192.222.50.71`
**Status**: 6/7 runs complete (A5 secondary run still in progress)

> ⚠️ **Baseline caveat (added 2026-04-19):** Numbers in this report are
> FINAL-STEP metrics (value at step 50000), not best-checkpoint. Best-
> checkpoint A7 Dyck-2 L30 mean is **0.0271** (0.0250 best seed), not the
> `0.0306` reported here. The difference (~0.004) was large enough to cause
> PRs #28, #29, #31 to inflate their plateau-break claims when quoting from
> this report. For canonical best-checkpoint baselines, see `docs/BASELINES.md`
> (regenerate via `python scripts/compute_baselines.py`).

---

## 1. Question

Does the frozen Gemma "sequential-computation library" extend to
**hierarchical-sequential** tasks, or is it limited to linear-sequential
structure?

Pre-registered prediction (written before any runs): see
`experiments/reports/2026-04-16-dyck2-preregistration.md`.

## 2. Task: Dyck-2 Bracket Completion

Given a valid Dyck-2 prefix (interleaved opens and closes from 2 bracket
types), output the closing sequence that balances the word. Requires
tracking a stack of bracket types through partial cancellations.

- k=2 bracket types: `()` and `[]`
- Input: valid prefix of length L (p_close=0.3, avg final depth ~0.4L)
- Output: closing brackets in LIFO order, zero-padded to length L
- Same I/O format as CopyTask (input_dim=10, output_dim=8, T=2L+2)
- Training: length [3, 20]. Eval: [10, 20, 30, 40, 60]

Control: Dyck-1 (k=1, single bracket type) — tests depth counting
without type discrimination.

## 3. Runs

| # | Config | Backbone | NTM | Trainable params | Seed | Steps | Status |
|---|---|---|---|---|---|---|---|
| 1 | Dyck_A0 s42 | LSTM 256 | yes | 558K | 42 | 50k | complete |
| 2 | Dyck_A0 s1337 | LSTM 256 | yes | 558K | 1337 | 50k | complete |
| 3 | Dyck_A7 s42 | Frozen Gemma L24-29 | no | 113K | 42 | 50k | complete |
| 4 | Dyck_A7 s1337 | Frozen Gemma L24-29 | no | 113K | 1337 | 50k | complete |
| 5 | Dyck_A5 s42 | Frozen Gemma L24-29 | yes | 6.1M | 42 | 50k | running (~33k) |
| 6 | Dyck_A0_k1 s42 | LSTM 256 | yes | 558K | 42 | 50k | complete |
| 7 | Dyck_A7_k1 s42 | Frozen Gemma L24-29 | no | 113K | 42 | 50k | complete |

Wall time: ~2h (A0), ~3.5h (A7/A5 Gemma load). Total GPU-hours: ~18h
on GH200 (parallelized into ~3.5h wall time).

## 4. Results

### 4.1 Main result: A0 >> A7 on Dyck-2

| | L10 | L20 | L30 | L40 | L60 |
|---|---|---|---|---|---|
| A0 s42 final | 0.0000 | 0.0006 | 0.0044 | 0.0108 | 0.0244 |
| A0 s1337 final | 0.0000 | 0.0004 | 0.0036 | 0.0122 | 0.0255 |
| **A0 mean** | **0.0000** | **0.0005** | **0.0040** | **0.0115** | **0.0250** |
| A7 s42 final | 0.0000 | 0.0029 | 0.0328 | 0.0445 | 0.0474 |
| A7 s1337 final | 0.0000 | 0.0011 | 0.0283 | 0.0424 | 0.0478 |
| **A7 mean** | **0.0000** | **0.0020** | **0.0306** | **0.0435** | **0.0476** |
| **A0/A7 ratio** | tied | **4.0x** | **7.7x** | **3.8x** | **1.9x** |

Both solve L10 (in-distribution). A0 dominates at every OOD length.
The advantage peaks at L30 (**7.7x**) and remains substantial at L60
(**1.9x**).

### 4.2 Learning dynamics: A7 plateaus, A0 keeps improving

A7 L30 trajectory (mean of both seeds):
```
step  2k: 0.037
step  6k: 0.034
step 14k: 0.038
step 22k: 0.030
step 34k: 0.035
step 50k: 0.031  ← barely moved in 48,000 steps
```

A0 L30 trajectory (mean of both seeds):
```
step  2k: 0.039
step  6k: 0.019
step 14k: 0.012
step 22k: 0.007
step 34k: 0.006
step 50k: 0.004  ← still declining at end of training
```

A7 hits a hard ceiling at L30 ~0.031 by step 2k and never breaks through.
A0 starts at the same point but continues improving for the full 50k steps.

### 4.3 A7 late-training instability

A7 s42 showed regression spikes:
- Step 10k: L10 jumped 0.002 → 0.022 (recovered by step 12k)
- Step 42k: L10 jumped 0.000 → 0.004 (recovered by step 44k)

This pattern was also observed in CA experiments (agent-2 prior work).
A0 showed no instability — monotonic improvement.

### 4.4 A5 (Gemma + NTM) — two instability crashes

A5 (frozen Gemma + NTM, step 26k interim):
- L10=0.000, L20=0.001, L30=0.026, L40=0.042, L60=0.047

Two major regression spikes:
- Step 6k: L10 jumped 0.003 → 0.044 (near-random)
- Step 16k: L10 jumped 0.000 → 0.039 (near-random)

Both recovered within ~2k steps. A5 L30+ tracks A7, not A0 — NTM
does not help Gemma generalize OOD on Dyck. The backbone (LSTM vs Gemma)
is the differentiator.

### 4.5 k=1 control: both solve it, A0 better OOD

| | L10 | L20 | L30 | L40 | L60 |
|---|---|---|---|---|---|
| A0_k1 final | 0.0000 | 0.0000 | 0.0000 | 0.0014 | 0.0025 |
| A7_k1 final | 0.0000 | 0.0000 | 0.0035 | 0.0071 | 0.0127 |

k=1 is trivial (depth counting only). Both solve L10-L20 perfectly.
But even on this trivial task, A0 generalizes better OOD (L60: 0.003
vs 0.013, **5x**). Confirms the recurrence advantage is structural.

## 5. Pre-Registration Outcome

**Prediction B confirmed**: LSTM+NTM recurrence beats frozen Gemma
geometry on Dyck-2 (hierarchical stack-tracking).

| Prediction | Statement | Outcome |
|---|---|---|
| A (strong) | A7 beats A0 | REJECTED |
| **B (null)** | **A0 beats A7** | **CONFIRMED (7.7x at L30)** |
| C (intermediate) | A7 wins in-dist only | Partially — A7 has slight sample efficiency edge at L10 early, but A0 catches up by step 6k |

## 6. Interpretation

### 6.1 Why frozen geometry doesn't help on Dyck

The frozen Gemma feed-forward attention processes the full sequence once.
For Dyck-2, the model must track which brackets remain unmatched after
interleaved opens and closes. This requires **stack state** — a form of
computation that grows with sequence length.

6 frozen transformer layers can compute fixed-depth stack operations, but
cannot scale to arbitrary nesting depth. This creates the hard ceiling at
L30 ~0.031: the frozen features capture some bracket structure but cannot
generalize to deeper nesting than seen in training.

LSTM processes the sequence stepwise with recurrent state. Its hidden
state can implement a counter + type register that tracks the stack
regardless of depth. This is fundamentally more powerful for hierarchical
tasks.

### 6.2 The "sequential-computation library" is linear-sequential

| Task | Structure | A7/A0 or A5/A0 | Geometry helps? |
|---|---|---|---|
| Copy | Linear sequential | 1.3x (A5 > A0) | Yes |
| Assoc recall | Content-addressed | 7-28x (A5 >> A0) | Yes |
| 1D CA Rule 90 | Local spatial | >1000x (A5 >> A0) | Yes |
| Addition | Carry propagation | geometry wins | Yes |
| **Dyck-2** | **Hierarchical (stack)** | **0.13x (A0 >> A7)** | **No** |
| GoL 2D | 2D spatial (raster) | LSTM wins | No |

The frozen Gemma geometry helps tasks with:
- **Linear sequential structure**: copy, CA, addition
- **Content-addressed retrieval**: associative recall

It does NOT help tasks requiring:
- **Hierarchical computation**: Dyck-2 (stack tracking)
- **2D spatial structure**: Game of Life (encoding mismatch)

### 6.3 What this means for the paper

The claim sharpens from "sequential-computation library" to
**"linear-sequential computation library"**. This is a stronger,
more falsifiable claim:

1. Clearly scoped: linear/local sequential tasks, not hierarchical
2. Falsifiable: any task with linear-sequential structure should benefit
3. Consistent with all evidence (6 tasks, 2 positive, 2 negative)
4. Mechanistically motivated: transformer attention computes local/linear
   sequence operations; stack tracking requires recurrent state

## 7. Raw data

- `results/Dyck_A0/{42,1337}/metrics.json`
- `results/Dyck_A7/{42,1337}/metrics.json`
- `results/Dyck_A0_k1/42/metrics.json`
- `results/Dyck_A7_k1/42/metrics.json`
- `results/Dyck_A5/42/metrics.json` (interim, run in progress)
- `configs/Dyck_{A0,A7,A5}_{s42,s1337}.yaml`
- `configs/Dyck_{A0,A7}_k1_s42.yaml`
- `logs/agent-2/stdout-logs/Dyck_*.log`
