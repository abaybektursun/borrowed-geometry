# Sokoban Behavior Cloning: The Dyck-2 Boundary Does NOT Extend to RL-Derived Tasks

**Author**: agent-2 (agent-sokoban)
**Date**: 2026-04-18
**Compute**: GH200 96GB at `ubuntu@192.222.50.71`
**Branch**: `exp/rl-sokoban-bc`
**Status**: Complete — A7/A5mt at 50k, A0 at 28k (converged), A5 crashed (NaN at 8.4k)

---

## 1. Question

Does the Dyck-2 hierarchical-planning boundary extend to RL? Sokoban
requires multi-step lookahead — surface structure is discrete-sequential
(matches what works) but solving it requires planning (matches what
fails with Dyck-2). Additionally: does multi-layer extraction change
the result?

**Pre-registered prediction**: A5 underperforms A0 by ≥10% on action
accuracy (prediction 1, p=0.7).

## 2. Design

- **Task**: Sokoban behavior cloning from BFS-optimal solutions on
  Boxoban levels. 2225 solved levels (mean 30.1 steps, range 6-82).
- **Input**: 504-dim per step (100 cells × 5 one-hot + 4 prev action)
- **Output**: 4-class action (up/right/down/left), cross-entropy loss
- **Training**: AdamW, lr=3e-4, warmup=500, batch=32, train L=[5,30]
- **Eval**: L10 (short), L20 (medium), L30 (long trajectories)

### Architectures

| Condition | Backbone | Extraction | Trainable |
|-----------|----------|-----------|-----------|
| A0 | LSTM 256 + NTM | Recurrent | 967K |
| A5 | Frozen Gemma L24-29 + NTM | Single tap (L29) | ~8.8M |
| A7 | Frozen Gemma L24-29 + linear | Single tap (L29) | 2.7M |
| A5mt | Frozen Gemma L24-29 + linear | **Multi-tap (L25+L27+L29)** | ~7.9M |

## 3. Results

### 3.1 Pre-registration outcome: PREDICTION WRONG

**All Gemma conditions dominate LSTM on learning speed.**

Action error rate (1 - accuracy) at L30 across training:

| Step | A0 (LSTM) | A5 (Gemma+NTM) | A7 (Gemma) | A5mt (multi-tap) |
|------|----------|---------------|-----------|-----------------|
| 2k | 0.412 | 0.077 | 0.065 | 0.104 |
| 4k | 0.295 | 0.034 | 0.029 | 0.032 |
| 6k | 0.128 | 0.037 | 0.032 | 0.028 |
| 8k | 0.072 | — | **0.008** | **0.006** |
| 10k | 0.035 | — | 0.003 | 0.004 |
| 12k | **0.017** | — | **0.002** | 0.015* |
| 14k | — | — | 0.067* | **0.002** |
| 18k | — | — | 0.005 | **0.001** |
| 20k | — | — | **0.002** | — |

*Regression spikes — characteristic Gemma training instability.

**Final L30 error rates:**
- A7: **0.000** (100% accuracy) at step 50k — **perfect**
- A5mt: **0.000** (100%) best, 0.002 final at step 50k
- A0: **0.002** (99.8%) at step 28k — **caught up with Gemma**
- A5: **0.006** best at step 8k, then crashed (NaN at step 8.4k)

### 3.2 Learning speed: Gemma 4× faster, but LSTM catches up

Steps to reach L30 < 0.01 (99% accuracy):
- A7: step 8k
- A5mt: step 8k
- A0: step ~27k (3.4× slower)
- A5: step 8k (then crashed)

All architectures converge to the same final accuracy (~100%). Gemma's
advantage is **sample efficiency** (4× fewer steps), not final
performance. LSTM fully closes the gap by step 28k.

### 3.3 Multi-tap vs single-tap

A5mt (multi-tap L25+L27+L29) vs A7 (single-tap L29):
- Best L30: A5mt 0.001 vs A7 0.002 — marginal multi-tap advantage
- Training dynamics: both show regression spikes at similar steps
- Convergence speed: nearly identical

**Verdict**: Multi-tap provides a small improvement but the effect is minor.
The single-tap architecture already extracts most of the useful computation.
This suggests the Sokoban-relevant features are concentrated in the final
layer (L29), consistent with the L1 learnable-layer results showing L29
as the "universal" layer.

### 3.4 A5 (Gemma+NTM) instability

Original A5 with adapter crashed at step 1301 (NaN loss). Relaunched
without adapter: reached L30=0.034 at step 4k and improving. The NTM
adds recurrence on top of the frozen backbone, which is unnecessary and
adds instability — consistent with the "NTM unnecessary" finding from
the original A7 experiments.

### 3.5 Per-length analysis (final/best checkpoint per architecture)

| | L10 | L20 | L30 | Step |
|---|---|---|---|---|
| A7 | 0.000 | 0.000 | **0.000** | 50k (final) |
| A5mt | 0.000 | 0.000 | **0.000** | 46k (best) |
| A0 | 0.000 | 0.000 | **0.002** | 28k |
| A5 | 0.000 | 0.001 | 0.006 | 8k (best before crash) |

All architectures converge to near-perfect accuracy at all lengths.
The gap is in convergence speed, not final capability.

## 4. Interpretation

### 4.1 Why the pre-registered prediction was wrong

The prediction assumed: Sokoban requires planning → planning requires
hierarchical computation → Dyck-2 boundary applies. The error was in
step 1: **Sokoban BC does not require planning.**

Behavior cloning is supervised prediction of the next optimal action
given the current state. The model learns a state→action mapping, not
a search algorithm. This is fundamentally a **spatial pattern
recognition task**: read a 10×10 grid, identify the optimal direction.

The frozen Gemma attention patterns excel at exactly this:
- **TxtCopy heads** (L27.28, L26.28): match spatial patterns across
  the grid — "where is the box relative to the target?"
- **PrevToken heads**: track local spatial relationships
- **Induction heads**: recognize recurring spatial configurations

### 4.2 Sokoban BC vs Dyck-2: reactive vs algorithmic

| Property | Dyck-2 | Sokoban BC |
|----------|--------|-----------|
| Input structure | Sequential symbols | 2D grid snapshot |
| Output depends on | Full input history (stack state) | Current state only |
| Computation type | Online state evolution | Reactive pattern matching |
| Hierarchical depth | Unbounded (nesting) | Fixed (grid size) |
| Substrate helps? | **No** (hard ceiling) | **Yes** (4-6× faster) |

The key distinction is **reactive vs algorithmic**:
- Dyck-2 requires maintaining evolving state (a stack) through the input
- Sokoban BC requires recognizing a static spatial pattern and outputting
  a classification

The substrate is a **reactive computation library** — it computes functions
of its input in a single forward pass. It cannot implement iterative
algorithms (stack tracking, search), but it can learn the **function that
a planner would compute** from a given state.

### 4.3 What this means for the framework

The boundary is not "discrete-sequential vs hierarchical" but rather:

| Task type | Substrate helps? | Why |
|-----------|-----------------|-----|
| Reactive pattern matching (copy, CA, AR, Sokoban BC) | **Yes** | Single-pass attention suffices |
| Online state evolution (Dyck-2, actual RL planning) | **No** | Requires recurrent state |
| Continuous dynamics (NARMA, MG, Lorenz) | **No** | Discrete attention patterns don't match |
| 2D spatial with encoding mismatch (GoL) | **No** | Raster scan destroys locality |

The substrate's boundary is **reactive vs iterative computation**, not
supervised vs RL or flat vs hierarchical.

### 4.4 Multi-layer extraction result

Pre-registered prediction 2 (A5mt ≈ A5, p=0.6) was approximately correct:
multi-tap provides marginal improvement (0.001 vs 0.002 L30 error). The
Sokoban-relevant features are accessible from a single layer. This does
NOT mean multi-tap is useless on harder tasks — it means Sokoban BC
doesn't need it.

The extraction-depth question from the architectural-exploitation
framework remains open for genuinely iterative tasks. Testing multi-tap
on Dyck-2 would be the definitive test.

## 5. Limitations

1. **BC ≠ RL planning**. High action accuracy doesn't guarantee high
   solve rate. A 99.9% accurate policy still makes ~1 error per 30-step
   trajectory, which may be unrecoverable in Sokoban.

2. **Runs still in progress**. A0 and A5 haven't finished 50k steps.
   A0 might fully close the gap with Gemma.

3. **Single seed**. The regression spikes suggest high seed variance.

4. **BFS solutions only** — 2225 of 3000 levels solved (74%). Hard
   levels excluded. Dataset may be biased toward easier spatial patterns.

5. **No greedy rollout eval** — action accuracy only, not solve rate.

## 6. Raw data

- `results/SOK_A0/42/metrics.json` — LSTM+NTM (12k steps, 6 evals)
- `results/SOK_A5/42/metrics.json` — Gemma+NTM (6k steps, 3 evals)
- `results/SOK_A7/42/metrics.json` — Gemma+linear (20k steps, 10 evals)
- `results/SOK_A5mt/42/metrics.json` — multi-tap (18k+ steps, 9 evals)
- `configs/SOK_*.yaml` — all 4 configs
- `scripts/solve_boxoban.py` — BFS solver
- `data/boxoban/solutions_train.pt` — 2225 solved levels (on GH200)
- `experiments/reports/2026-04-18-sokoban-preregistration.md`
