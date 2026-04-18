# Sokoban Behavior Cloning: Pre-Registration

**Author**: agent-2 (agent-sokoban)
**Date**: 2026-04-18 (written before any runs)
**Branch**: `exp/rl-sokoban-bc`

---

## 1. Question

Does the Dyck-2 hierarchical-planning boundary extend to RL? Sokoban is
the canonical discrete-grid planning task: surface structure is discrete-
sequential and local-spatial (matches what works for the substrate), but
solving it requires multi-step lookahead (matches what fails — Dyck-2).

Additionally: is the Dyck-2 failure a substrate limitation or an
extraction limitation? Testing multi-layer tap alongside single-tap
directly addresses whether richer extraction changes the result.

## 2. Design

### 2.1 Task

Sokoban behavior cloning from optimal BFS solutions on Boxoban levels.

- Grid: 10×10, 5 cell types, 4 boxes, 4 targets
- Input: flattened grid state (100 × 5 one-hot = 500) + 4-dim previous action = 504-dim
- Output: 4-class action prediction (up/right/down/left)
- Loss: cross-entropy
- Each timestep = one state → action step in the optimal trajectory
- Metric: action prediction accuracy (1 - error rate)

### 2.2 Architectures

| Condition | Backbone | Extraction | Key question |
|-----------|----------|-----------|--------------|
| A0 | LSTM 256 + NTM | Recurrent state | Planning baseline |
| A5 | Frozen Gemma L24-29 + NTM | Single tap (L29) | Standard substrate test |
| A7 | Frozen Gemma L24-29 + linear | Single tap (L29) | Minimal substrate test |
| A5-multitap | Frozen Gemma L24-29 + NTM | Multi-tap (L25+L27+L29) | **Tests extraction depth** |

A5-multitap reads concatenated hidden states from layers 25, 27, 29
(positions 1, 3, 5 within the 6-layer slice) → 16128-dim input to
decoder. This directly tests whether multi-layer features help on a
planning task where single-layer extraction failed (Dyck-2 pattern).

### 2.3 Training

- Optimizer: AdamW, lr=3e-4, warmup=500, weight_decay=0.01
- Train length: 30 (trajectory steps)
- Eval lengths: [30, 50, 100] (in-dist + harder)
- Steps: 50k
- Batch: 32, seed: 42

## 3. Pre-registered predictions

### Prediction 1: A5 < A0 on action accuracy (p=0.7)
The Dyck-2 result showed frozen Gemma hits a hard ceiling on hierarchical
tasks. Sokoban requires similar stack-like state tracking for box-pushing
decisions. Predict A5 accuracy < A0 accuracy by ≥10% on held-out levels.

### Prediction 2: A5-multitap ≈ A5 (p=0.6)
If the Dyck-2 failure is a genuine substrate limitation (not extraction),
then multi-layer tap should NOT help. The substrate simply doesn't compute
hierarchical planning regardless of where we read. Predict A5-multitap
within 5% of A5.

### Prediction 3: A5-multitap > A5 (p=0.3, the surprise)
If multi-layer extraction reveals planning-relevant features that single-
tap misses, the Dyck-2 boundary was partially an extraction artifact.
This would mean the substrate computes more than we've been reading out.
Would force revision of §4's "structural boundary" claim.

### Prediction 4: In-dist OK, OOD fails for all Gemma conditions
A5/A7 may achieve reasonable action accuracy on short trajectories (L=30,
in-distribution) through pattern matching, but fail on longer/harder
levels (L=50, L=100) that require genuine planning. This is the
"memorization-without-planning" fingerprint.

## 4. Decision criteria

| Outcome | Implication |
|---------|-------------|
| A0 > A5 > random, A5-multitap ≈ A5 | Dyck-2 boundary is genuine and extends to RL planning. Substrate is structurally limited. |
| A0 > A5-multitap > A5 | Extraction depth matters. Substrate has more computation than single-tap reveals. Revise §4. |
| A5 ≈ A0 on all metrics | Surprise: substrate handles planning. Dyck-2 may be a special case. |
| A5-multitap >> A5, competitive with A0 | Multi-layer extraction unlocks planning. Major finding for richer-interface research direction. |

## 5. Connection to architectural-exploitation framework

This experiment tests items #2 (multi-layer concatenated tap) from the
architectural-exploitation menu. If multi-tap helps on Sokoban, it
motivates testing the remaining extraction methods (per-head routing,
attention-score features, steering vectors) on other boundary tasks.
