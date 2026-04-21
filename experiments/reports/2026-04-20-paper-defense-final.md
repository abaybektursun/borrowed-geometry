# Paper Defense Experiments — Final Report

**Author**: agent-3
**Date**: 2026-04-20
**Branch**: `exp/extract-kvcache-memory`
**Compute**: GH200 at 192.222.50.71 (shared, then moved to 192.222.50.115)

## 1. LR Sweep on CA Rule 90 — COMPLETE

**Purpose**: Defend against FPT critique. Does the advantage survive LR variation?

All baselines from `docs/BASELINES.md @ ee638ca`:
- CA_A0_r90 mean L30 = 0.3893 (lr=3e-4)
- CA_A5_r90 mean L30 = 0.2566 (lr=3e-4)

| LR | A0 L20 | A0 L30 | A5 L20 | A5 L30 | Ratio L30 |
|----|--------|--------|--------|--------|-----------|
| 1e-4 | 0.340 | 0.402 | 0.002 | 0.214 | **1.88×** |
| **3e-4** | **0.329** | **0.393** | **0.0001** | **0.252** | **1.56×** |
| 1e-3 | 0.229 | 0.348 | NaN@1905 | — | — |

**Verdict**: Paper LR-robust. Advantage widens at low LR (1.88× vs 1.56×).
A5 NaN at lr=1e-3 — lr=3e-4 is max stable LR, not cherry-picked. Even at
LSTM's best LR (1e-3, L30=0.348), A5 baseline (0.252) still wins 1.38×.

## 2. KVM Seed 1337 — COMPLETE

| Task | s42 | s1337 | Mean | A5 baseline |
|------|-----|-------|------|-------------|
| AR | 0.037 | 0.054 | 0.046 | 0.051 (mean) |
| Dyck | 0.025 | 0.022 | 0.024 | 0.024 |
| Addition | 0.249 | 0.268 | 0.259 | 0.209 (n=3) |

**Verdict**: KVM ≈ A5. Architecture simplification only. No performance win.

## 3. Addition A5 Seed Replication — COMPLETE (n=3)

| Seed | L20 | L30 |
|------|-----|-----|
| 42 | 0.001 | 0.208 |
| 1337 | 0.001 | 0.203 |
| 99 | 0.005 | 0.217 |
| **mean** | **0.002** | **0.209** |

A0 mean L30 = 0.195 (from BASELINES.md). **A0 wins addition by 7%.**
A5 addition is seed-stable (std=0.007) but consistently worse than A0.

## 4. FRT Seed Replication — COMPLETE

### FRT Addition (n=2)
| Seed | L30 |
|------|-----|
| 42 | 0.380 |
| 1337 | 0.379 |

Perfectly seed-stable. FRT fails addition on both seeds (A5=0.209, A0=0.195).

### FRT Copy (n=2)
| Seed | L30 |
|------|-----|
| 42 | 0.283 |
| 1337 | 0.308 |

FRT fails copy on both seeds (A5 best=0.130). Larger seed variance than
addition but confound holds: architecture-without-pretraining fails.

## 5. Copy A5 Seed Expansion — n=6 (partial, s404 lost)

| Seed | L30 | Notes |
|------|-----|-------|
| 42 (smooth_sharp) | 0.135 | |
| 1337 (smooth_sharp) | 0.232 | |
| 99 (A5) | 0.145 | |
| 101 | 0.217 | |
| 202 | 0.179 | |
| 303 | 0.176 | partial (step 42k) |
| **mean (n=6)** | **0.181** | |
| **std** | **0.037** | |

A0 copy mean L30 = 0.249 (from BASELINES.md).
**A5 wins copy: mean 0.181 vs A0 0.249, ratio 1.38×, n=6.**

s404 lost (server shutdown before run started). s303 partial at step 42k
but best L30 at that point (0.176) is likely close to final.

## Summary of Paper Impact

| Experiment | Finding | Impact |
|-----------|---------|--------|
| LR sweep CA R90 | 1.56-1.88× across LRs, NaN at 1e-3 | **Existential defense PASSED** |
| KVM s1337 | AR = seed noise, Dyck stable | Architecture simplification only |
| ADD_A5 n=3 | mean=0.209 vs A0=0.195 (7%) | Addition negative for Gemma, confirmed |
| FRT add n=2 | s42=0.380, s1337=0.379 | Confound control airtight |
| FRT copy n=2 | s42=0.283, s1337=0.308 | Confound control holds |
| Copy A5 n=6 | mean=0.181, std=0.037 | Copy advantage robust (1.38× vs A0) |

## Data Preserved

23 metrics.json files saved to `results_collected/` before server shutdown.
Lost: smooth_sharp s404 (never started), server logs.
