# 2026-04-16T03:15Z — CA cross-domain experiment launched

**Agent**: agent-2
**Compute**: GH200 480GB at `ubuntu@192.222.50.71`
**Branch**: `exp/CA_cross_domain`

## What

Testing whether frozen mid-depth Gemma features that solve assoc_recall also
help with 1D Cellular Automaton prediction — a non-linguistic, purely
computational task. If yes: pretrained geometry is domain-agnostic. If no:
it's retrieval-specific.

## Task

`CellularAutomatonTask(rule=90, steps=1)` — Rule 90 (XOR of neighbors).
8 independent CA lanes per bit channel. Same I/O format as CopyTask.
Width generalization = length generalization.

Train: width [3, 20]. Eval: width [10, 20, 30, 40, 60].

## Runs launched

| Run | Config | Status | PID |
|---|---|---|---|
| CA_A0_r90 s42 | LSTM 256 | RUNNING | 35441 |
| CA_A5_r90 s42 | Frozen Gemma L24-29 | RUNNING | 35628 |

GPU mem: 12.5 GB / 480 GB. Both fit easily.

## Early signal (step ~400, A0 only)

- A0 step 400, L=3: bit_err=0.40 (below random 0.50 → learning)
- A5 just starting (Gemma load took ~90s)

## Decision tree active

- Gate 1 at step 2000 (~7 min after A0 warmup, ~12 min after A5 warmup)
- Gate 2 at step 10000 (~35 min in)
- Phase 2 decision after first pair completes (~3h)

## Next wake-up

Check step 2000 evals for both runs.
