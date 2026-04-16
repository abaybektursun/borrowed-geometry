# Agent-3 Work Log — Addition Task Experiments

**Session**: 2026-04-16
**Compute**: GH200 480 GB at `ubuntu@192.222.50.115`
**Branch**: `exp/addition`

---

## Agent operating rules

1. Read this log tail first. Then `memory/MEMORY.md`. Reassess direction.
2. Append entry every wake-up: timestamp, what changed, lessons, next step.
3. Positive mindset. Blockers → parallel paths.
4. Prefer action over re-reading.
5. Fail loud. No try/except.
6. Commit incrementally.
7. Never touch other agents' boxes or worktrees.

---

## Experiment Design

**Question**: Does frozen Gemma geometry handle long-range sequential state propagation (carry chains)?

**Task**: Binary addition LSB-first. Two N-bit operands → (N+1)-bit sum. Carry chain can span full sequence.

**Configs**:
- ADD_A0 (LSTM+NTM baseline) — s42, s1337
- ADD_A5 (Gemma+NTM+adapter) — s42
- ADD_A7 (geometry-only, 6 layers L24-29) — s42, s1337
- ADD_A7_3layer (3 layers L25-27) — s42

**Training**: N∈[1,20], 50k steps. Eval: N∈{10,20,30,40,60,120}.

**Predictions**:
- A0: L20~0.05, L30~0.20-0.30, L60~0.40+
- A7: L20~0.00, L30=? (key question)

---

## Entries

### T+0 — Implementation complete, deploying

- BinaryAdditionTask implemented in task.py, verified correct (100 samples, integer check)
- Registered in train.py TASKS dict
- Dry-run passed: A0 config through full pipeline
- 6 configs written
- Branch exp/addition created from main
- Next: commit, push to GH200, launch batch 1

### T+5min — Batch 1 launched, buffering fix

- Hit Python stdout buffering issue (tee pipe). Fix: `PYTHONUNBUFFERED=1`.
- All 3 runs started: A0 (554K), A7 (43K), A5 (6.07M). GPU 23GB.

### T+12min — Early signal: A7 already learning

- A7 step 400: loss=0.598, bit_err=0.339 (from 0.538). Learning addition!
- A0 step 200: loss=0.695, bit_err=0.516. Barely started.
- A5 step 0 only: NTM sequential loop makes it ~50x slower than A7.
- A7 converges ~2x faster than A0 in wall time. Parallel forward > NTM loop.
- Awaiting step 2000 evals for OOD signal.

### T+25min — A0 beats A7! Carry chain reverses the pattern

**A7 step 10000 eval trajectory**:
| Step | L10 | L20 | L30 | L60 | L120 |
|------|-----|-----|-----|-----|------|
| 2k | 0.305 | 0.388 | 0.435 | 0.478 | 0.488 |
| 4k | 0.259 | 0.361 | 0.418 | 0.472 | 0.488 |
| 6k | 0.207 | 0.336 | 0.414 | 0.472 | 0.491 |
| 8k | 0.153 | 0.309 | 0.396 | 0.466 | 0.487 |
| 10k | 0.140 | 0.305 | 0.386 | 0.469 | 0.484 |

**Step 4000 comparison — A0 already ahead:**
| Model | L10 | L20 | L30 |
|-------|-----|-----|-----|
| A0 (LSTM+NTM) | 0.108 | 0.272 | 0.343 |
| A7 (geometry-only) | 0.259 | 0.361 | 0.418 |
| A5 (Gemma+NTM) step 2k | 0.325 | 0.411 | 0.439 |

**Key insight**: Addition reverses the A7 advantage. LSTM recurrence helps carry propagation. This is Scenario B: frozen geometry's boundary is sequential state propagation.

A7 L20 plateauing (delta: -0.026→-0.004 per 2k steps). OOD carry not generalizing.

### T+45min — A7 plateau breaks, A0 pulls ahead on L30

- A7 phase transition at step 12-14k: L10 collapsed 0.14→0.02, L20 halved.
- A0 step 8k: L10=0.021, L20=0.185, L30=0.310 — ahead on L30.
- Pattern: geometry wins ≤L20, recurrence wins L30+.

### T+65min — A7 complete (50k). Batch 2 launched.

**A7 s42 FINAL**: L10=0.000, L20=0.035, L30=0.287, L40=0.333, L60=0.424, L120=0.483

Full A7 eval trajectory:
| Step | L10 | L20 | L30 | L40 | L60 | L120 |
|------|-----|-----|-----|-----|-----|------|
| 2k | 0.305 | 0.388 | 0.435 | 0.454 | 0.478 | 0.488 |
| 10k | 0.140 | 0.305 | 0.386 | 0.414 | 0.469 | 0.484 |
| 20k | 0.015 | 0.184 | 0.350 | 0.395 | 0.452 | 0.479 |
| 30k | 0.004 | 0.138 | 0.344 | 0.368 | 0.441 | 0.486 |
| 40k | 0.001 | 0.074 | 0.316 | 0.355 | 0.443 | 0.478 |
| 50k | 0.000 | 0.035 | 0.287 | 0.333 | 0.424 | 0.483 |

A0 at step 20k: L10=0.001, L20=0.088, L30=0.256, L40=0.366, L60=0.426.
A5 at step 12k: L10=0.041, L20=0.208, L30=0.324.

**Batch 2 launched**: A7_s1337 + A7_3layer_s42 (alongside still-running A0_s42, A5_s42).
Committed A7 results: `38aeb91`.
