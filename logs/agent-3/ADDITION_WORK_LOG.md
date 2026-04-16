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
