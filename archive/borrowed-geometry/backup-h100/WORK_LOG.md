# Agent-3 Work Log — A7 Geometry-Only Session

**Session**: 2026-04-16 03:04Z → 08:13Z (5.2h)
**Compute**: GH200 480 GB at `ubuntu@192.222.50.115`
**Branch**: `exp/A7_no_ntm`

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

## Entries

### 03:04Z — Session start, batch 1 launched

**Context**: User designed A7 (no NTM) experiment. I implemented `use_ntm=False` path in `model.py` + `train.py`, wrote 8 configs (A7, A7-MLP, A8 GRU), dry-run verified on CPU. Branch `exp/A7_no_ntm` at `6158ec6`.

**Launched**: A7_copy_s42 + A7_assoc_recall_s42 in parallel tmux. GPU: 20 GB. Rate: ~200 steps/13s.

### 03:10Z — First eval (step 2000)

**Copy**: L10=0.004, L20=0.162, L30=0.292. AHEAD of A5 at same step (L10=0.056, L20=0.213).
**AR**: L4=0.001, L30=0.079. Matches A5 exactly. NTM unnecessary signal immediate.

### 03:28Z — Convergence locked (step 12k)

Copy L30 plateaued at ~0.20. AR L30 converged at ~0.054 = A5 final. Wrote mid-run status log. Prepared A8 GRU assoc_recall config. Pulled latest to GH200.

### 04:02Z — Batch 1 complete, batch 2 launched

**Finals**: Copy L30=0.213, AR L30=0.052.
**Committed**: `24d4ca4`.
**Launched 3 parallel**: A7_copy_s1337, A7_AR_s1337, A8_gru_copy_s42. GPU: 30 GB.

### 04:12Z — A8 GRU first signal

A8 GRU L20=0.164 at step 2k — tracks A7 closely. L30=0.282 vs A7's 0.292. Too early to tell.

### 04:22Z — A8 GRU confirmed worse

Step 6k: A8 GRU L30=0.227 but L60=0.432. A7 linear at same step: L30=0.209, L60=0.420. GRU bottleneck (5376→256) hurts. Recurrence doesn't compensate for lost geometric info.

### 04:33Z — Planned batch 3

While batch 2 trains, wrote configs for:
- A0_bare_assoc_recall (LSTM + linear, no NTM) — does LSTM alone do AR?
- A7_repeat_copy — geometry-only on null-result task
Committed `ad113a8`, pulled to GH200.

### 04:47Z — A8 GRU instability + s1337 replication

A8 GRU step 18k: L30=0.284 — getting WORSE over time. Late-training overfitting.
A7 s1337 copy step 22k: L30=0.209 — matches s42 (0.213). Clean replication.
AR s1337 step 22k: L30=0.069 — converging toward s42 (0.052).

### 05:33Z — Batch 2 complete, batch 3 launched

**Finals**: Copy s1337 L30=0.223 (n=2 mean 0.218). AR s1337 L30=0.059 (n=2 mean 0.055). A8 GRU L30=0.239 (worse than A7, training spike at step 40k).
**Committed**: `9382c9c`.
**Launched 3 parallel**: A0_bare_AR, A7_repeat_copy, A7_mlp_copy.

### 05:38Z — A0_bare immediate failure

Step 2k: L4=0.319 (near-random). LSTM without Gemma completely fails AR. Gemma attention essential.

### 05:43Z — Batch 3 early signals

A7 repeat_copy step 4k: L10=0.341 — matches A5 final. Null result confirmed.
A7-MLP step 4k: L30=0.284 — worse than linear (0.259). More capacity doesn't help.

### 06:04Z — A0_bare slowly learning but ceiling

Step 22k: L4=0.162 (from 0.319). Learning at short lengths but L30=0.425 (flat). LSTM ceiling confirmed.

### 06:32Z — Batch 3 done, batch 4 launched

**Finals**: A0_bare L30=0.399. Repeat_copy L30=0.452 (null). A7-MLP L30=0.247 (worse L30 but L60=0.356 better).
**Committed**: `bcbb456`.
**Wrote comprehensive report** covering all 11 runs.
**Launched 3 parallel**: A7_1layer_copy (L27 only), A7_1layer_AR, A7_early_AR (L0-5).

### 06:38Z — 1-layer DEAD, early AR works

Step 2k evals:
- 1-layer copy: L10=0.306 (random). Single layer can't build retrieval circuit.
- 1-layer AR: L4=0.365 (random). Same.
- Early AR: L4=0.005, L30=0.089. Working! Early layers match mid on AR.

### 06:54Z — Prepared batch 5 configs

Wrote A7_early_copy, A7_3layer_copy (L25-27), A7_3layer_AR. Committed `ad06914`. Key question: does 3 layers match 6?

### 07:01Z — Batch 4 partial done, batch 5 launched

1-layer finals: copy L10=0.235 (barely learned), AR L4=0.312 (random). Committed `bc7ad6d`.
Launched batch 5 alongside still-running early AR. 4 concurrent sessions.

### 07:06Z — Batch 5 first evals — depth signals

Early copy step 2k: L10=0.138 (behind mid 0.004). Slower start.
3-layer copy step 2k: L10=0.108. Also behind.
3-layer AR step 2k: L30=0.088. Close to 6-layer (0.079).

### 07:21Z — Early copy catching up

Step 6k: early copy L30=0.279 (gap to mid closing from 0.07 to 0.03).
3-layer copy step 6k: L30=0.287 (recovered from instability spike).
3-layer AR step 6k: L30=0.057 — matching 6-layer mid.

### 07:44Z — All variants converging

Early copy step 20k: L30=0.213 = mid final. Depth position irrelevant.
3-layer copy step 22k: L30=0.212 = 6-layer. Layer count threshold is ≤3.
3-layer AR step 22k: L30=0.051. Matching.

### 08:01Z — 3-layer pair done

3-layer copy final: L30=**0.193** — BETTER than 6-layer (0.213).
3-layer AR final: L30=**0.050** — matches 6-layer (0.052).
Committed `058f8c9`.

### 08:13Z — Session complete (14 runs)

Early copy final: L30=0.211, L60=0.390. Matches mid-depth.
Committed `44ca6bc`. Wrote final report. Updated memory. Pushed logs to main.

**GPU idle. All 14 runs complete.**

---

## Summary of findings

1. **NTM unnecessary** — geometry-only matches full pipeline on all tasks
2. **Recurrence harmful** — GRU bottleneck worse than linear decoder
3. **LSTM can't substitute** — Gemma attention essential for AR
4. **Depth irrelevant** — early L0-5 ≈ mid L24-29
5. **3 layers = 6 layers** — threshold between 1 (dead) and 3 (works)
6. **Minimal model**: 3 Gemma layers + StatsMatcher + linear decoder (113K params)

## What's next

- Seed replication for 3-layer and early variants (n=1 currently)
- Test 2-layer threshold (between 1=dead and 3=works)
- CA cross-domain task with geometry-only model
- Paper rewrite: "frozen attention IS the algorithm learner"
