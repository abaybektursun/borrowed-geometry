# Experiment log — Walker2d Phase 2 (distillation + negative controls)

**Branch**: `exp/walker2d-distill` (off PR #44 head `d5d01db`)
**Server**: Modal H100 (max_containers=5)
**Plan**: `research/2026-04-28_walker2d_distill_plan.md`

Append-only. Each event timestamped UTC.

---

## Round 1 — n=1 s42 fan-out (7 configs)

| code | role | teacher | student | status |
|---|---|---|---|---|
| NC4_5L_FRT_walker2d_medium_s42 | random-init Gemma 5L | (random L25-29) | (none, just adapter) | running |
| NC2_StudentTx100_walker2d_medium_s42 | from-scratch student baseline | (none) | 100M Tx | running |
| NC2_StudentTx50_walker2d_medium_s42 | from-scratch 50M | (none) | 50M Tx | smoke (running) |
| D1_5L_StudentTx100_walker2d_medium_s42 | **HEADLINE Path A** | E0_5L_s2024 best (78.28) | 100M Tx | running |
| D1_5L_StudentTx50_walker2d_medium_s42 | Path A 50M | E0_5L_s2024 best | 50M Tx | smoke (running) |
| NC1_RandTeacher_StudentTx100_walker2d_medium_s42 | random-teacher control | (random L25-29) | 100M Tx | queued |
| D1_1L24_StudentTx50_walker2d_medium_s42 | Path B (1L_24 → student) | E0_1L_24_s2024 best (79.05) | 50M Tx | queued |

---

## Live progress

### 2026-04-28 ~11:01 UTC — smoke tests launched

NC2_StudentTx50 (student-only, no teacher):
- 10.7M trainable, 0 frozen
- ~14s/1000 iters on H100 (10× faster than Gemma)
- iter 30K eval: **norm_score=-0.0**, raw_return=1.3, ep_len=17 → **walker dies in 17 timesteps**
- Pattern: action MSE drops to 0.03 but online policy collapses. Classic DT
  offline-online gap. NC2 expected to fail per H0c plan; on track.

D1_5L_StudentTx50 (HEADLINE Path A 50M):
- teacher adapter loaded: 13 keys ✓ (after fix to ckpt key 'trainable')
- 12.75M trainable + 2.45B frozen (teacher Gemma)
- iter 0: loss=0.748, **aux_loss=8.45**
- iter 1000: loss=0.238, **aux_loss=0.389** (rapid hidden-state alignment)
- ~46s/1000 iters (slower than NC2 due to teacher Gemma forward each step)
- 100K total ETA ~77min

### 2026-04-28 ~11:10 UTC — fanout_phase2_remaining (5 runs spawned)

Spawned 5 more configs in parallel (max_containers=5 cap):
- NC4_5L_FRT
- NC2_StudentTx100
- D1_5L_StudentTx100
- NC1_RandTeacher_StudentTx100
- D1_1L24_StudentTx50

Total Phase 2 cohort: 7 runs in flight (2 smoke + 5 fanout). Max 5 concurrent
under cap. ETA for full Phase 2: ~3h wall.

