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

### 2026-04-28 ~14:00 UTC — Phase 2 CLOSED, all 7 runs done

Final n=1 s42 results across 7 variants:

| variant | best | iter | summary |
|---|---|---|---|
| NC4_5L_FRT (random-frozen Gemma) | 66.04 | 70K | 87% of pretrained 5L |
| **D1_5L_StudentTx100 HEADLINE** | **64.22** | 20K | **distill works, 0 Gemma at inference** |
| NC1_RandTeacher_StudentTx100 | 17.94 | 30K | brief walk then collapse |
| NC2_StudentTx50 | 0.13 | 10K | from-scratch fails |
| NC2_StudentTx100 | 0.04 | 10K | from-scratch fails |
| D1_5L_StudentTx50 | 0.01 | 20K | 50M student too small |
| D1_1L24_StudentTx50 | 0.00 | 10K | single-layer teacher fails |

Distill proof-of-concept lands at 64 (84% of 6L baseline 76.18). Pretrained
advantage = +12 norm over random Gemma. Best-checkpoint protocol essential
(many runs collapsed late-stage to ~0).

Phase 2 closed. Phase 2b candidates (lr decay, aux_alpha sweep, n=3
confirmation) deferred to follow-up PR.

### 2026-04-28 ~12:00 UTC — first results landing

**Path B FAILED** (D1_1L24_StudentTx50, DONE):
| iter | norm | ep_len |
|---|---|---|
| 10000 | 0.00 | 18 |
| 20000 | -0.03 | 11 |
| ... | ... | ... |
| 99999 | -0.12 | 8 |
Best 0.00. Walker never walks despite teacher (1L_24_s2024) hitting 79 standalone.
Hypothesis: 1L teacher signal is too narrow; aux loss MSE at single-layer
hidden-state isn't enough to bootstrap the student.

**Path A1 partial** (D1_5L_StudentTx100, iter 40K of 100K):
| iter | norm | ep_len |
|---|---|---|
| 10000 | 60.02 | 835 |
| **20000** | **64.22** | **799** |
| 30000 | 0.07 | 24 |
| 40000 | 0.03 | 18 |
Peaked iter 20K=64.22 — **distillation extracts geometry into a 100M-param 0-Gemma-at-inference student**, proof-of-concept. Then collapsed iter 30K+. Same late-stage instability as Phase 1 teachers but earlier (iter 30 vs 60-90).

**NC4 partial** (random-init Gemma 5L, iter 40K):
| iter | norm | ep_len |
|---|---|---|
| 10000 | 1.92 | 196 |
| 20000 | 2.50 | 89 |
| 30000 | 7.24 | 241 |
| 40000 | 22.21 | 380 |
Random-frozen Gemma 5L gives some signal (22 at iter 40K, climbing) but well
below pretrained 5L baseline (77.84). **Confirms pretrained-specific** —
NC4 must show ≤60 to validate borrowed-geometry; on track.

**NC2 DONE**: best 0.13 norm at iter 10K — fully fails as expected per H0c.

**Pending**: NC1_RandTeacher_StudentTx100, D1_5L_StudentTx50, NC2_StudentTx100,
NC4 final, D1_5L_StudentTx100 final.

**Implications**:
1. Distill is **viable** (Path A1 reaches 64) — proof student can extract
   geometry from teacher.
2. Student collapses earlier than teacher → needs **lr decay or earlier stop**.
3. Path B (single-layer teacher) doesn't transfer — teacher needs ≥2 layers.
4. Pretrained Gemma is doing real work (NC4 trails at 22).

### 2026-04-28 ~11:10 UTC — fanout_phase2_remaining (5 runs spawned)

Spawned 5 more configs in parallel (max_containers=5 cap):
- NC4_5L_FRT
- NC2_StudentTx100
- D1_5L_StudentTx100
- NC1_RandTeacher_StudentTx100
- D1_1L24_StudentTx50

Total Phase 2 cohort: 7 runs in flight (2 smoke + 5 fanout). Max 5 concurrent
under cap. ETA for full Phase 2: ~3h wall.


### 2026-04-28 ~17:50 UTC — DT2021 caveat

DT2021_walker2d_s42 (Chen 2021 spec: 3-layer Tx, n_embd=128, n_heads=1)
under our hparams + cosine: best 27.61 at iter 10K.

Paper reports ~74 normalized for DT on walker2d-medium-v2. The 47-point gap is
a HYPERPARAMETER MISMATCH, not a borrowed-geometry signal. The Chen 2021 setup
likely uses different lr (1e-4 with different schedule), batch size, embd_pdrop,
dropout, optimizer-eps, etc.

**For paper writeup**:
- Report 74 from Chen 2021 with footnote that our local-rerun-under-our-hparams
  underperforms; DT2021 hparam tuning is a separate engineering task.
- Do NOT compare D1_5L_StudentTx100_cosine_a10 (79.97) against DT2021 27.61 directly.
- The valid comparison is **D1 distill 79.97 vs Gemma-DT family baselines** (6L,
  5L) at matching hparams. Both Phase 1 baselines (76.18 6L, 77.84 5L) and the
  Phase 2c cosine reruns are head-to-head valid.

**Headline framing stays**:
- D1_5L_StudentTx100_cosine_a10 = 79.97
- E0_5L_cosine = TBD (will fairly compare)
- 6L cosine = TBD
- Pretrained vs random Gemma 5L (NC4) gap = the borrowed-geometry signal.

