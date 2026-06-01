# OGBench survey + target pick — research/ogbench-april-2026

**Date**: 2026-04-27
**Branch**: `research/ogbench-april-2026`
**Worktree**: `../ntm-frozen-gemma-ogbench`
**Owner**: ab@abay.tech (Agent 4)
**Goal**: pick the OGBench task most likely to succeed with frozen Gemma4 L24-29 substrate (Decision Transformer framing).

---

## 1. OGBench at a glance

- **Paper**: Park, Frans, Eysenbach, Levine — "OGBench: Benchmarking Offline Goal-Conditioned RL" — ICLR 2025, arXiv:2410.20092.
- **Repo**: https://github.com/seohongpark/ogbench (latest release **v1.2.1**, 2026-01-14).
- **Project page**: https://seohong.me/projects/ogbench/
- **Install**: `pip install ogbench` (auto-downloads datasets to `~/.ogbench/data`).
- **Deps**: Python 3.8+, `mujoco>=3.1.6`, `dm_control>=1.0.20`, `gymnasium`. Reference impls JAX 0.4.26+.

### Task families (8 env types, 85 GCRL datasets, 410 standard offline RL tasks)

| family | envs | obs | horizon | challenge |
|---|---|---|---|---|
| Locomotion | PointMaze, AntMaze, HumanoidMaze, AntSoccer | state + 64×64 RGB | up to 3000 steps (HumanoidMaze giant) | long-horizon hierarchical reasoning |
| Manipulation | Cube (1-4 blocks), Scene, Puzzle (4x4/4x5/4x6 Lights-Out) | state + pixel | medium (Cube/Scene) → combinatorial (Puzzle: 2^24 states) | pick-place, sequential generalization, combinatorial |
| Drawing | Powderworld | 32×32 grid | grid-step | physics brushes, 2D |

### Dataset variants

- Maze: `navigate`, `stitch` (short segments), `explore` (random)
- Manipulation: `play` (non-Markovian expert), `noisy` (high-coverage Markovian)

### Reference algorithms (JAX, 6 of)

GCBC, GCIVL, GCIQL, **HIQL** (best across-the-board), **CRL** (best locomotion), QRL.

### Unsolved at v1.2.1 (per project page "be the first to solve")

- humanoidmaze-giant
- cube-triple, cube-octuple
- puzzle-4x5, puzzle-4x6
- powderworld-hard

---

## 2. Recent OGBench follow-ups (2025 → April 2026)

| paper | date | venue | thesis | takeaway |
|---|---|---|---|---|
| **Horizon Reduction Makes RL Scalable** (Park, Frans, Mann, Eysenbach, Kumar, Levine) — arXiv 2506.04168 | 2025 | NeurIPS 2025 | Q-learning saturates even at 1B-dataset scale; horizon length is the barrier. SHARSA = scalable method. | Long-horizon tasks (cube-octuple, puzzle-4x5/6, humanoidmaze-giant) need 1B-data + horizon-reduction. **Out of reach for our DT pipeline.** |
| **DEAS: DEtached value learning with Action Sequence** (Kim, Lee, Seo, Lee, Zhu) — arXiv 2510.07730 | 2025-10 | preprint | Action sequences (options/SMDP) reduce planning horizon; detached value learning prevents OOD overestimation. | Confirms action-sequence framing → DT-style chunks fit naturally. |
| **Test-Time Graph Search (TTGS)** — arXiv 2510.07257 | 2025-10 | preprint | Frozen pretrained GCRL policy + dataset graph + test-time search → boosts pointmaze/humanoidmaze. | Inference-only wrapper; reuses *frozen* policies. **Architectural cousin to our frozen-substrate angle.** |
| **OTA: Option-aware Temporally Abstracted Value** (Ahn, Choi, Han, Moon) — arXiv 2505.12737 | 2025-05 (v2 2025-11) | preprint | Temporal abstraction in TD updates; strong on maze nav + visual manipulation. | HIQL-class, not DT-class. |
| **State-Covering Trajectory Stitching (SCoTS)** — arXiv 2506.00895 | NeurIPS 2025 | NeurIPS | Reward-free trajectory augmentation via temporal-distance latent + directional novelty. | Targets `stitch` datasets — not our DT regime. |
| **Extremum Flow Matching for offline GCRL** (Rouxel et al.) — arXiv 2505.19717 | Humanoids 2025 | IEEE | Flow matching → min/max of conditional dist; Critic+Planner+Actor+World-Model combos; deployed on Talos. | Flow-matching alternative to DT; orthogonal. |
| **Quasimetric Representations for offline GCRL** | NeurIPS 2025 (rev April 2026) | NeurIPS | Contrastive successor reps + temporal-distance quasimetric structure. | Representation-side; orthogonal to backbone choice. |

### Author's open-problem list (Seohong Park blog "Q-learning is not yet scalable")

1. Recursive hierarchies beyond 2-level.
2. Model-based RL with on-policy methods.
3. Alternatives to TD (quasimetric / Monte-Carlo).

**None of the 2026 follow-ups use a pretrained-LLM-as-frozen-substrate.** Niche is open.

---

## 3. Match to our project's known transfer map

From `memory/`:

**Frozen-Gemma WINS where**
- Discrete-sequential / linear-sequential tasks (`mt_tasks_result.md`, `dyck2_*` for the linear-sequential subset)
- Walker2d-medium DT 76.18 (`docs/WALKER_BASELINES.md`)
- Sokoban BC >> LSTM (`sokoban_bc_result.md`) — reactive multi-step manipulation
- 1D CA narrow band (`ca_cross_domain_result.md`) — discrete cellular dynamics
- Addition with sized decoder (`addition_task_result.md`)
- Universal **TxtCopy head** at L27.28 (`mechanism_analysis.md`) — copy-as-task-routing primitive

**Frozen-Gemma FAILS where**
- 2D raster pixel (`gol_2d_result.md`, `minigrid_bc_result.md`) — encoding alignment
- Hierarchical bracket completion (`dyck2_hierarchical_result.md`, `dyck2_depth_scaling_result.md`) — structural ceiling, not capacity
- Cross-modal vision substrate (`dinov2_cross_modality_result.md`) — text-pretraining specific
- Continuous reservoir (NARMA/MG/Lorenz, `reservoir_benchmarks_result.md`)

---

## 4. Pick: **`cube-double-play-singletask-v0` (state-based)**

### Why

| signal | direction |
|---|---|
| MuJoCo state-based + expert "play" data | matches Walker2d-medium-v2 regime where Gemma-DT wins 76.18 |
| Multi-step pick-place reactive control | Sokoban BC analogue (Gemma >> LSTM there) |
| Discrete-sequential goal: pick A → place A → pick B → place B | literal exercise of L27.28 TxtCopy head |
| Horizon ~500-1000 steps | mid-band; well below Dyck-2 hierarchical ceiling and long-horizon trap |
| State observations | bypasses 2D-raster failure mode (GoL/MiniGrid/pixel-DINOv2) |
| `play` dataset (non-Markovian expert) | DT/sequence-modeling natural fit; no stitching required |
| Existing methods (HIQL/CRL) get **partial** success | room for headline win without entering 1B-dataset / horizon-reduction territory |

### Why not the others

- **Cube-single**: probably saturated by GCBC, no signal.
- **Cube-triple / cube-octuple**: unsolved at 1B-data per Horizon-Reduction — out of cheap-test reach for our pipeline.
- **Scene-play**: stronger upside (heterogeneous objects: button/drawer/window/cube, 8 semantic steps), but more risk; viable as Phase-2 stretch target.
- **Puzzle-3x3** (4x4 etc.): combinatorial, hierarchical → matches Dyck-2 failure pattern.
- **Powderworld**: 32×32 2D drawing → analog of GoL failure.
- **PointMaze-stitch / AntMaze-stitch**: stitching needed; DT cannot stitch out-of-the-box.
- **HumanoidMaze-* / AntMaze-large**: long-horizon hierarchical, Dyck-2 ceiling territory.
- **Pixel variants**: encoding-alignment failure mode (DINOv2/MiniGrid).

### Reuse plan (Phase 1 cheap test)

1. New env loader: `ogbench.make_env_and_datasets("cube-double-play-singletask-v0", compact_dataset=True)`.
2. Adapter dims swap: state 19-d → encoder, action 5-d → decoder (Walker2d 17→6 today).
3. Backbone: **GemmaDTFast L24-29** unchanged (matches `WALKER_BASELINES.md` SHA).
4. Single-seed n=1 sanity at lr=1e-4, batch=64, 100K iter, eval_every=10K, target_return=task-max.
5. Compare against GCBC reference impl (already in OGBench repo, JAX) trained on same dataset.

### H0 (binding)

- **H0a (likely-success)**: GemmaDTFast on cube-double-play state ≥ GCBC reference + 5 success-rate points.
- **H0b (signal-direction)**: GemmaDTFast > untrained-Gemma (random-init L24-29) by ≥ 10 pts. NC1 control.

PASS H0a → write up as "frozen-LLM-substrate transfers to OGBench manipulation."
FAIL H0a → narrows transfer claim further (state-based locomotion only, not state-based manipulation).

### Phase 2 (gated)

- Cube-triple / Scene-play with bigger model
- Substrate compression port: re-run E0 layer-drop curve from Walker2d compress on cube-double
- Frozen-vs-distilled student (parent plan Tier C MOHAWK distillation)

---

## 5. Out-of-scope / deferred

- Pixel observations (encoding alignment risk).
- Stitching datasets (DT framing mismatch).
- Long-horizon (HumanoidMaze, large Puzzle, cube-octuple).
- Online RL fine-tuning.
- New architecture invention — re-use GemmaDTFast as-is.

---

## 6. Notes

- Phase 1 walker2d-compress (E0 layer-drop) **continues running in parallel** on L40S `ubuntu@54.210.7.55` tmux `e0_3l` + queue. Independent worktree (`borrowed-geometry-compress`); no interference.
- This survey is preparatory — no GPU spent yet on OGBench. Implementation lives on next branch/worktree per parent plan workflow.

Author: ab@abay.tech (Agent 4), 2026-04-27.
