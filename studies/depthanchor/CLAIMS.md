# DEPTHANCHOR claims record

One line per load-bearing claim. Status ∈ {PLANNED, MEASURED, CANCELLED, RETRACTED, UNDECIDED}.
CANCELLED is this repo's status for a readout whose own preconditions failed — it is never scored and it
is always stamped in the artifact. Prose cites the ID. A claim contradicted by its own artifact is
retagged the day it is found.

| id | claim | readout | artifact | status |
|---|---|---|---|---|
| D-0 | The released adaptive-depth path replays an injected grid verbatim when the cached image is the current image, so the keys and values the action expert reads are computed from the injected grid | code read + G0 | `modeling_molmoact2.py` `_compute_depth_update_mask` 1179–1226, `_generate_depth_prefix` 4227–4445; `Actor.inject` asserts returned bins == requested | MEASURED (code, 2026-09-08); G0 PLANNED |
| D-1 | MolmoAct2-Think-LIBERO gates the depth prefix with a per-layer sigmoid initialized at bias −4.0 (sigmoid 0.018) before the action expert sees it | weights + config | `config.json` `action_expert_depth_gate*`; `gate_weights_readout` | MEASURED (config, 2026-09-08); trained values PLANNED |
| D-2 | Replaying the model's own grid reproduces the natural action to 1e-4 (G0) | preflight `g0` | `results/preflight/*/out/metrics.json` `stages.g0.gate_G0` | PLANNED |
| D-3 | The model's depth grid is depth: per-frame Spearman against the released annotation pipeline above its shuffled-bins 95th percentile (G1) | preflight `refs` | `stages.refs.gate_G1` | PLANNED |
| D-4 | The 128 codes form a usable order (G2), so "k ranks" is defined | preflight `refs` | `stages.refs.gate_G2`, `code_ladder.json` | PLANNED |
| D-5 | The target-cell projection lands where the rendered depth buffer says a surface is, and a transposed camera fails the same check (G3) | preflight `orient` | `stages.orient.gate_G3`, `projection_probes.json`, `orientation.json` | PLANNED |
| D-6 | Decoded depth is a disparity (higher = nearer), fixing the sign of the directional predictor (G1B) | preflight `polarity` | `stages.polarity`, `polarity_rows.json`, `orientation.json` `polarity` | PLANNED |
| D-7 | Our rollout loop reproduces the released deployment path on LIBERO-Object (≥ 4 of 5 episodes; the card reports 100.0) | preflight `loop` | `stages.loop`, `loop_rows.json` | PLANNED |
| D-8 | The depth channel has room above the flow-sampler noise (G4b, the depth-matched ceiling) | gates session | `results/gates/*/out/metrics.json` `room.G4b_depth_ceiling` | PLANNED |
| D-9 | The prefix is read at all: median Δ_shuffle / C(f) exceeds the frozen margin m (§6 rule 1) | gates session | `aggregate.ratios.shuffle`, `decision.rule1_read_at_all` | PLANNED |
| D-10 | The prefix is read as a map: Δ(target) − Δ(background) > 0 at \|k\| = 8, paired (§6 rule 2a) | contrast session | `aggregate.per_k.8.paired_target_minus_bg` | PLANNED |
| D-11 | The map is directional: Spearman between the realized decoded-depth shift and Δ_z at target cells excludes 0 and exceeds the background null (§6 rule 2b) | contrast session | `aggregate.directional` | PLANNED |
| D-12 | Whatever the offline label, the closed loop confirms or refuses it (§6 rule 3) | loop session | `results/loop/*/out/metrics.json` `confirmation` | PLANNED |
| D-13 | Per-cell importance concentrates in the target cells beyond their share of the grid (§6 rule 4, descriptive) | contrast session | `aggregate.anchor` | PLANNED |
| D-14 | `allenai/MolmoAct2-LIBERO-Dataset`'s `meta/episodes.data/file_index` does not match the shipped sharding, and three of the 1,693 episodes it lists are absent from the data files | scan of all 378 data files' own `episode_index`/`frame_index`/`task_index`/`index` columns | `infra/pg/depthanchor_rowindex.json` (378 files, 1,690 episodes, 273,083 rows) against `meta/episodes`: `dataset_from_index` and `length` correct for every shipped episode, `data/file_index` wrong for **372 of 1,693**, `file_index` range 0–378 for 378 files, `info.json` claims 1,693 episodes / 273,465 frames | **MEASURED** (2026-09-08); incidental to the question, load-bearing for every frame this study reads |
| D-15 | In a DATASET image a world point projected to `(u, v)` appears at `(255 − u, v)`: the released images are the horizontal mirror of the banked camera's projection, with no vertical mirror | motion percentile against 200 random windows per frame, plus the column correlation | `stages.pack.motion_check`, `motion_check.json`; SPEC §13 A15 | **MEASURED** (2026-09-08, 144 frames of `file-000`): identity 0.357, vertical 0.323, **horizontal 0.910**, 180° 0.805; column correlation −0.875 as projected, +0.875 mirrored |
| D-16 | The metric depth grid the directional sign is read against is in the same orientation as the image the model was given, and beats both of its mirrors against the depth reference | preflight `polarity` | `stages.polarity.depth_grid_alignment_abs_spearman`, `depth_grid_aligned`; blocks `ready_for_gates` | PLANNED |
| D-17 | The trained per-layer depth gate's sigmoid at its own bias, min / median / max over the 36 layers (prediction P1: median below 0.20) | weights only, no forward pass | `stages.model.depth_gate_weights`, `provenance.json` | PLANNED |
