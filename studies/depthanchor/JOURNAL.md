# DEPTHANCHOR journal

One entry per milestone: date · what changed · why · what is open. Predictions are written before
unblinding under a `PREDICTIONS` heading and are never backfilled.

## 2026-09-08 · code read, seeded, instruments built, nothing measured

**Read on the control plane, not from memory.** The checkpoint's remote code was seeded to S3 by
`infra/aws_pg/seed_depthanchor_cpu.sh` (stage 1, within a minute of launch) and read there:
`modeling_molmoact2.py` (191 kB), `configuration_molmoact2.py`, `processing_molmoact2.py`,
`inference.py`, `config.json`, `norm_stats.json`. Same for the two released reference scripts
(`generate_depth_annotation.py`, `reconstruct_from_tokens.py`), vendored at
`infra/pg/vendor/molmoact2/` with their sha256.

**What the code says, against what the spec assumed.**

| spec §  | claim | what the code says |
|---|---|---|
| §2 | injection replays `b'` because every cell is marked unchanged | confirmed. `_compute_depth_update_mask` (lines 1179–1226) marks a cell for regeneration only when patch cosine < `_DEPTH_REASONING_THRESHOLD` = 0.996; identical arrays give 1.0, `_build_depth_update_spans` then yields one span `(0, 100, False)` and `_generate_depth_prefix` replays the whole grid through one `_run_depth_decode_step` call |
| §2 | greedy depth decoding | confirmed, and CONSTRAINED: `_project_depth_logits` restricts the logits to `lm_head.weight[153985:154113]`, so the grid can only contain depth codes. After the grid the head is unconstrained and must reach `<depth_end>` within `max(8, action_horizon)` steps or the released code raises |
| §2 | flow sampling deterministic given `generator` | confirmed, and the noise is drawn OUTSIDE the CUDA graph (`generate_actions_from_inputs` → `torch.randn(..., generator=generator)`; `ActionCudaGraphManager.run_action_flow` copies the fresh trajectory and the fresh KV context into the static buffers). The graph is a replay of the flow loop only |
| §2 | actions "in the checkpoint's normalized action units" | NOT what `predict_action` returns: it returns `unnormalize(clip(a, −1, 1))` in robot units, and the libero gripper dimension is not normalized at all. See amendment A2 |
| §2 line numbers | `_run_depth_decode_step` at 4386–4397, `predict_action` at 4248, argmax at 4357, flow at 3240 | the line numbers do not match this revision (`593d25fc`): `_run_depth_decode_step` is at 4138, `predict_action` at 4503, `_generate_depth_prefix` at 4227, `_run_action_flow_loop` at 3137. `_compute_depth_update_mask` at 1179 matches. Every claim was re-verified against the code rather than the line number |
| — | not in the spec at all | `action_expert_depth_gate`: a per-layer sigmoid gate on the depth positions' keys and values, initialized at bias −4.0. Amendment A0; this is now both a readout and the matched ablation |

**Seeded** (`s3://pg-lineage-769063704696/`, one m7g.medium instance-hour, DONE 21:11Z):
`allenai/MolmoAct2-Think-LIBERO` (21.8 GB, full) and `allenai/MolmoAct-7B-D-0812` (partial: `vae-final.pt`
31 MB + `depth_anything_v2_vitb.pth` 390 MB + text files only) under `weights/hf/hub/`;
`allenai/MolmoAct2-LIBERO-Dataset` (23.8 GB, 378 parquet files + meta) under `depthanchor/liberods/v1/`.
`infra/pg/matrix_repo_facts.json:_meta.bucket_dirs` re-listed from the bucket (22 → 24 dirs).

**Built** (all torch-free except the model and simulator layers): `infra/pg/depthanchor_core.py` (units,
edits, projection, statistics, gates with three branches each, the §6 rules),
`depthanchor_frames.py` (the 120-frame pack), `depthanchor_model.py` (the actor, the depth references,
the gate readouts), `depthanchor_libero.py` (env, camera bank, rollout arms),
`depthanchor_cells.py` (the nine cells + aggregation), `depthanchor_figures.py` (F1–F9),
`infra/aws_pg/jobs/depthanchor_{dryrun,preflight}.py`.

**Offline gate GREEN before any GPU-hour** (`python -m infra.aws_pg.jobs.depthanchor_dryrun`): the core
self-test reaches every branch of every gate (pass / fail / CANCELLED) and every label; the frame pack
round-trips on a synthetic LeRobot-v3 dataset written for the purpose, and a corrupted file offset raises
instead of packing the wrong picture; and the nine cells plus the §6 rules recover the planted physics —
a stub that ignores the grid gives H_epi, one that reads it without spatial structure gives H_gate, one
that reads the target cells with a direction gives H_geo. The three planted modes also exercise all three
branches of the depth-room gate G4b (fail / reduced / pass).

**Amendments A0–A9** written into `SPEC.md` §13 before the first measurement.

### PREDICTIONS (written 2026-09-08 21:40Z, before the preflight ran; nothing measured yet)

- P1 (weights only) The trained per-layer depth gate's median sigmoid is **below 0.20**, i.e. training
  left the −4.0 initialization largely in place. Refuted if the median exceeds 0.20.
- P2 The depth-matched room check G4b comes out **reduced or fail**, i.e. removing the depth prefix
  entirely moves the action by less than three times the flow-sampler noise. Refuted by G4b = pass.
- P3 The offline label is **H_epi or H_gate**, not H_geo. Refuted by H_geo.
- P4 Closed-loop success under C-shuffle is **within the Wilson interval of C-normal** on at least three
  of the four suites. Refuted by a separated drop on two or more suites.
- P5 G0 passes at 1e-4 (the injection path is the path the expert reads) and the seed floor is non-zero
  on every frame. Refuted by either failing; either would stop the study rather than shade it.
- P6 G1 passes: the model's decoded grid correlates with the pipeline that wrote its training targets
  above the shuffled-bins 95th percentile. Refuted if it does not, which would cancel every clause
  stated in decoded metres.

The director's prior, recorded in SPEC §11 before any of this: "H_gate or a weak H_geo is most likely,
because the adaptive-replay design already assumes stale depth is good enough for unchanged cells."
P1–P3 are mine and are more pessimistic than that; the gate's initialization is the reason.

Open: the preflight has not run. Nothing is measured. No freeze tag yet — the freeze is a tagged commit
before the first decisive cell (the contrast session), which by §9 comes after G0, O-seed, O-ceiling and
O-shuffle.
