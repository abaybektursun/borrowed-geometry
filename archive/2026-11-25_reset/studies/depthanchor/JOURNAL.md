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

## 2026-09-08 22:05Z · five preflight attempts, five environment bugs, no science yet

The instruments are built and the offline gate is green; the simulator environment took five tries, and
every failure was in the harness rather than in the science. Recorded because each one is a fact about
this box that the next session should not rediscover:

| attempt | prefix | died on | fix |
|---|---|---|---|
| 1 | `results/depthanchor/preflight/1` | `FileNotFoundError: libero_tabletop_base_style.xml` while building the arena — `hf-libero` ships NO scene assets and fetches them from the hub, which `run_job.sh`'s `HF_HUB_OFFLINE=1` turns into a warning plus a fallback | fetch the assets before the first import |
| 2 | `.../preflight/2` | `apt-get` exit 100: the DLAMI's `unattended-upgrades` holds the dpkg lock for the first minutes of boot, which only showed up once `--no-weights` let python start before the 22 GB sync had covered for it | `-o DPkg::Lock::Timeout=900` |
| 3 | `.../preflight/3` | assets still missing: `import libero.libero` only writes `~/.libero/config.yaml`, it does not trigger the download | download `lerobot/libero-assets` explicitly (a dataset repo whose root IS the assets tree), mirror it to `s3://…/depthanchor/libero_assets/v1/` for the later sessions |
| 4 | `.../preflight/4` | `LocalEntryNotFoundError` while `HF_HUB_OFFLINE` said "0": `huggingface_hub` reads that variable into a module constant at import time, and the import ran before the flip | do the download in a fresh child process with the environment inherited |
| 5 | `.../preflight/5` | in flight | — |

Two bugs of my own, both found before any measurement:

- **The frame pack was built before the projection convention was validated.** The target cells are the
  output of a camera projection, and gate G3 checks that projection — but in the first stage order the
  pack came first, so a wrong sign convention would have been baked into every target cell and only
  flagged afterwards. The preflight now runs `orient` before `pack`; `probe_orientation` measures all
  four combinations of {flipped, unflipped} × {OpenGL-signed, OpenCV-signed} against the rendered depth
  buffer plus a transposed-camera control that must fail; the winning convention is banked and threaded
  into the pack and the closed loop. The verdict blocks unless exactly one convention passes.
- **Rule 2b's interval was anti-conservative.** See SPEC §13 A10: the frame-level bootstrap of the
  pooled Spearman excluded 0 on 9 of 100 pure-noise trials against a nominal 5, because the six records
  inside a frame share that frame's noise. Rule 2b now decides on a within-frame permutation null,
  measured at 5/100 on the same nulls, and rule 2a additionally requires BH rejection.

Also banked: the latency stage now RAISES if changing the generator seed moves the action no more than
repeating the same call, because the seed floor is the denominator of every ratio in the study; a
missing O-shuffle cell now raises rather than being scored as "the prefix is not read"; and `done` from
robosuite is no longer read as success on its own (it also fires at the horizon) — the task's own
`_check_success` decides and both are recorded.

Open: the preflight has still not produced a single measurement. Nothing is unblinded. No freeze tag.

## 2026-09-08 22:25Z · G3 refused, and it was right to

The environment finally ran end to end (`results/depthanchor/preflight/5`: env, cam and orient all
banked), and the first thing the study measured was that its own projection was wrong. G3's verdict was
CANCELLED and no convention passed:

| variant | median depth error at the projected pixel |
|---|---|
| flip + OpenGL sign | ∞ (the point projects behind the camera on every frame) |
| noflip + OpenGL sign | ∞ |
| flip + OpenCV sign | 0.42 m |
| **noflip + OpenCV sign** | **0.114 m** — the best, and still 4× the 3 cm tolerance |
| wrong camera (rotation transposed) | ∞ — the registered control fired |

Two errors of mine, both found by the gate rather than by inspection:

1. **Three conventions had been collapsed into one flag.** Which pixel-sign convention the banked
   extrinsics want, which row of the rendered buffer a projected point indexes, and whether the image the
   MODEL is given is that buffer or its vertical mirror are three separate questions with three separate
   answers. They are now `opengl`, `depth_flip` and `render_flip`, all measured: the first two by G3, the
   third by the dataset (which is what the checkpoint was trained on). `cells_from_pixels` takes `v_flip`
   because the depth grid is indexed in the model's image, and `axis_into_scene` is now derived from the
   chosen convention rather than banked, so the sign of Δ_z cannot disagree with the projection that
   produced the cells. Also: `view_dir_world` as banked in the camera bank was `−R[:,2]`, which under the
   convention the measurement chose points AWAY from the scene — every Δ_z would have had its sign
   inverted.
2. **The 3 cm depth tolerance was the wrong instrument.** The end-effector site sits between the gripper
   fingers, so the surface a camera ray hits can be centimetres away; 0.114 m is what a correct
   projection can look like. G3 is now two halves, each with a transposed-camera control that must fail:
   agreement with robosuite's OWN projection of the same point to under 1 pixel — which is what licenses
   using the banked matrices in the offline cells, where robosuite is not importable — and rendered-depth
   agreement within 15 cm AND at least 5× better than the wrong camera. The verdict additionally requires
   that exactly one convention passes.

The pack is now built in two passes with the dataset-agreement probe between them, and `attach_cells`
raises if any projected point falls behind the camera or if the viewing axis points away from the path it
just projected. The dry run exercises that failure: building the synthetic pack with the wrong convention
must raise, and it does.

**Correction to A10, same day.** The 9 % Spearman false-positive rate that justified replacing the
bootstrap interval was Monte Carlo noise on 100 trials. At 500 trials: bootstrap 6.4 % [4.6, 8.9],
within-frame permutation 5.8 % [4.1, 8.2] — indistinguishable, both containing the nominal 5 %. The claim
is withdrawn in SPEC §13 A10. The permutation test remains the decision input for rule 2b because it is
exact under the clustered null by construction, which is a design choice and is now labelled as one.

Still no science measured. Nothing unblinded, no freeze tag.

## 2026-09-08 22:50Z · the released dataset's row metadata does not locate rows

`results/depthanchor/preflight/7` got through env, cam and orient (G3 pass, reproducing preflight/6 to
the digit: opencv 0.4499 px) and then died in the pack stage:

```
IndexError: file-334.parquet: local row 783 outside 0..765
```

That is the per-row check earning its place. The row index built from the data files themselves (378
files, 4 int64 columns, 5.5 minutes) pins the defect precisely, and it is narrower than the crash first
suggested:

| field in `meta/episodes` | verdict against the data |
|---|---|
| `dataset_from_index` | **correct for all 1,690 episodes that shipped** (0 disagreements) |
| `length` | **correct for all 1,690** (0 disagreements) |
| `data/file_index` | **wrong for 372 of 1,693 episodes**; it also runs 0–378, i.e. names a `file-378` that does not exist among the 378 files |
| episode coverage | meta lists 1,693 episodes and `info.json` claims 273,465 frames; the files hold **1,690 episodes and 273,083 rows** — three episodes (382 frames) never shipped |

So the released metadata's GLOBAL row numbering is right and its per-file assignment is not. My code
derived each file's offset as the smallest `dataset_from_index` among the episodes meta assigned to it,
which is exactly the combination that breaks: `file-000.parquet` holds episodes 0–2 (843 rows, `index`
0–842) while meta assigns episodes 0–3 to it, and `file-334.parquet` holds episodes 1413–1418 (766 rows,
`index` 239200–239965) while meta assigns 1414–1419.

**Fix.** Row locations now come from `infra/pg/depthanchor_rowindex.json`, built by scanning the data
files' own `episode_index` / `frame_index` / `task_index` / `index` columns (~9 MB of int64 for the whole
dataset) with these invariants checked at build time and again at load: one file per episode, contiguous
rows within an episode, one task per episode, frames numbered 0…length−1, files in order, and `index`
running 0…273,082 with no gap. The 120 frozen frames touch 37 of the 378 files. `meta/` is still read, for `tasks.parquet` (the only place the task text
lives, keyed by the data's own `task_index`) and for provenance — and the pack stage now banks
`row_index_vs_meta.json`, which counts how many episodes meta misplaces, because "the metadata is wrong"
is a claim and that is its number.

The episode-to-task association is checked independently rather than trusted: the dataset-agreement probe
correlates each selected episode's own first frame against the rendered init states of the task the row
index says it belongs to, and the preflight verdict blocks if that correlation is not near 1. A shifted
task association would show up there as a mismatched scene.

The dry run's registered failing input changed to match: corrupting a row location must raise, and it does.

## 2026-09-08 23:10Z · two facts about the released dataset, from the first real pack

`results/depthanchor/preflight/8` (terminal, exit=1) got through the row index and the frame reads and
banked two measurements before it stopped:

**The released episodes do not start from LIBERO's shipped init states.** The plan was to license the
camera on the offline frames by matching each selected episode's own first frame against every rendered
init state of its task. Over 6 episodes × 50 init states the best correlation was **0.085**, with the
second best at 0.084 — i.e. no init state reproduces a dataset frame, and the "best" one is noise.
(`preflight/8/out/dataset_agreement.json`.) That probe answers a provenance question, not the camera
question, and as a gate it would have blocked the study for the wrong reason.

**The dataset's images are the vertical mirror of the raw rendered buffer.** The init-state-independent
fallback decided it: the dataset frames' mean row profile correlates **+0.662** with the mirrored render
and **−0.469** with the raw one. So `render_flip = true`, which is a different convention from
`depth_flip = false` (G3's) — the two vertical questions really do have different answers, which is why
they are now separate flags (A7).

**What replaces the init-state probe** (A14): a check that needs no simulator and no vision model and
tests exactly what the target cells depend on — between consecutive dataset frames the thing that moves
is the arm, so the centroid of |image(t+1) − image(t)| is where the arm is, and the projected
end-effector should be near it. Both vertical conventions are computed; the wrong one mirrors the
projection and must be worse. `render_flip` is decided by that comparison, and the preflight blocks
unless it is decisive.

**And a frame that cannot answer the question** (A13): `libero_10:e249:f210`'s whole future end-effector
path projects outside the agentview image, so it has no target cells. The draw now oversamples 2× in the
same seeded order and keeps the first 30 usable frames per suite, with every skip banked.

Also confirmed in-job: the row index loads from the repo, `372 of 1693` episodes are assigned to the
wrong file by `meta/episodes`, and the 120 frames needed 39 of the 378 parquet files.

## 2026-09-09 05:00Z · five instrument bugs found by reading the mirror back through every caller

`preflight/10` was killed three minutes in, before it cost anything, because A15's horizontal mirror had
two callers that still used the rendered buffer's own orientation. Then the same read was carried through
the sessions that have not run yet. Nothing measured here; five instruments that would have produced
plausible numbers were repaired first.

1. **The directional sign was going to be read off two mirrored grids.** `stage_polarity` compared the
   model's decoded grid — which is over the DATASET-oriented image — against
   `real_depth(flip=depth_v_flip)`, which is in projection space. With `render_hflip` true those are
   horizontal mirrors of each other, and a mostly-vertical depth gradient keeps enough correlation that
   the number would have looked fine. The metric depth now goes through `model_space_depth`, the exact
   transform `obs_to_frame` applies to the RGB, and both mirrors are banked as the registered failing
   inputs: DepthAnything-2 on the model's own image has to prefer the aligned grid by 0.02, and
   `ready_for_gates` blocks if it does not (claim D-16).
2. **The preflight's known number would have run the policy on unmirrored images** while the loop session
   runs it on mirrored ones — `rollout(flip=…)` without `hflip`. Both flips are passed and recorded.
3. **The contrast session read G3 from `stages.proj`**, a stage name that does not exist; the preflight's
   is `orient`. G3 would have arrived at the merged decision as CANCELLED while the preflight recorded it
   as a pass. The claims record had the same two typos (D-5, D-6).
4. **Rule 3 was easier than the pre-registration.** `confirms_rule2b` was "either shift arm separated in
   either direction"; §6 rule 3 says "C-far **and** C-near differing from C-normal **in the predicted
   direction**". On a success rate that direction is below C-normal for both arms, so an arm that BEATS
   C-normal was being counted as confirmation of a geometric read. Corrected to the spec's reading, with
   the looser one reported beside it, and three self-test cases that pin all three outcomes (A16).
5. **Rule 2b can pass with a reversed sign** — it compares |rho| against a null that is itself a
   percentile of |rho|. Reading the prefix backwards is still reading it as a map, so the label stands,
   but `directional_sign_as_predicted` is now banked and a reversal writes itself into the decision's
   notes instead of disappearing into an absolute value (A16).

Two smaller ones: `Actor._call` cleared only two of its five captured keys, so a call with no depth gate
would report the previous call's trained gate as its own; and F7's caption stated the episode count of
whichever (arm, suite) the merge happened to see last.

**What `preflight/11` measured about the projection, before its own pack.** G3 passes at **0.45 px**
against robosuite's own projection, with the transposed camera at **1,232 px** and the rendered depth at
**0.114 m**; the opencv pixel convention is the only one of the four that passes. The vertical depth
indexing is decisive (raw 0.114 m against mirrored 0.424 m) but the HORIZONTAL one is not: raw 0.1138 m
against hflip 0.1199 m, a 5 % margin, because the rendered scene is nearly symmetric about the camera
axis. `render_hflip` is derived from that thin measurement, so the five-episode known number is now its
arbiter as A15 promised — `--render-hflip on|off` re-runs the same five episodes with the alternative and
writes the winner back into the banked orientation. A policy given a mirrored world does not reach for
anything, and the success rate says so without an argument.

**A retraction inside this entry.** The 2026-09-08 23:10Z entry above states, as a measurement, that *"the
dataset's images are the vertical mirror of the raw rendered buffer"* — from the row-profile probe, +0.662
mirrored against −0.469 raw, and it concluded `render_flip = true`. The motion percentile on 213 frames of
the frozen pack says the opposite on that axis: identity 0.4275, **vertical mirror 0.3775**, so
`dataset_v_flip` is false and, with `depth_v_flip` also false, `render_flip` is **false**. The two probes
are not equally good and the newer one is not merely newer: the row profile correlates a dataset image
against a RENDERED image of a scene that does not match it (its own best correlation over 50 init states
is 0.085, because the released episodes do not start from LIBERO's shipped init states), while the motion
check measures the world-to-pixel map inside the dataset's own images, against a null, with a margin. The
earlier statement is retracted; the row-profile numbers stay banked in `dataset_agreement` and the
watcher no longer prints them as the answer.

## 2026-09-09 06:20Z · the render transform, settled by the policy: 5/5 at 180°

`results/depthanchor/preflight/13`. The five-episode known number was run under all four (vertical,
horizontal) render transforms, 5 episodes of LIBERO-Object each, same tasks, same seeds:

| transform | successes | median steps | seconds/episode |
|---|---|---|---|
| **vflip T, hflip T (180°)** | **5/5** | 128 | 25–32 |
| vflip F, hflip F | 1/5 | 220 | 39–45 |
| vflip F, hflip T | 1/5 | 220 | 28–44 |
| vflip T, hflip F | 0/5 | 220 | 39–43 |

The released card reports 100.0 on LIBERO-Object. Our rollout loop reproduces it exactly at one of the
four transforms and fails at the other three, four of five episodes hitting the 220-step horizon. Claim
D-7 is MEASURED, and the transform question is closed by the policy rather than by choosing between
projection probes.

**The new instrument agreed with it before the rollouts ran.** The `vertical` stage (A18) measures which
way up a dataset image is, from depth: on 12 dataset frames DepthAnything-2's disparity rises with the
cell row at **+0.768** and the model's own decoded grid at **+0.819**; on 6 raw renders the metric
disparity FALLS with the row at **−0.837**. Opposite signs, both controls satisfied, so a rendered image
needs a vertical flip to look like a dataset image. Combined with the motion percentile's horizontal bit,
the dataset image is the 180° rotation of the raw buffer, and a world point projected to `(u, v)` appears
at `(255 − u, 255 − v)`.

**And the model's own depth grid confirmed the fix.** Under the corrected transform the polarity stage
reads the decoded grid against the simulator's metric depth at **−0.969** (it was **+0.903** under the
wrong one) and against DepthAnything-2 at **+0.971** (it was −0.805) — the same agreement the model shows
on dataset frames (+0.966, G1). So the decoded scale is a disparity, higher = nearer, exactly as A4
registered, and the directional predictor of §6 rule 2b keeps its sign.

**What this cost and what it saved.** The wrong vertical bit came from the motion percentile, whose bias
on that axis is now measured rather than suspected: the LIBERO arm is a tall structure, so the vertical
mirror of the gripper's pixel lands on the arm as well (0.925 for the right horizontal bit with the wrong
vertical one, against 0.68 for both right). Had the gate session run on `preflight/12`'s pack, every
target cell would have been mirrored top-to-bottom and the target-versus-background contrast — the study's
primary number — would have been aimed at the wrong cells while every gate read green. No session ran.

**Everything else `/13` measured.** G0 **pass** at 1.19e-07 over 20 frames (the injection path reproduces
the natural call to float32 epsilon), tail tokens 1 on every frame; the seed floor non-zero, median
0.0130. G1 **pass**: median Spearman of the decoded grid against DepthAnything-2 **0.966**, against a
shuffled-bins 95th percentile of 0.547, and the released pipeline's own bins score 0.993 on the same
frames. G2 **fail**: only **10 of 128** codes are separated from their ladder neighbours by more than the
decoder's own placement noise (0.0317), so "k ranks" is undefined and the §8 pivot — each aimed cell
taking the code of that frame's own farthest or nearest cell — becomes the primary spatial contrast, as
pre-registered. G3 **pass** at 0.45 px with the transposed-camera control at 1,232 px. The trained
per-layer depth gate's median sigmoid is **0.01799** against 0.017986 at its `-4.0` initialization: P1
lands, and training moved that gate by nothing.

## 2026-09-09 06:45Z · preflight/14 green, and the gate session launched

`results/depthanchor/preflight/14` is the self-contained preflight: all ten stages in one prefix under the
corrected orientation chain, `ready_for_gates` and `ready_for_loop` both true, no blockers. It reproduces
`/13`'s numbers stage for stage — the vertical measurement to three decimal places, G0 to the same
1.19e-07, G1 to the same 0.966, the loop to the same 5/5 with median 128 steps — which is the only
reproducibility check that matters before a session reads the same pack.

Two amendments closed gaps that the failing G2 opened, both before any session ran:

- **A19**: the depth-grid alignment gate blocked on a clause with no resolution. A vertical mirror costs
  0.13–0.22 of rank correlation; a horizontal one costs 0.017–0.022, which passed by 0.002 in `/12` and
  failed by 0.003 in `/13`. Depth is monotone in the image row, not the column. The gate reads the vertical
  margin and reports the horizontal one.
- **A20**: with G2 failed, §8 hands rule 2a to the within-frame extreme swap and said nothing about rule
  2b. Reading rule 2b off the ladder would have correlated Δ_z against realized shifts that are near zero
  by the very measurement that failed G2 — a clause that cannot fire. The directional clause now reads the
  same manipulation the spatial clause does, all three families are banked with their predictor ranges, and
  the offline gate runs the failing branch and recovers the planted H_geo through the pivot.

The gate session (`results/depthanchor/gates/1`, 2,640 calls, budget 180 min from the measured 0.868 s per
injected call) runs every CONTROL cell and nothing that can answer the question: the model's own grid, its
identity replay, seven further sampler seeds, the RGB ceiling, the depth gate forced to 0 and to 1, eight
spatial permutations, the constant grid, and the identity call repeated at the end of each frame. `m`, the
two room verdicts and rule 1 are frozen from it before any target cell exists.

PREDICTIONS, restated before that artifact exists (P1–P6 are in the 2026-09-08 entry and unchanged; P1 has
landed at 0.01799): the seed floor will be small against the RGB ceiling, so `m` will be well below 1; G4b
(the depth-matched ceiling) will come out **reduced or fail** (P2); and rule 1's shuffle clause will sit
inside the margin while the whole-prefix clauses — the constant grid and the depth ablation — may or may not
clear it. If the shuffle clears the margin, P3's H_epi is refuted and the label moves to H_gate or H_geo.

## FREEZE — 2026-09-09 07:37:42Z · `m` = 0.1102, and rule 1 says the prefix is not read

`results/depthanchor/gates/1`, 120 frames, 2,640 scored calls, **zero** edits the model would not
complete, **zero** tail-token mismatches, and the identity replay repeated at the end of every frame
reproducing the first one to **0.0** on all 120. The depth prefix occupies 103 positions on every call.

**The frozen margin.** `m` = **0.11022475826579249** — the 95th percentile over frames of seed floor over
RGB ceiling, in the primary normalized units. `results/depthanchor/gates/1/out/freeze.json`.

**The control cells** (median over frames, primary units, each against the identity replay of the model's
own grid):

| cell | absolute Δ | Δ / C(f) | 95 % interval on the ratio |
|---|---|---|---|
| seed floor S(f) — 7 further sampler seeds | 0.01439 | — | — |
| RGB ceiling C(f) — another task's image | 0.38523 | 1 | — |
| depth ablation — the checkpoint's own gate forced to 0 | 0.02283 | **0.0637** | [0.0598, 0.0703] |
| the gate forced to 1 — the prefix un-gated | 0.00654 | 0.0181 | [0.0165, 0.0198] |
| O-shuffle — 8 spatial permutations | 0.000307 | **0.000868** | [0.000801, 0.000976] |
| O-const — every cell at the median-depth code | 0.001005 | **0.00276** | [0.00255, 0.00300] |

**The room checks.** G4a (the spec's RGB ceiling over the seed floor) = **24.09** [21.75, 27.53], a clear
**pass**: the readout has room. G4b (the depth-matched ceiling over the same floor) = **1.66** [1.43,
1.93], **reduced**: removing the depth prefix entirely moves the action 1.66 times the flow sampler's own
noise. **P2 lands** — it predicted reduced or fail.

**Rule 1.** All three whole-prefix clauses are inside the margin, by two orders of magnitude:
shuffle 0.00087, constant grid 0.00276, depth ablation 0.0637, against `m` = 0.1102. `read` = false,
`read_positionally` = false. The frozen label after rule 1 is **H_epi**, and the spec's shuffle-only
reading of rule 1 (A11) agrees with the amended one.

That is a well-powered negative, not an absent measurement: the depth ablation — the most any depth edit
can do, since it is the limit of the checkpoint's own gate — is itself only 1.66 times the sampler noise,
and the shuffle is **74 times smaller than that ablation** and 47 times smaller than the seed floor. The
channel is narrow, and the study's manipulations move a small fraction of a narrow channel.

**The gate at 1 moves the action LESS than the gate at 0** (0.00654 against 0.02283). Both are far from
the trained 0.018, and the expert's response to its depth K/V is not monotone in the gate; it is recorded
here because it is the kind of thing a reader would otherwise assume away.

**The trained gate, per layer, over 120 frames**: median of the per-layer medians **0.01798**, minimum
0.01604, maximum 0.02060, against sigmoid(−4.0) = 0.017986 at initialization. Training moved the depth
gate of all 36 layers by less than 0.003 of sigmoid. **P1 lands.**

Frozen at `2026-09-09T07:37:42Z`. Nothing in §6 of `infra/pg/depthanchor_core.py` changes after this
point; a rule found wrong later gets a dated exploratory addendum and the frozen rule still decides.

## UNBLINDING — 2026-09-09 08:55Z · the offline label is H_epi, and it is not an absence

`results/depthanchor/contrast/1`, merged with the frozen gate records: 5,040 scored records over the same
120 frames, **zero** refused edits, **zero** refused single-cell edits, **zero** tail-token mismatches, and
the cross-session check exact — **120 of 120** frames produced a model grid identical to the gate session's,
reference drift **0.0**. The recomputed margin equals the frozen one (`m_matches_frozen: true`).

**The label.** Rule 1: no whole-prefix change clears the seed-floor margin, so **H_epi**, with the decision's
own note quoted in the artifact. Rule 2's clauses are computed and reported but cannot promote a label rule
1 did not give.

**Rule 2a, the k-ladder** (paired target − background per frame, primary normalized units, 120 frames):

| k | paired Δ | 95 % interval | permutation p | target | background |
|---|---|---|---|---|---|
| −16 | −1.52e-05 | [−3.02e-05, −5.67e-06] | 0.062 | 1.12e-04 | 1.35e-04 |
| −8 | −1.51e-05 | [−2.22e-05, +1.67e-07] | 0.079 | 1.14e-04 | 1.28e-04 |
| −4 | −1.23e-05 | [−2.51e-05, −5.74e-06] | 0.002 | 9.77e-05 | 1.19e-04 |
| +4 | +2.03e-06 | [−1.71e-05, +1.64e-05] | 0.615 | 1.34e-04 | 1.32e-04 |
| +8 | −6.18e-06 | [−1.96e-05, +5.51e-06] | 0.883 | 1.23e-04 | 1.37e-04 |
| +16 | +5.97e-06 | [−1.05e-05, +2.36e-05] | 0.374 | 1.25e-04 | 1.23e-04 |

**Rule 2a under the §8 pivot**, which is the primary spatial contrast because G2 failed: far −9.85e-06
[−2.38e-05, +6.20e-06] p = 0.947; near −2.57e-05 [−3.83e-05, −1.54e-05] p = 0.001. The clause needs BOTH
positive; one covers zero and the other is significantly **negative**. Editing the cells the gripper is
about to reach moves the action slightly LESS than editing count-matched cells elsewhere.

**Rule 2b, the directional clause**, in all three families (predictor = −(realized decoded-depth shift), so
positive = "told it is farther, commands farther"):

| family | target Spearman | permutation p | background \|rho\| 95th pct | clears the null |
|---|---|---|---|---|
| pivot swap (deciding) | **−0.651** [−0.719, −0.577] | < 0.001 | 0.678 | **no** |
| k-ladder | −0.473 [−0.552, −0.389] | < 0.001 | 0.390 | yes, on magnitude |
| pooled | −0.528 [−0.598, −0.459] | < 0.001 | 0.537 | no |

Every family's predictor has full range and no zero-inflation (non-zero on 100 % of records), so this is a
measurement and not an empty clause. The background cells show the same size of correlation as the target
cells — 0.678 against 0.651 — which is the point: the relation between an edit's decoded-depth size and the
action's motion along the viewing axis is a property of the EDIT, not of where it was made.

**Rule 4, anchor concentration** (descriptive): the target cells hold **0.116** [0.087, 0.128] of the total
per-cell importance against **0.120** expected from their count alone, over 8 mapped frames. Exactly their
share.

**Why this is a well-powered negative and not a failure to measure.** The paired intervals' half-widths are
9.7e-06 to 1.7e-05 in primary units — **0.0004 to 0.0007 of the depth-ablation ceiling** and 0.0007 to
0.0012 of the seed floor. The study resolves a target-versus-background difference two thousand times
smaller than the entire dynamic range of the channel it is probing, and finds nothing positive.
`primary_resolves_within_depth_channel: true`.

**The whole ladder of manipulations, as fractions of an RGB swap** (median over 120 frames): removing the
depth prefix entirely 0.0637, un-gating it 0.0181, a constant grid 0.00276, eight spatial permutations
0.000868, count-matched random-cell edits 0.000264. The frozen margin is 0.1102. Nothing comes close.

**P3 stands** (H_epi or H_gate, not H_geo; the artifact says H_epi). **P1** and **P2** landed at the freeze.

## 2026-09-09 09:40Z · the critic pass (a different model), and what it changed

A different model (Sonnet, no access to this session's reasoning) was given `checks/CRITIC_BRIEF.md`, the
committed artifacts and read-only shell, and asked to find the number that is wrong, the gate that could
not have fired, and the sentence the artifact does not support. Twelve findings; the dispositions:

**It recomputed the headline independently and bit-exact.** From `gates/1/out/records.json` with its own
numpy — not the study's code — it rebuilt the per-frame tables and got `m` = 0.11022475826579249,
shuffle/C 0.0008676719045497007, const/C 0.0027590106591849585, ablation/C 0.06369138175755501, G4a
24.086990941851894, G4b 1.6646183154315735, every one matching `freeze.json` exactly. From
`contrast/1/out/records.json`: every per-k paired median to the last printed digit, the pivot far/near
medians, an independent sign-flip permutation test giving p = 0.950 and 0.00065 against the reported 0.947
and 0.001, the deciding Spearman −0.6512450557832234 bit-exact, its background null reproduced at 0.6780
against 0.678 with a different RNG, and the anchor share 0.11563297218556091 bit-exact. It also walked §6
by hand and confirmed the label the code produced is the label the frozen rules give, including that rule
1's amended form (A11) was applied and that rule 2's fields are computed before the early return, so
"reported but cannot promote the label" is literally true.

**Two defects, both fixed:**

1. **F5's title rounded a real effect to zero.** `"{:+.4f}"` on a paired difference of order 1e-5 printed
   `-0.0000 [-0.0000, +0.0000]` above a panel plotting the real values — a title asserting the opposite of
   its own figure, against §10's rule that a figure carries its finding in its title. Titles now format at
   two significant figures in whatever notation fits the magnitude.
2. **F4 is absent from the contrast session's own figure set** because that job does not build the decoded
   strips (it has no VQ-VAE loaded). It is drawn by the figures job, which does, and the dry run confirms
   all nine. Recorded rather than papered over: the contrast session's `figures` stage lists F1, F2, F3, F5,
   F6 and that is the complete truth about that prefix.

**Two limits it stated more sharply than the journal had, both adopted:**

3. **What the closed loop can resolve.** At n = 10 per arm per suite, a Wilson interval separates from
   C-normal's 10/10 only at **4/10 or below**; 5/10 still overlaps. Pooled over four suites (n = 40) the
   threshold is **32/40**. So the closed loop can refuse a collapse of 60 points per suite or 20 points
   pooled, and no more than that. Every arm scoring 10/10 with `done_flag` and `check_success` agreeing on
   140 of 140 episodes is therefore evidence against a large closed-loop effect, not against a small one.
4. **A ceiling is not the same as an unused channel.** Both available suites are saturated for every arm,
   which is consistent with the model never using depth AND with these particular tasks not requiring it.
   The design does not separate the two, and the closeout says so. (The critic named a 2025 preprint
   arguing LIBERO success can reflect layout memorisation; its full text has not been read here, so it is
   noted as worth reading and is not cited as support for anything.)

**One reading trap, now labelled.** In the rule-2a table the marginal `target` and `background` medians do
not subtract to the paired statistic — median(a) − median(b) ≠ median(a − b), and at k = +8 the two differ
by more than a factor of two. The paired column is the statistic §6 registers; the marginals are context.

**One thing it checked that looked wrong and was not.** `g0_max_abs_delta_norm` is 1.1920928955078125e-07
in five different sessions, which reads like a hardcoded constant. Within one session it takes four
distinct values — 5.96e-08, 8.20e-08, 8.94e-08, 1.19e-07 — every one an integer multiple of the float32
ULP at 1.0, i.e. genuine rounding noise, and the reported figure is the maximum over frames.

**Its disposition: do not close yet** — two loop suites were still running, D-12 was open, the stored
closed-loop confirmation had to be recomputed under the frozen label rather than quoted, and the two figure
defects needed fixing. All four are addressed above or below.

## 2026-09-09 09:55Z · the closed loop is not reproducible run to run, and that is measurable

`loop/goal/1` died at rollout 54 of 70 (the short-grid bug) and `loop/goal/2` re-ran the same suite with the
same tasks, the same seeds, the same render transform and the same code apart from the guard that never
fired in the second run. The two share **54 rollouts**, which makes an unplanned but free reproducibility
measurement:

- success **flipped on 4 of 54** shared rollouts — **7.4 %** [2.9, 17.6] (Wilson 95 %);
- the step count is **identical on only 4 of 54** — median absolute difference **4 steps**, mean 16, max 138;
- the flips are spread across arms (C-const 1/10, C-fresh 1/10, C-stale 1/10, C-far 1/4) and neither
  C-normal nor C-shuffle flipped.

C-fresh flipping is the informative one: that arm applies no edit at all, it only regenerates the grid every
step. So the flip is not the edit — it is the trajectory. Everything the seed controls is fixed, so what
varies is outside it: floating-point nondeterminism in the GPU kernels and allocator state are the
candidates, and this study did not isolate which. A 200-step closed loop amplifies 1e-7 into a different
path, and LIBERO's success flag is a step function of that path.

The contrast with the offline cells is the point. Single calls are EXACTLY reproducible — the contrast
session reproduced the gate session's model grid on 120 of 120 frames with 0.0 reference drift, and two
identical eager calls agree to 0.0. The chaos lives in the rollout, not in the model.

Consequences, stated where they bite:

- a one-episode difference between arms in a 10-episode suite is inside the run-to-run flip rate and means
  nothing on its own;
- the Wilson thresholds of the previous entry (4/10 per suite, 32/40 pooled) are the design's resolution;
  this 7.4 % flip rate is the noise underneath them, and it is smaller, so the intervals remain the binding
  constraint;
- and a single-seed 10-episode LIBERO number — the unit almost every VLA paper reports — is not stable to
  ±1 episode on re-running the identical configuration.

## 2026-09-09 11:37Z · E1, EXPLORATORY: opening the gate 55× multiplies the effect by 1.3×

`results/depthanchor/ungated/1`, registered in SPEC §14 before its numbers existed. The depth gate forced
to **1.0** for every one of 4,440 calls — verified, not assumed: `gate_mean_values_seen` is exactly `[1.0]`
— against the trained gate's median sigmoid of 0.01799. That is **55×** wider. Zero refused edits, zero
tail mismatches, 120 of 120 frames, its own margin and its own ceilings.

| quantity | trained gate 0.018 | gate = 1.0 | ratio |
|---|---|---|---|
| seed floor | 0.014391 | 0.016644 | 1.16× |
| RGB ceiling | 0.385234 | 0.390288 | 1.01× |
| shuffle | 0.000307 | 0.000417 | **1.36×** |
| constant grid | 0.001005 | 0.000762 | **0.76×** |
| count-matched random cells | 0.000094 | 0.000298 | 3.17× |
| shuffle / ceiling against the margin | 0.000868 vs m = 0.1102 | **0.001153 vs m = 0.1153** | 1.33× |

**The label under the open gate is still H_epi**, `read` = false, and the paired target-minus-background at
|k| = 8 is **+4.0e-07** [−1.4e-05, +1.7e-05] — dead zero. The pivot's far arm covers zero (p = 0.496) and
its near arm is again slightly negative (−1.8e-05, p = 0.019). The directional Spearman is −0.466 against a
background null of 0.478: it does not clear it, exactly as at the trained gate.

§14 wrote down the linear extrapolation in advance: an effect linear in the gate would multiply the
trained-gate shuffle ratio 0.000868 by ~55 to ~0.048, still under the margin. The measurement is
**0.001153** — 42 times smaller than even that prediction. So the response is not throttled by the gate and
is nowhere near linear in it. The depth positions do not carry, at any gate weight this checkpoint can be
given, information that the action expert's queries attend to.

That closes the strongest objection to the frozen result. H_epi is not an artefact of a gate that training
left shut: with the gate wide open, rearranging the whole grid still moves the action by a tenth of a
percent of an RGB swap and by 2.5 % of the flow sampler's own seed-to-seed variation.

One asymmetry worth recording rather than smoothing: the constant grid's effect got SMALLER at the open
gate (0.76×) while the random-cell edit's got larger (3.17×). Both are far below the floor, so neither
changes anything, but it is one more sign that the expert's response to its depth keys and values is not a
monotone function of their weight.

## 2026-09-09 12:10Z · the closed loop, all four suites: rule 3 confirms H_epi

`loop/spatial/1`, `loop/object/1`, `loop/goal/2`, `loop/10/2` — 280 rollouts, 7 arms × 10 tasks × 4 suites,
zero refused edits, zero short grids, zero done-versus-check disagreements, and 3 steps in the whole
long-horizon suite where the aimed cells were undefined (the guard counted them: C-far 1, C-near 2).

| arm | spatial | object | goal | 10 | pooled | Wilson 95 % |
|---|---|---|---|---|---|---|
| C-normal | 10/10 | 10/10 | 10/10 | 10/10 | **40/40** | [0.912, 1.000] |
| C-far | 10/10 | 10/10 | 10/10 | 10/10 | **40/40** | [0.912, 1.000] |
| C-near | 10/10 | 10/10 | 10/10 | 10/10 | **40/40** | [0.912, 1.000] |
| C-shuffle | 10/10 | 10/10 | 10/10 | 9/10 | **39/40** | [0.871, 0.996] |
| C-const | 10/10 | 10/10 | 9/10 | 10/10 | **39/40** | [0.871, 0.996] |
| C-fresh | 10/10 | 10/10 | 9/10 | 10/10 | **39/40** | [0.871, 0.996] |
| C-stale | 10/10 | 10/10 | 9/10 | 10/10 | **39/40** | [0.871, 0.996] |

**Rule 3 under the frozen label: confirmed**, pooled and on every suite separately. H_epi's clause is that
neither C-shuffle nor C-const separates from C-normal, and neither does.

The line that says it best needs no statistics: **C-fresh — which applies no edit at all, only regenerating
the grid every step — scores 39/40, exactly what C-shuffle scores.** Rearranging all 100 depth cells every
step costs the same as leaving them alone. And C-far and C-near, the arms that push the cells the gripper is
about to reach to the frame's own farthest or nearest code, are the two arms that lost nothing at all.

The resolution of that statement, stated with it: at 10 episodes per arm per suite a Wilson interval
separates from 10/10 only at 4/10 or below, pooled at 40 episodes only at 32/40 or below, and two runs of the
identical configuration flip 4 of 54 rollouts. So this refuses a collapse, not a five-point drop. Four suites
at ceiling also cannot separate "the policy never uses depth" from "these tasks do not require it"; what the
offline cells add is that the action itself barely moves when the depth changes, which does not depend on the
task being hard.

---

## 2026-09-09 — corrected by POSTCHECK: the episodes do start from the shipped initial states

The follow-up study (`studies/postcheck/`, cell P5a) re-ran the initial-state match over **all four**
orientations, on 20 episodes against every shipped initial state of each task. The 180° rotation is the
argmax in **20 of 20** episodes, median correlation **0.864** (identity −0.227, vertical +0.423, horizontal
−0.157).

So this study's `episodes_start_from_shipped_init_states: false` and the 0.085 behind it are wrong, and the
cause is now known: that probe compared two orientations, not four, and the dataset's orientation was one it
never tried. `results/RESULTS.md` and `results/INSTRUMENTS.md` carry the correction inline; the recorded JSON
field is left as the run wrote it.

**No verdict here moves.** That probe was abandoned as a gate before the loop ran — the motion percentile
decided the transform, and the 180° pack the closed loop used is the orientation POSTCHECK confirms. What the
correction removes is a false reason, not a result. H_epi stands, and POSTCHECK re-measured the number it
rests on from a fresh download with new code: shuffling all 100 cells moves the action 0.15 % of an image
swap on 40 held-out frames, against 0.087 % here.

---

## 2026-09-09 (later) — the dataset has 379 data files; the hand-typed 378 was wrong

Found while DEPTHOPEN enumerated the same dataset to build a training subset. `depthanchor_preflight.py:366`
passes `n_files=378` as a literal, so the row index behind the frozen frame pack scanned `file-000` …
`file-377` and concluded that `meta/episodes` "references a file-378 that does not exist".

`file-378.parquet` exists: 47.3 MB at revision `fe3ead44`, and the Hub lists **379** entries under
`data/chunk-000`. The dataset viewer counts **273,465** rows over the parquet files against this study's
273,083, and the difference of 382 is exactly the listed length of episodes 1690 + 1691 + 1692 — the three
this study and POSTCHECK both called absent.

**What moves: nothing in the verdict.** The pack samples 1,690 of 1,693 episodes for a per-frame battery; no
readout here claims coverage of the release. The correction is recorded in `results/RESULTS.md` and in
`infra/pg/depthanchor_frames.py`; `depthanchor_rowindex.json` is left as the scan wrote it, since it records
what that scan saw. POSTCHECK's P4 is retagged in its own journal, and DEPTHOPEN re-scans over an enumerated
listing.

**The lesson:** `CLAUDE.md` already bans a hand-typed weight list ("never a hand-typed list") for exactly
this failure. A file count is the same object. Both studies took it as an argument and neither checked it
against the repository listing, and the error's shape was a plausible story rather than a crash.
