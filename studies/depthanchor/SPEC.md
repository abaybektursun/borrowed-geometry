# DEPTHANCHOR — is MolmoAct2-Think's depth map load-bearing or decoration?

## 0. Status and provenance

- Status: **FROZEN.** Tag `depthanchor-freeze-1` (the tag names the commit, so this line does
  not carry a SHA that its own edit would invalidate), frozen at
  **2026-09-09T07:37:42Z** — the moment `results/depthanchor/gates/1` wrote `freeze.json` with
  `m` = 0.11022475826579249, G4a **pass** (24.09), G4b **reduced** (1.66) and rule 1 reading the prefix
  as **not read**. Every control cell had run and no cell that could answer the question had. Nothing in
  §6 changes after this point; a rule found wrong later gets a dated exploratory addendum and the frozen
  rule still decides the headline.
- Parents: `studies/nomix/NOTES.md` §9 (brainstorm and literature checks), `studies/stagediff/CLOSEOUT.md`
  §4 (spec defects this document must not repeat: thresholds without a floor, gates with no room, a
  readout blind by construction, one-sided rules).
- Everything in §1–§4 about the model was read in the checkpoint's own code
  (`allenai/MolmoAct2-Think-LIBERO`, `modeling_molmoact2.py`, 191 kB, line numbers below refer to it)
  and in the paper (arXiv 2605.02881, html). Nothing is from memory.

## 1. Question, hypotheses, refuting observations

**The object.** Before every action, MolmoAct2-Think generates 100 depth tokens, a 10×10 grid where
each cell takes one of 128 learned codes, between `<depth_start>` and `<depth_end>`. The action expert
then integrates a flow-matching field conditioned on the VLM keys and values of the prompt **plus the
depth prefix**. The paper calls the grid "an interpretable intermediate prediction" and reports no
ablation, corruption or steering of it. The codes come from a VQ-VAE (128 codes, embedding 512, input
320 px, downsample 32, depth regression with `max_value=10.0`) fitted on Depth-Anything-V2 depth maps.

**The question.** Does the action expert read the depth grid as geometry, read it as an undifferentiated
signal, or not read it at all?

| hypothesis | claim | the observation that refutes it |
|---|---|---|
| H_geo | the prefix is read as a map: edits to the cells the gripper is about to reach change the action more than count-matched edits elsewhere, and the change is monotone in the decoded depth shift | target-cell edits not larger than background-cell edits (paired bootstrap interval covers 0), or no monotone relation between edit size in decoded depth and the projected action change (Spearman interval covers 0 or is inside the shuffle band) |
| H_gate | the prefix matters as a whole but not as a map: shuffles and counterfactual edits change actions by similar amounts with no spatial or directional structure | shuffle change within the seed floor band (then H_epi), or spatial and directional structure present (then H_geo) |
| H_epi | the prefix is a passenger: actions come from the RGB tokens; any depth edit changes the action no more than re-sampling the flow noise does, and closed-loop success is unchanged under shuffled depth | shuffle change exceeds the seed floor by more than the frozen margin, or closed-loop success under shuffle falls outside the normal arm's interval |
| the boring one | the instrument is broken: injected bins are not the bins the action expert saw | the pass-through gate G0 fails |

H_geo and H_gate are not exclusive on every frame; the decision rule in §6 assigns the label from the
population, and mixed outcomes are reported as mixed.

**Why the question decides something.** If H_geo, the depth grid is a steering handle and a monitor: an
editable, human-readable intermediate that the policy actually uses, which is the property Neel's
reasoning-model lane asks of a chain of thought. If H_epi, the "interpretable intermediate" claim is
decoration and the safety-monitoring use in the model card is unsupported. If H_gate, the grid is a
distribution key, not a map, which changes what an editor of it can do.

## 2. The measurement, exactly

**Unit.** One frame `f` = (agentview RGB, wrist RGB, task string, 8-d proprioceptive state) taken from
a held-out episode of `allenai/MolmoAct2-LIBERO-Dataset`, plus the model's own predicted depth bins
`b_f ∈ {0..127}^100` obtained with `enable_depth_reasoning=True, enable_adaptive_depth=False`.

**Injection.** A call to `predict_action(..., enable_adaptive_depth=True,
depth_cache={"image": current_agentview_rgb, "depth_bins": b'})` marks every cell unchanged (patch
cosine similarity 1.0 ≥ 0.996, `_compute_depth_update_mask`, lines 1179–1226) and replays `b'`
token by token through `_run_depth_decode_step` (lines 4386–4397), so the prefix keys and values the
action expert receives are computed from `b'`. Batch size 1 (line 4248). Greedy depth decoding
(`argmax`, line 4357). Flow sampling is deterministic given `generator` (line 3240).

**Primary quantity, offline.** For a frame and an edit `b → b'`:

    Δ(f, b') = mean over the 10-step chunk and the 7 action dimensions of |a(f, b') − a(f, b)|,

with `a` in the checkpoint's normalized action units (`norm_tag="libero"`), same `generator` seed on
both sides. Reported absolute, and as a fraction of the ceiling C(f) defined in §5.

**Directional quantity.** `Δ_z(f, b')` = the mean over the chunk of the translational action projected
onto the agentview camera's optical axis expressed in the robot base frame. The camera pose is read
from the LIBERO suite's robosuite camera definition once and banked with the cell. If that pose cannot
be established for a suite, that suite reports Δ only and the directional clause is marked not
measurable for it, before unblinding.

**Target and background cells.** Target cells `T(f)` = the grid cells that the end-effector position
occupies in the next 10 recorded steps of the episode, projected into the agentview image with the
banked camera intrinsics and extrinsics, dilated by one cell. Background cells `B(f)` = a random set
of the same count drawn from cells at least two cells away from `T(f)`, seeded per frame. The
projection is checked visually on twenty frames before any cell runs (§9, preflight).

**Code order.** `d(c)` = the mean decoded depth of a uniform 10×10 grid of code `c` through the released
VQ-VAE decoder (`vae-final.pt`, MolmoAct v1 release, loader in
`experiments/scripts/generate_depth_annotation.py`). "Shift by +k" replaces a cell's code with the
code `k` ranks farther in `d`. The ladder `d(c)` is banked as a figure (§10) and must pass G2.

**Closed-loop quantity.** LIBERO success rate per suite over `n` episodes with `per_episode_seed`,
under each depth regime of §3, with 95% Wilson intervals.

**Pairing and summary.** Every edit is paired with its own frame's unedited action. Frames are the
bootstrap unit (2,000 resamples). Suites are reported separately and pooled with a suite-stratified
bootstrap. No number is quoted without its interval.

## 3. Design

### Offline cells (dataset frames, no simulator)

| cell | edit `b → b'` | tests |
|---|---|---|
| O-ident | `b' = b` | G0 pass-through |
| O-seed | `b' = b`, 8 generator seeds | the seed floor S(f) |
| O-ceiling | same `b`, RGB replaced by another frame of another task | the ceiling C(f) |
| O-shuffle | spatial permutation of `b` (same multiset of codes), 8 permutations | H_epi vs the rest |
| O-const | all cells set to the median-depth code | whole-prefix change without spatial structure |
| O-target-k | cells in `T(f)` shifted by k ∈ {−16, −8, −4, +4, +8, +16} ranks | H_geo dose and direction |
| O-bg-k | cells in `B(f)` shifted by the same k | the count-matched control for O-target-k |
| O-cell | every cell singly shifted by +8 and by −8 | the per-cell importance map, "depth anchors" |
| O-random-k | `|T(f)|` random cells replaced by random codes | matched-count random control |

Frames: 30 per suite × 4 suites = 120 frames, from episodes excluded from any fine-tuning of the
checkpoint (the released fine-tune trained on the full LIBERO mixture, so "held out" here means held out
of our own analysis choices: the frame list is fixed by seed before any cell and never reselected).

### Closed-loop cells (LIBERO simulator, our rollout loop around `predict_action`)

| arm | depth regime each step |
|---|---|
| C-normal | the model's own adaptive depth (`enable_adaptive_depth=True`, cache threaded) |
| C-fresh | full regeneration every step (`enable_adaptive_depth=False`) |
| C-stale | bins from step 0 replayed for the whole episode |
| C-shuffle | the model's bins, spatially permuted with a fixed permutation per episode |
| C-const | median-depth code everywhere |
| C-far | the model's bins with `T`-cells shifted +8 ranks, recomputed each step |
| C-near | the same with −8 |

`n` = 10 episodes per suite per arm in the first pass (280 rollouts), raised to 20 for any pair of arms
whose intervals overlap by less than a quarter of their width. Task and seed lists fixed before the
first rollout.

### What each extra piece adds

O-shuffle alone separates H_epi from the other two. O-target versus O-bg separates H_geo from H_gate.
O-cell gives the picture. The closed-loop arms say whether an offline effect survives the loop.

## 4. Data and substrate

- Weights: `allenai/MolmoAct2-Think-LIBERO` (5B, 21.8 GB in five safetensors shards, remote code in the
  repo: `modeling_molmoact2.py`, `processing_molmoact2.py`, `image_processing_molmoact2.py`,
  `inference.py`, `norm_stats.json`). **Not in the S3 cache; seed first.** Optional second
  checkpoint `allenai/MolmoAct2-Think` for the un-fine-tuned comparison, not in the first pass.
- Depth references: `vae-final.pt` from `allenai/MolmoAct-7B-D-0812` and `depth_anything_v2_vitb.pth`,
  both loaded by the released annotation script. Used only for G1 and G2.
- Frames: `allenai/MolmoAct2-LIBERO-Dataset` (273k frames, two cameras, 8-d state, 7-d action). Only the
  episodes on the fixed list are synced.
- Environment: the vendored LeRobot in `allenai/molmoact2` (`experiments/lerobot`, policy directory
  `molmoact2`) plus the LIBERO environment with MuJoCo EGL, built in-job on the instance. The public
  LeRobot port states it does not support Think, so the closed-loop loop is ours: per step, render,
  build the cache, call `predict_action`, execute `n_action_steps`, record frames and bins.
- Instance: `g6e.2xlarge`. The card lists 24–26 GB for inference, which fits the 48 GB L40S. Launch
  through `./infra/aws_pg/pg` (`.pgvenv` must be recreated on main first). Fresh S3 prefix per attempt.
- Seeds: frame list, background-cell draws, permutations, generator seeds and episode seeds all derive
  from one banked master seed. Logged with every cell.

## 5. Controls, each tied to a claim

- **Pass-through (G0).** O-ident must reproduce the unedited action to within 1e-4 in normalized units
  on every frame. Failure means the injection path is not the path the expert reads; the study stops
  and reports that.
- **Depth fidelity (G1).** The model's decoded bins against Depth-Anything-V2 depth on the same 120
  frames: Spearman per frame. Pass if the median exceeds the 95th percentile of the same statistic
  under spatially shuffled bins. If the model's depth is not depth, edits in "decoded metres" mean
  nothing and the directional clauses are cancelled before unblinding.
- **Code ladder (G2).** `d(c)` must be a usable order: at least 100 of the 128 codes decode to a depth
  distinct from their rank neighbours by more than the decoder's own noise (decoded twice with
  different uniform-grid placements). Otherwise the pivot: edits are defined by swapping a cell's code
  with the code of the farthest or nearest cell in the same frame, and "k ranks" clauses are
  cancelled.
- **Seed floor S(f).** Δ across 8 generator seeds at unchanged bins: the noise the flow sampler adds.
  Every effect is compared with it.
- **Ceiling C(f).** Δ when the RGB itself is swapped for another task's frame. Effects are reported as
  absolute Δ and as Δ / C(f).
- **Shuffle.** Same codes, different places: any effect it produces is not spatial.
- **Count-matched background.** Same number of cells, same shift, away from the target.
- **Random-code replacement.** Same count, arbitrary codes: distinguishes "the code changed" from
  "the depth changed".
- **Room check before freezing (spec defect §4.1 of the closeout).** Cell O-seed and O-ceiling run
  first. If the median C(f)/S(f) is below 3, the readout has no room and the study reports that
  instead of continuing.

## 6. Frozen decision rules (to be frozen on O-seed, O-ceiling, O-shuffle before any O-target cell)

Let the margin `m` be the 95th percentile of S(f)/C(f) over frames, measured in the control cells.

1. **Read at all.** The prefix is read if the median over frames of Δ_shuffle / C(f) exceeds `m` with a
   bootstrap 95% interval excluding `m`. Otherwise the offline label is H_epi.
2. **Read as a map.** Given rule 1, H_geo requires both: (a) paired difference Δ_target-k − Δ_bg-k > 0
   with a 95% interval excluding 0 at |k| = 8; (b) Spearman between k and Δ_z at target cells has a
   95% interval excluding 0 and its point estimate exceeds the 95th percentile of the same statistic
   computed on O-bg-k. If (a) holds and (b) fails, or (b) is not measurable, the label is
   "spatial, not directional". If neither holds, the label is H_gate.
3. **Survives the loop.** Closed-loop confirmation of whichever label rule 2 gave: C-shuffle and C-const
   below C-normal with non-overlapping Wilson intervals confirms rule 1; C-far and C-near differing from
   C-normal in the predicted direction on at least one suite, with intervals not overlapping, confirms
   rule 2(b). A confirmation that fails is reported as "offline only".
4. **Anchor concentration** (descriptive, not a gate): the share of total per-cell importance in
   `T(f)` against the share expected from its cell count. Reported with its interval.

No rule changes after unblinding. A rule found wrong afterwards gets a labelled exploratory addendum
and the frozen reading stays the headline.

## 7. Statistical plan

Frame-level bootstrap, 2,000 resamples, suite-stratified. Six k-levels × two cell sets are one family
for rule 2(a); Benjamini–Hochberg at 0.05 within the family, the |k| = 8 contrast pre-declared as the
primary. Closed-loop: Wilson intervals; the pre-declared primary contrasts are C-shuffle vs C-normal and
C-far vs C-normal. Effect sizes are always given as absolute Δ and as Δ/C(f), never as a fraction of a
margin.

## 8. Threats to validity

| threat | effect | mitigation |
|---|---|---|
| injected bins bypass the expert's path | every offline number meaningless | G0 |
| the model's depth is not depth | "decoded metres" undefined | G1; pivot to frame-relative edits |
| codes are not ordinal | "k ranks" undefined | G2 and its pivot |
| camera axis unknown for a suite | Δ_z not measurable there | declared before unblinding; Δ still reported |
| the released fine-tune saw every LIBERO episode | offline frames are in-distribution | stated as scope; the frame list is still fixed before any choice; closed-loop success is the out-of-sample check |
| flow-noise floor too high | no room | room check, S and C first |
| edits produce out-of-distribution prefixes | large Δ from novelty, not geometry | O-random-k and O-const bound the novelty effect; H_geo needs structure beyond them |
| the adaptive mechanism regenerates cells anyway | edited cells silently overwritten | bank `generated_token_ids` and assert equality with `b'` on every call |
| batch size 1 makes cells slow | budget | 120 frames × ~30 calls each ≈ 3,600 calls; at well under a second each this is an hour |

## 9. Runbook and blind protocol

1. **Preflight.** Seed weights. Build the environment. Load the checkpoint, run `predict_action` on one
   dataset frame with the card's arguments, and reproduce one known number: the released LeRobot
   evaluation lists MolmoAct2-LIBERO at 98.4 / 100 / 98.0 / 96.6 by suite; run C-normal on five
   episodes of LIBERO-Object and require at least 4 successes before anything else is trusted.
2. **Sample check.** Twenty frames: RGB, decoded predicted depth, decoded Depth-Anything depth,
   projected future gripper path, target and background cells, side by side. A human looks at them
   and the journal records the answer to: is the input what the spec says; is the depth grid where the
   objects are; is the target mask on the target.
3. **Gates.** G0, then O-seed, O-ceiling, O-shuffle → room check → freeze the margin `m` and tag.
4. **Contrast.** O-target-k, O-bg-k, O-random-k, O-const, O-cell. Unblind once; fill the grid.
5. **Closed loop.** C-normal and C-fresh first (the reference and the cost of adaptivity), then the
   five edited arms. Record every episode as video.
6. **Critic.** A different model reads the artifacts before any result is written.

Sessions: preflight and gates are one session; contrast one; closed loop one or two. Each ends with a
handoff file listing cells run, unrun, parked, and the next command.

## 10. Artifacts and figures (the visual record is a deliverable, not an afterthought)

Every readout banks, beside its `metrics.json`, the real input and output for at least one frame scored
in each direction: the task string, the state, the bins before and after, the generated token ids, the
action chunk before and after, and the PNGs below. Paths: `results/<cell>/samples/<frame_id>/`.

| figure | content | source cell |
|---|---|---|
| F1 depth ladder | the 128 codes ordered by decoded depth, each shown as its decoded patch; the two decodings overlaid | G2 |
| F2 fidelity | predicted decoded depth against Depth-Anything depth, one point per cell, coloured by suite; four example frames as image triplets | G1 |
| F3 anchor maps | for every sample frame: RGB with the future gripper path drawn, the 10×10 per-cell Δ heatmap overlaid at 40% alpha, and the same heatmap for shuffle and random controls; a pooled map per suite | O-cell |
| F4 edit strips | four panels per frame: RGB, decoded predicted depth, decoded edited depth, the two action chunks drawn as 3-D arrows in the base frame from the current end-effector position | O-target-k |
| F5 dose curves | Δ_z against k, target versus background versus random, one line per suite with bootstrap bands; the seed floor and the ceiling drawn as horizontal bands | O-target-k, O-bg-k |
| F6 distributions | Δ/C(f) for every offline edit type as a ridge plot, the seed floor first | all offline |
| F7 closed-loop bars | success by suite and arm with Wilson intervals; C-normal drawn as a reference line | closed loop |
| F8 rollout films | for each suite, one episode under C-normal, C-shuffle and C-far side by side, with the live decoded depth grid inset in each panel; saved as mp4 and as a short gif of the reach | closed loop |
| F9 divergence traces | for the F8 episodes, the end-effector path in the base frame under each regime, and the per-step Δ between regimes | closed loop |

Every figure carries the finding in its title, the raw counts in its caption and the generating script,
input hashes and cell id in its footer. PNG and PDF. After the critic, every figure is regenerated.
A gallery page assembled from the banked PNGs and gifs is the last artifact of the study.

## 11. Prediction grid (filled at unblinding, whatever the result)

| clause | H_geo predicts | H_gate predicts | H_epi predicts | observed |
|---|---|---|---|---|
| Δ_shuffle / C vs m | above | above | within | |
| Δ_target-8 − Δ_bg-8 | > 0 | ≈ 0 | ≈ 0 | |
| Spearman(k, Δ_z) at target | > 0, above bg | ≈ bg | ≈ 0 | |
| anchor share in T | above count share | ≈ count share | ≈ count share | |
| C-shuffle vs C-normal | lower | lower | equal | |
| C-far, C-near vs C-normal | directional shift, lower | lower, no direction | equal | |
| C-stale vs C-normal | lower on moving-object tasks | lower or equal | equal | |

Director's prior, recorded before any cell: H_gate or a weak H_geo is most likely, because the
adaptive-replay design already assumes stale depth is good enough for unchanged cells.

## 12. Compute budget and references

| item | estimate |
|---|---|
| seeding two checkpoints and the two depth references | ~45 GB to S3, one small instance-hour |
| environment build per instance | 20–30 min unless baked into an AMI |
| offline cells | ~3,600 `predict_action` calls plus decodes: about 1.5 GPU-hours |
| closed loop, first pass | 280 rollouts: 3–5 GPU-hours depending on per-step latency, measured in preflight |
| total first pass | 6–8 GPU-hours, two or three sessions |

References read for this spec: arXiv 2605.02881 (MolmoAct2, html, depth-reasoning and inference
sections); `allenai/MolmoAct2-Think-LIBERO` model card and `modeling_molmoact2.py`; the MolmoAct2
LeRobot policy documentation; `allenai/molmoact2` `experiments/README.md` and
`experiments/scripts/generate_depth_annotation.py`; `allenai/molmoact` `scripts/reconstruct_from_tokens.py`
(VQ-VAE constructor); arXiv 2607.04681 (VLA faithfulness, text chain-of-thought, abstract); arXiv
2506.19143 (thought anchors, the resampling-importance method this design borrows).

---

## 13. Amendments made before the freeze (all dated 2026-09-08, all before any measurement)

Every amendment below was written from the checkpoint's own code (`modeling_molmoact2.py`,
`configuration_molmoact2.py`, `norm_stats.json`, `inference.py`) and from the released annotation
script, read on the control plane after the seed. None was written after seeing a Δ. The original
§1–§12 text is unchanged above; where an amendment replaces a clause it says so.

**A0 — the object the spec did not name: `action_expert_depth_gate`.** The checkpoint carries a
per-layer `Linear(hidden, 1)` gate (`config.action_expert_depth_gate: true`,
`action_expert_depth_gate_per_layer: true`, `action_expert_depth_gate_init_bias: -4.0`). For every
layer it pools that layer's VALUE states over the NON-depth positions, applies the head, takes a
sigmoid, and multiplies the KEY and VALUE states at every depth-token position by it before the action
expert cross-attends (`MolmoAct2Model._depth_gate_from_condition`,
`_apply_depth_gate_to_layer_kv_states`, applied inside `generate_actions_from_inputs`). Two consequences
this study now uses: the gate's trained bias is a weights-only readout of how much of the depth prefix
reaches the expert at all (sigmoid(−4.0) = 0.018 at initialization), and forcing the gate to 0 is a
matched ablation of the depth channel.

**A1 — a matched ceiling, and two room checks.** The spec's ceiling C(f) swaps the RGB, which changes
every input at once; it would clear the "median C/S ≥ 3" room check even if the depth prefix were
entirely mute, so it cannot license a depth measurement on its own. Added: C_depth(f) = Δ with the depth
gate forced to 0 (cell O-gate0), the largest change any depth edit could produce by removing the channel
rather than perturbing it, plus O-gate1 (gate forced to 1) for the un-gated prefix. The room check is run
on both: **G4a** on the spec's C(f), **G4b** on C_depth(f). Both have three branches — pass (interval
low ≥ 3), reduced (straddling), fail (interval high < 1). A G4b failure is a RESULT, not a broken
instrument: if removing the prefix entirely moves the action less than reseeding the flow sampler does,
no edit of it can matter, and H_epi is established by the strongest available measurement.

Stated precisely, because the mechanism matters: the gate multiplies the depth positions' KEYS and
VALUES, so gate = 0 leaves those positions in the sequence with zero value and zero key. They still take
softmax mass in the expert's cross-attention, so C_depth(f) is "the depth positions carry nothing"
rather than "the depth positions are absent", and it includes the dilution that zeroing them causes.
That makes it an upper bound on what any edit of the depth VALUES could do, which is exactly what a
ceiling has to be; and because every offline edit keeps the same 102 depth positions, the dilution term
is identical in every edited cell and cancels in every Δ comparison between them. The frozen
rules of §6 still normalize by the spec's C(f); every ratio is additionally reported against C_depth(f).

**A2 — the primary Δ is on the pre-clip normalized chunk, six dimensions.** `predict_action` returns
`_FeatureNormalizer.unnormalize(actions)`, which CLIPS to [-1, 1] before the affine q01/q99 map, and for
`norm_tag="libero"` the action mask is `[T,T,T,T,T,T,False]` with `normalize_gripper: false`, so
dimension 6 is passed through as a clipped raw value that sits at ±1. A mean absolute Δ over seven
robot-scale dimensions therefore mixes a saturating binary flip with six smooth coordinates and is blind
to any effect that lives outside the clip. Primary: `delta_norm_cont` = mean |Δ| over the 10 chunk steps
and dimensions 0..5 of the normalized chunk captured before that clip. Secondary, reported beside it
everywhere: `delta_robot_all` (mean over 10 × 7, robot units, what the simulator executes) and
`grip_flip` (the fraction of chunk steps whose gripper sign changes).

**A3 — Δ_z is computed in robot units.** The three normalized translation dimensions have different
scales (q99−q01 = 1.53 / 1.64 / 1.81), so projecting them onto a geometric axis is not a projection. The
robot-scale translation dimensions share one unit (±0.9375), so Δ_z uses them. Units are stated on both
sides of every comparison.

**A4 — the direction of "farther" is measured, not assumed (new gate G1B).** The VQ-VAE was fitted on
per-frame min-max normalized Depth-Anything output, so its decoded scale is a relative disparity whose
sign is a fact about the instrument. G1B measures it: on simulator frames, where the depth buffer gives
metres, the rank correlation between the model's decoded per-cell depth and metric ground truth. It runs
in the preflight, BEFORE any directional number exists. The registered convention is that decoded depth
is a disparity (higher = nearer), so the directional predictor is −(realized change in decoded depth); if
G1B contradicts it, the predictor's sign flips and the flip is a stamped instrument correction with its
artifact, not a re-analysis. The predictor is the REALIZED change in decoded depth, not the requested k,
because the ladder clamps at both ends (repo rule: audit realized effects).

**A5 — the reference for every Δ is the identity replay, not the natural call.** `a_ref(f)` = the action
from replaying the model's own grid through the injection path, so an edit and its reference travel the
identical code path and differ only in the bins. The natural (`enable_adaptive_depth=False`) call defines
`b_f` and is what G0 compares against: G0 = max |a_ref − a_nat| ≤ 1e-4 in normalized units on every
frame. Without this split the forced `<depth_start>`, the single-forward replay of the grid and the
static cache would sit inside every Δ.

**A6 — O-cell runs on a pre-declared subset.** "Every cell singly shifted by +8 and by −8" on 120 frames
is 24,000 `predict_action` calls, against the §12 budget of 3,600. O-cell runs on the first 5 frames per
suite in the frozen list order (4,000 calls), reduced to 2 per suite if the preflight's median injection
latency exceeds 0.6 s. The number is fixed by the preflight's latency measurement, before any contrast
number exists.

**A7 — the camera and the image orientation are measured (new gate G3).** The target cells depend on a
projection, and MuJoCo renders bottom-up while LIBERO harnesses conventionally flip; a wrong vertical
convention would mirror the whole grid with every number still looking plausible. G3 projects the
end-effector with the banked camera matrix and compares the projected depth with the rendered depth
buffer at that pixel, under both orientations and once more with the extrinsic rotation transposed. Pass
requires the chosen orientation within 3 cm AND the transposed-camera control outside it; the verdict
also requires that exactly one orientation passes. A second probe renders every init state of a task and
matches it against the dataset episodes' own first frames, which is what licenses using the banked camera
on the offline frames at all.

**A8 — instrument checks banked with every cell.** Per frame: the identity call is repeated at the end of
the frame's block and must agree with the first (`repeat_ident`); the number of tokens the model emits
after the grid before `<depth_end>` is recorded on every call and any call whose tail differs from its
reference's is flagged (an edited prefix that emits extra tokens changes the prefix LENGTH, which is not
a depth edit); `Actor.inject` asserts the returned `depth_bins` equal the requested grid and raises
otherwise. Per session: CUDA-graph replay against the eager flow loop at the same seed, and the recording
wrapper on `unnormalize_action` checked for exact invertibility.

**A9 — the decision refuses a label without G0, and stamps a contradiction.** `decide` reads its gates:
G0 not passing returns no label. If rule 1 reads the prefix as read while G4b says removing it entirely
stays inside the seed floor, the decision carries `depth_ceiling_contradiction` — possible without a
fault, since an edited grid is out of distribution in a way an absent one is not, but never left silent.

**A10 — the two tests the frozen rules read, calibrated on data with a known answer.** Measured on the
control plane on 2026-09-08, before any GPU number existed, on synthetic data shaped like the real design
(120 frames in four suites, six k-levels per frame, Δ-like right-skewed positive values):

| interval / test | null trials | rejected / covered | nominal |
|---|---|---|---|
| paired difference of medians, frame-level suite-stratified percentile bootstrap | 200 | covers the true 0 in 187 (93.5 %) | 95 % |
| paired difference, planted +0.01 (one seed-floor unit) | 200 | interval excludes 0 in 200 (100 %) | — |
| pooled Spearman, frame-level percentile bootstrap | 500 | excludes 0 in 32 (6.4 % [4.6, 8.9]) | 5 % |
| pooled Spearman, within-frame permutation null | 500 | p < 0.05 in 29 (5.8 % [4.1, 8.2]) | 5 % |

**Correction, same day.** A first pass at 100 trials put the Spearman bootstrap at 9 % and this amendment
originally said the bootstrap was anti-conservative and had to be replaced. Five hundred trials do not
support that: 6.4 % [4.6, 8.9] against 5.8 % [4.1, 8.2], two intervals that overlap each other and both
contain 5 %. The 9 % was Monte Carlo noise on 100 trials (its own interval was [4.8, 16.2]). The claim is
withdrawn; the check is `studies/depthanchor/checks/interval_calibration.py`, which runs 500 trials.

What stands, and why: rule 2b DECIDES on the within-frame permutation p-value
(`core.spearman_within_frame_permutation`, 2,000 permutations, the predictor permuted inside each frame)
because it is exact under the clustered null by construction, and reports the bootstrap interval as the
effect size. Rule 2a requires both an interval clearing 0 and Benjamini-Hochberg rejection inside the
six-level family of §7, which is a tightening of §7's own plan rather than a correction of anything. The
paired interval's 93.5 % coverage is stated so that a marginal rule-2a interval is read as marginal.

**A11 — rule 1 reads three whole-prefix cells, not the shuffle alone.** §6 rule 1 decides "is the prefix
read at all" from O-shuffle. But a spatial permutation preserves the MULTISET of codes, so an action
expert that reads the prefix as a bag — no position sensitivity at all — would move by nothing under the
shuffle while reading the prefix perfectly well, and the rule as written would return H_epi, which is
exactly false. Two other cells change the prefix with no spatial structure: O-const (every cell at the
median-depth code) and O-gate0 (the depth gate forced to 0, the prefix carrying nothing).

Amended rule 1: **read at all** = any of {O-shuffle, O-const, O-gate0} has a median Δ/C(f) whose
bootstrap interval clears the frozen margin `m`; **read positionally** = O-shuffle clears it, and only
that licenses asking whether the prefix is a map. If the prefix is read but not positionally, the label
is H_gate directly — "the prefix matters as a whole but not as a map" is §1's own definition of H_gate —
and rule 2's clauses are still computed and reported but cannot promote the label. The spec's
shuffle-only reading is reported beside the amended one as `spec_shuffle_only_read`, so a reader can see
both. `core._selftest` covers the new branch with a population where the shuffle stays inside the margin
and the constant grid clears it.

**A12 — the §8 pivot is implemented and runs unconditionally.** §8 says that if G2 fails, "edits are
defined by swapping a cell's code with the code of the farthest or nearest cell in the same frame, and
'k ranks' clauses are cancelled". That pivot now exists (`core.edit_swap_extreme`) and runs in the
contrast session **whichever way G2 lands** — four extra calls per frame — for two reasons: it needs no
ordinal structure beyond "which of these 100 codes decodes deepest", and it injects only codes the model
itself produced for this image, so it is the least out-of-distribution edit in the design. Which contrast
is PRIMARY is decided by G2 and by nothing else: with G2 passing, the ±8-rank shift; with G2 failing, the
extreme swap, and the k-ladder contrasts are computed, reported and marked CANCELLED as clauses.
`core._selftest` covers all three: pivot decides H_geo, pivot flat gives H_gate, pivot missing gives no
label.

**A13 — the frame list is drawn with an oversample, and off-image frames are skipped and counted.** A
frame whose future end-effector path projects OUTSIDE the agentview image has no target cells and cannot
answer the question; the first real pack found one (`libero_10:e249:f210`) and raised. `select_frames`
now draws twice the quota per suite in the same seeded order and `attach_cells` keeps the first 30 per
suite whose path is in view, so the list is still a function of the master seed alone and every skip is
banked with its reason and its projected pixel. This is a selection on the data — frames where the
gripper is visible — and it is exactly the population the question is about; the control cells run on the
same selected frames, so nothing is compared across different populations.

**A14 — what licenses the camera on the offline frames is measured on those frames.** The plan was to
match each selected episode's own first frame against every rendered init state of its task. That does
not work: **the released episodes do not start from LIBERO's shipped init states** (best correlation 0.09
over 6 episodes × 50 init states, `results/depthanchor/preflight/8/out/dataset_agreement.json`), so the
probe answers a question about provenance rather than about the camera. It is still run and banked as
that finding.

The check that replaces it needs no simulator and no vision model, and tests the thing the target cells
actually depend on: between consecutive dataset frames the thing that moves is the arm, so the centroid of
`|image(t+1) − image(t)|` is where the arm is, and the projected end-effector should be near it. Both
vertical conventions are computed; the wrong one mirrors the projection and must be worse. `render_flip`
is decided by that comparison, the preflight blocks unless it is decisive (the two conventions separated
by more than half a cell and the winner within three cells of the motion centroid), and the median
distance in cells is banked as the projection's accuracy ON THE DATA THE OFFLINE CELLS USE.

**A15 — the dataset's images are the HORIZONTAL mirror of the projection, and that had to be measured.**
The check of A14 refused twice, and the second refusal was informative rather than fatal. Measured on
144 moving-gripper frames of `file-000` (`studies/depthanchor/checks/` local validation, reproduced
in-job):

| variant | median percentile of the motion at the projected pixel |
|---|---|
| identity | 0.357 |
| vertical mirror | 0.323 |
| **horizontal mirror** | **0.910** |
| 180° | 0.805 |

and, directly: correlation between the projected column and the moving arm's column is **−0.875** as
projected and **+0.875** mirrored, with median |u + cx − 255| = 21 px against |u − cx| = 84 px; the
vertical correlation is **+0.767** as projected, i.e. no vertical mirror. So in a DATASET image a world
point at projected `(u, v)` appears at `(255 − u, v)`, and the target cells are indexed accordingly.

Two consequences. The first version of this check compared the projected pixel with the CENTROID of the
motion and read 82 px as a failure; that was the centroid being a biased estimator — between two frames
the whole arm sweeps, so its motion centroid sits along the link, not at the gripper. The statistic is now
a percentile against 200 random windows in the same frame, with ties at half weight, because the images
are PNG and most pixels are exactly equal (a strict comparison scored every static window 0 and read every
projection as a miss).

The second: gate G3 ties the projection to the SIMULATOR's buffers and had only ever tested the vertical
pair, so it now tests all four indexings too. The transform that makes a rendered image look like a
dataset image — which is what the closed loop must feed the model — is the difference between the two
measurements, and the five-episode known number is its arbiter: the derived transform is tried first and
the alternative second, both banked, because a policy given a mirrored world does not reach for anything
and the success rate says so unambiguously.

**A16 — rule 2b passes on magnitude, so the SIGN is stamped; rule 3 reads both shift arms in the
predicted direction.** Two readings of §6 that the code and the text did not agree on, both found before
any contrast cell ran and both resolved toward the text.

Rule 2b as written compares the target Spearman's "point estimate" with "the 95th percentile of the same
statistic computed on O-bg-k", and that background null is a percentile of |rho| over the background
replicates. A magnitude against a magnitude admits a reversed sign: a strong NEGATIVE correlation — asking
the model to see the target cells as farther and watching the commanded translation come nearer — clears
the clause. That is still the prefix being read as a map, so the label stands as the frozen rule assigns
it; but it contradicts the registered predictor of A4, so `directional_sign_as_predicted` is banked on
every decision and a reversal is written into the decision's own notes rather than disappearing into an
absolute value. The self-test now has a reversed-sign case that must produce the note while keeping the
label.

Rule 3 says "C-far and C-near differing from C-normal **in the predicted direction** on at least one
suite, with intervals not overlapping". The implementation read it as *either* arm differing in *either*
direction, which is a strictly easier bar than the pre-registration, and a shift arm that BEATS C-normal
would have counted as confirmation of a geometric read. On a success rate the predicted direction for both
shift arms is below C-normal — a map told the wrong distance makes the arm reach short or long either way
— so confirmation now needs both arms separated below, per suite, with the looser reading reported beside
it as `either_shift_arm_separated_either_direction`. This is a correction of the code toward the frozen
rule, not a change of the rule.

**A17 — every session runs the eager loop; the CUDA graph is measured and then not used.** The card's
loading recipe mentions CUDA graphs, and §12's budget was written with them. `results/depthanchor/
preflight/11` measured both paths on the same three frames and the same bins:

| path | median seconds per injected call | output against the other path |
|---|---|---|
| `enable_cuda_graph=True` | 0.485 | — |
| `enable_cuda_graph=False` | 0.898 | max \|Δa_norm\| = **0.0**, i.e. bit-identical |

and then, two minutes later, the first graph-enabled call of stage `g0` — the same frame, the same bins
the graph path had just run correctly — raised `torch.AcceleratorError: CUDA error: an illegal memory
access was encountered` inside the released `predict_action`. The latency stage had built five Actors over
one resident model with the graph on and off alternately, and the released depth-decode graph cache does
not survive that. A CUDA context does not recover from an illegal access, so the failure costs whatever
session it lands in — a 2,640-call gate session or a 4,000-call contrast session.

The graph is a performance path whose output this study has measured to be identical, so the resolution
costs nothing scientific: `chosen_cuda_graph` is false, every Actor in every stage and every session is
built with `enable_cuda_graph=False`, and the graph comparison itself is behind `--graph-check`, off by
default, because performing the comparison is what created the hazard. The consequences are recorded
rather than absorbed: an injected call costs 0.898 s instead of 0.485 s, `per_cell_frames_per_suite` is
what the frozen rule of A6 gives at that speed (2 rather than 5, so the per-cell map covers 8 frames), and
each session's budget is 1.6× its projected calls at 0.898 s.

**A18 — which way is up in a dataset image gets its own stage, its own instrument, and the policy as its
arbiter.** Three probes disagreed about one bit, and `preflight/12` is what exposed it:

| probe | what it compares | its answer for the vertical bit |
|---|---|---|
| row profile (A14's fallback) | a dataset image's mean row profile against a rendered one | dataset = **vertical mirror** of the raw buffer (+0.662 mirrored, −0.469 raw) |
| motion percentile (A15) | the projected end-effector against where the dataset image changes | **no** vertical mirror (horizontal 0.925 against 180° 0.68) |
| the model's own depth grid (`polarity`) | decoded grid against DepthAnything-2, on each image source | our transformed render is read **upside down** |

The third is the new evidence and the sharpest. On dataset frames the checkpoint's decoded grid agrees
with DepthAnything-2 at **+0.966** (G1). On the rendered frames we built for it — `render_flip` false,
`render_hflip` true — the same two quantities correlate **−0.805**, while DepthAnything-2 on that same
image is right about the metric truth (**−0.968**, a disparity). DepthAnything-2 is orientation-robust; a
depth head trained on upright frames is not. A grid that inverts is a grid computed on an image the model
believes is the other way up, and the closed-loop known number under that transform scored **1/5** on
LIBERO-Object against the card's 100.0.

Two things follow, and both are measurements rather than a choice between probes.

*The vertical bit is measured from depth.* A tabletop scene's depth is monotone in the image row, so the
SIGN of (depth, row) says which end of the image is the near edge of the table — in each image source
separately, with no scene match required and no assumption about how a vision model handles flips. The
`vertical` stage takes DepthAnything-2's disparity and the model's own decoded grid per cell on dataset
frames, and the metric depth buffer per cell on raw renders, and compares the signs; `render_flip` is
whether they differ, `dataset_v_flip` follows by XOR with `depth_v_flip`. Its controls: the dataset's two
references must agree with each other, the render's metric buffer must agree with DepthAnything-2 on the
render, and both correlations must exceed 0.3 in magnitude — otherwise the stage refuses and the preflight
blocks. The horizontal bit stays with the motion check, which separates it by 0.925/0.68 against 0.43/0.38.

*The policy arbitrates.* `--loop-transform-sweep` runs the five known-number episodes under all four
(vertical, horizontal) transforms and banks the table. Whichever clears four successes is written back into
the banked orientation with the reason. A wrong transform is not a small effect there: the arm reaches for
nothing.

The pack is rebuilt after this stage, because the target cells are indexed in dataset images and a
vertically mirrored index would aim every offline contrast at the wrong cells. No gate or contrast session
ran before it: `preflight/12` was ready for the offline sessions and none was launched.

**A19 — the depth-grid alignment gate keeps the clause with resolution and reports the one without.** The
check A18 added compares |rho| of DepthAnything-2 on the model's own image against the metric grid, and
against that grid's two mirrors; it exists so that a mis-registered depth grid cannot supply the
directional sign. Measured on both orientations:

| run | orientation | aligned | vertical mirror | horizontal mirror |
|---|---|---|---|---|
| `preflight/12` | vflip F, hflip T (**wrong**) | 0.9681 | 0.7524 | 0.9465 |
| `preflight/13` | vflip T, hflip T (**right**) | 0.9948 | 0.8668 | 0.9782 |

The vertical clause discriminates: a mirrored grid loses 0.13–0.22 of rank correlation, in both
orientations. The horizontal clause does not: it loses 0.017–0.022, either side of the 0.02 threshold, so
in `/12` it passed by 0.002 and in `/13` it failed by 0.003 — the same nuisance margin twice. Depth in a
tabletop scene is monotone in the image row, not the column, so this instrument has no resolution on the
horizontal axis, and a clause that cannot fire for a reason must not be allowed to block for a reason it
cannot see. The gate now reads the vertical margin; both margins are banked.

The horizontal bit is settled by the two instruments that do have resolution on it: the motion percentile
on the dataset's own frames (u=True scores 0.925 and 0.68 against u=False 0.43 and 0.38) and the
five-episode known number (5/5 at hflip=True against 0/5 at hflip=False, §13 A18's sweep).

**A20 — under the §8 pivot the directional clause reads the pivot's edits, not the ladder's.** G2 failed
on this checkpoint: only 10 of 128 codes are separated from their ladder neighbours by more than the
decoder's own placement noise (`preflight/13`, `stages.refs`). §8 says what that does to rule 2a — the
within-frame extreme swap becomes the spatial contrast — and says nothing about rule 2b, which is written
on the k-ladder. Left alone, the directional clause would have correlated Δ_z against realized shifts from
a ladder whose ranks are undefined, most of them near zero by the very measurement that failed G2: a
predictor with no range, i.e. a clause that cannot fire.

A2/A3 already amended rule 2b's predictor from `k` to the REALIZED decoded-depth shift, and every aimed
edit has one, the pivot's included. So the directional clause reads the same manipulation the spatial
clause reads: the k-ladder when G2 passes, the pivot swap when it fails. All three readings — k-ladder,
pivot swap, and the two pooled — are computed and banked on every run, with each family's predictor range
and its non-zero fraction beside it, so a reader can see whether the deciding family had any range at all.
The gate's verdict picks which one decides; nothing about that choice depends on a number this study has
not yet measured.

The offline gate now runs the failing branch too: a fifth planted case with G2 failing must recover the
planted H_geo through the pivot, and asserts that the primary contrast is the swap and the deciding
directional family is the swap. A live branch with no offline coverage is a branch that has never run.

## 14. Exploratory addenda, after the freeze

§6 permits a dated exploratory addendum and requires that the frozen rules still decide the headline.
Anything in this section ran AFTER the label was assigned, is labelled EXPLORATORY in its own artifact, and
cannot change that label.

**E1 — the same edits with the depth gate forced wide open** (`results/depthanchor/ungated/1`, launched
2026-09-09 10:19Z). The frozen result is that no whole-prefix change to the depth grid clears the seed-floor
margin. The strongest objection to it is that the checkpoint's `action_expert_depth_gate` multiplies the keys
and values at every depth position by a per-layer sigmoid that training left at its initialization — median
**0.01799** over 36 layers against sigmoid(−4.0) = 0.017986 — so "the prefix is not read" might be a fact
about the gate rather than about the prefix.

E1 forces that gate to **1.0** for every call in the session — the edits, the identity reference and the seed
floor alike, so the readout is self-contained at that gate — and re-runs the cells rules 1 and 2 read, with
its own margin, its own two ceilings and its own floor. The gate is about 55× wider than the trained one. It
also verifies that every scored call really ran at the forced gate instead of assuming the override held.

Registered before the numbers exist, because an exploratory cell with no stated reading is a fishing trip:

- if the shuffle clears its own margin at gate 1, then the geometry is in the prefix and the frozen H_epi is
  a statement about the gate. The headline stays H_epi — that is what the frozen rules read on the
  checkpoint as released — and the addendum says the channel is closed rather than empty;
- if the shuffle still does not clear it, the prefix carries nothing the expert could use even at full
  weight, which is a stronger claim than the frozen one;
- an effect exactly linear in the gate would multiply the trained-gate shuffle ratio 0.000868 by ~55 to
  ~0.048, which is still below the trained-gate margin of 0.110. So even the linear extrapolation does not
  reach the bar, and that arithmetic is stated here, before the measurement, so it cannot be produced
  afterwards to fit whatever comes back.
