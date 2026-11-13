# The instruments, and what each one is against

Outcome-independent: this describes the apparatus and its checks. The result is in `RESULTS.md`, written
after the adversarial audit. Every number here is either a code fact or a measurement banked before any
contrast cell ran.

## What is being manipulated

`MolmoAct2-Think-LIBERO` generates 100 depth tokens — a 10×10 grid, one of 128 learned codes per cell —
between `<depth_start>` and `<depth_end>`, and the action expert then integrates a flow-matching field
conditioned on the VLM's keys and values for the prompt **plus that depth prefix**. The study edits the
grid and reads the action.

The edit goes through the checkpoint's OWN released path, not a hook: `predict_action(...,
enable_adaptive_depth=True, depth_cache={"image": <the current agentview>, "depth_bins": b'})`. With the
cached image identical to the current one, `_compute_depth_update_mask` finds every 32×32 patch at cosine
similarity 1.0 (threshold 0.996), `_build_depth_update_spans` yields the single span `(0, 100, False)`,
and `_generate_depth_prefix` replays `b'` token by token through `_run_depth_decode_step`. So the keys and
values the action expert reads are computed from the injected grid. `Actor.inject` asserts the returned
`depth_bins` equal the requested grid and raises otherwise — a regenerated cell would make the Δ
uninterpretable, and it must not be scored.

## The object the spec did not know about

`config.json` declares `action_expert_depth_gate: true`, `action_expert_depth_gate_per_layer: true`,
`action_expert_depth_gate_init_bias: -4.0`. For each of the 36 layers a `Linear(hidden, 1)` pools that
layer's VALUE states over the non-depth positions, applies a sigmoid, and multiplies the KEYS and VALUES
at every depth-token position by it before the action expert cross-attends
(`_depth_gate_from_condition` → `_apply_depth_gate_to_layer_kv_states`, inside
`generate_actions_from_inputs`). sigmoid(−4.0) = 0.018 at initialization.

That gives two things the spec's design did not have: a weights-only readout of how much of the depth
prefix reaches the expert at all, and a **matched ablation** — forcing the gate to 0 leaves the prompt,
the images and the token positions untouched and makes the depth positions carry nothing. It is the limit
of the checkpoint's own gate, not a deletion: the positions still take softmax mass, so the ceiling it
defines is "the depth positions carry nothing" and includes that dilution. Every offline edit keeps the
same 102 depth positions, so the dilution is identical across edited cells and cancels between them.

## Units, stated once

| name | what it is | where it is used |
|---|---|---|
| `a_norm` | the flow solver's output, captured BEFORE the released code clips it to [−1, 1] | the PRIMARY Δ, on dimensions 0–5 |
| `a_robot` | what the simulator executes: clip, then the affine q01/q99 map | the secondary Δ (7 dims) and Δ_z |
| `delta_norm_cont` | mean \|Δ\| over 10 chunk steps × 6 continuous dimensions, normalized units | every rule that reads a magnitude |
| `grip_flip` | fraction of chunk steps whose gripper sign changes | reported beside every Δ |
| `delta_z` | chunk-mean change in translation on the camera's viewing axis, robot units, + = farther | rule 2b |

Dimension 6 is not normalized for `norm_tag="libero"` (`normalize_gripper: false`) and sits at ±1, so a
mean over seven robot-scale dimensions would mix a saturating flip with six smooth coordinates. The three
normalized translation dimensions have different scales (q99−q01 = 1.53 / 1.64 / 1.81), so a geometric
projection may only use the robot-scale ones.

## The gates, and the input that makes each fail

| gate | what it decides | the registered failing input |
|---|---|---|
| G0 | replaying the model's own grid reproduces the natural call to 1e-4 | a path that is not the expert's would move the action; the study stops if it does |
| G1 | the decoded grid is depth: per-frame Spearman against the pipeline that WROTE the training targets | the same statistic under spatially shuffled bins, as the 95th-percentile bar |
| G2 | the 128 codes are a usable order | the decoder's own placement noise, as the separation bar; failure triggers the §8 pivot |
| G3 | the projection is the camera's | the same check with the extrinsic rotation transposed: 1,232 px against 0.45 px |
| G4a / G4b | the readout has room above the flow sampler's own noise | three branches each; `fail` on G4b is a result, not a broken instrument |

## The conventions that were measured rather than assumed

Four separate sign/orientation questions, each with one right answer and no error message. Every number
below is from `results/depthanchor/preflight/11/out/orientation.json` and its `motion_check`.

1. `opengl` — does the banked extrinsic want the camera's z axis pointing into the scene or out of it?
   **Measured** against robosuite's own projection of the same point: `opencv` **0.45 px**, `opengl`
   5.62 px, transposed camera **1,232 px**. One convention passes, which is what G3 requires.
2. `depth_v_flip` — which row of the rendered depth buffer does a projected point index? **Measured**
   against the rendered depth: raw **0.114 m**, vertically mirrored **0.424 m**.
3. `depth_u_flip` — the same question for columns, and the one thin measurement in the study: raw
   **0.1138 m** against horizontally mirrored **0.1199 m**, a 5 % margin, because the rendered scene is
   nearly symmetric about the camera axis. `render_hflip` is derived from it, so the five-episode known
   number is its arbiter (SPEC §13 A15): `--render-hflip on|off` re-runs those episodes with the
   alternative and writes the winner back into the banked orientation.
4. `dataset_u_flip` / `dataset_v_flip` — where does a projected world point land in a DATASET image, which
   is what the model was trained on and what the target cells are indexed by? **Measured** on 213 frames
   of the frozen pack by the motion percentile against 200 random windows in the same frame: identity
   0.4275, vertical mirror 0.3775, **horizontal mirror 0.925**, 180° 0.68. Decisive by margin 0.245, and
   the preflight blocks if it is not.

The transform the closed loop feeds the model is the difference between 2–3 and 4: `render_vflip` false,
`render_hflip` true. An earlier, weaker probe — the mean row profile of dataset frames against rendered
init states — said the dataset was the VERTICAL mirror instead (+0.662 mirrored against −0.469 raw). It is
superseded and contradicted: it scored 0.085 at best, while the motion check measures the world-to-pixel
map inside the dataset's own images. It is still banked, in `dataset_agreement`.

**Corrected 2026-09-09 (POSTCHECK P5a).** The reason first recorded for that 0.085 — "the released episodes
do not start from LIBERO's shipped init states" — is wrong. They do. That probe compared two of the four
orientations; over all four, the 180° rotation is the argmax in 20 of 20 episodes at 0.864. The probe's own
verdict here is unaffected: it was superseded by the motion check either way.

## The path every call runs on

`enable_cuda_graph=False`, everywhere, and that is a measurement (SPEC §13 A17): the graph is
**bit-identical** to the eager loop (max |Δa_norm| = 0.0) and 1.85× faster (0.485 s against 0.898 s per
injected call), and measuring it left the next graph-enabled call raising `CUDA error: an illegal memory
access was encountered`. A CUDA context does not recover from that, so no session runs on the graph.
Two identical eager calls agree to 0.0; changing the sampler seed moves the action by 0.052, which is the
seed floor having room above the repeat.

## What went wrong with the released data, and how it is handled

`allenai/MolmoAct2-LIBERO-Dataset`'s `meta/episodes` does not locate rows. Measured against the files:
`dataset_from_index` and `length` are correct for every episode that shipped; `data/file_index` is wrong
for **372 of 1,693** episodes and runs 0–378 for 378 files; and three episodes it lists are absent (the
files hold 1,690 episodes / 273,083 rows against `info.json`'s 1,693 / 273,465). Row locations therefore
come from `infra/pg/depthanchor_rowindex.json`, scanned from the data files' own columns, with its
invariants re-checked on load. Claim D-14.

## The injection invariant, checked token by token in the banked samples

Not inferred from the code: read out of `contrast/1/out/samples.json` and `samples_extremes.json`. Every
call's generated prefix is **102 tokens** — `153983` (`<depth_start>`), then exactly **100** tokens in the
depth-code range `[153985, 154113)`, then `153984` (`<depth_end>`). On the natural/identity sample the 100
codes equal the returned `depth_bins` element for element, and the identity replay's robot-scale action
matches the natural call's to **1.19e-07**. On all ten banked extremes — the highest and lowest scoring
frame of `target`, `bg`, `random`, `target_swap` and `bg_swap` — the codes in the returned prefix equal the
**edited** grid element for element, the prefix is still 102 tokens, and re-running the rebuilt edit
reproduces the record's Δ to every printed digit (3 to 15 cells changed, Δ from 3.45e-05 to 5.54e-04).

That is what makes the Δ column mean what its name says: the keys and values the action expert read were
computed from the grid the study asked for, and nothing else about the call changed.

## The closed-loop arms, verified at runtime rather than by their names

`loop/spatial/1/out/films.npz` banks the grid every arm actually injected, step by step, for task 0. Read
back:

- **C-const** injects a uniform grid of code **60** — the ladder's median code — at every step, 1 unique
  code per grid;
- **C-shuffle** differs from C-normal on **93 of 100** cells at the first step;
- **C-far** injects a grid of 15 unique codes with the aimed cells carrying the frame's own farthest code
  (the §8 pivot's edit, which is what runs because G2 failed);
- C-normal, C-fresh, C-stale and C-near all carry 15 unique codes per grid, the same as the model's own.

C-const's film has one call per step and the others two, which is the arms' own cost structure
(`needs_model_bins`). So the arms are not named after edits they did not make.

## Why G1's null bar is 0.55 and not 0

G1 asks whether the model's decoded grid is depth, against the 95th percentile of the SAME statistic on
spatially shuffled bins. That bar came out **0.547** (`preflight/14`, `fidelity_rows.json`), and a random
permutation of 100 cells ought to correlate with nothing. Two measured facts explain it, and both matter
for reading every later number:

- **The grids are heavily tied.** Each frame's 100 cells use only **13–17 distinct codes** of the 128
  (`g0_rows.json` `unique_codes`, 20 frames). A rank correlation over a few tied levels has a much wider
  null than one over 100 distinct values.
- **The decoder carries a spatial prior.** `cell_depths` decodes the whole 10×10 grid through the released
  VQ-VAE, which is convolutional and was fitted on natural depth maps, so a cell's decoded value is not a
  pure function of that cell's code. The study measures the size of that contribution directly: `d_primary`
  (a uniform grid of one code) against `d_local` (that code alone in a grid of the median code) differ by a
  median of **0.0317**, and that placement noise is exactly what failed G2 — only **10 of 128** codes are
  separated from their ladder neighbours by more than it.

So the shuffled bar is not a formality; it absorbs both effects, and the model's own grid clears it by
0.966 against 0.547 with a per-frame minimum of 0.919. The shuffled distribution is centred well above zero
(median 0.271, range −0.143 to 0.647), which is the prior showing itself.

A third fact from the same frames: the model's grid agrees with the RELEASED annotation pipeline's own bins
on a median of **39 %** of cells (range 14–60 %), while the pipeline's bins score 0.993 against
DepthAnything-2 and the model's score 0.966. The checkpoint predicts a depth map with nearly the same
ordering as its training target while choosing a different code in most cells.

## The statistics, calibrated

`studies/depthanchor/checks/interval_calibration.py`, on synthetic data shaped like the design:

| test | null trials | rate | nominal |
|---|---|---|---|
| paired median difference, suite-stratified percentile bootstrap | 200 | covers the truth 93.5 % | 95 % |
| the same, with a planted +0.01 | 200 | detects it 100 % | — |
| pooled Spearman, frame-level bootstrap | 500 | 6.4 % [4.6, 8.9] | 5 % |
| pooled Spearman, within-frame permutation | 500 | 5.8 % [4.1, 8.2] | 5 % |

Rule 2b decides on the permutation test because it is exact under the clustered null by construction; the
two are not distinguishable at this sample size, and an earlier claim that the bootstrap was
anti-conservative (from 100 trials) is withdrawn in SPEC §13 A10.

## The offline gate

`python -m infra.aws_pg.jobs.depthanchor_dryrun` runs the whole pipeline minus the model forward: the
core self-test (every gate branch, every label, every edit property), the frame pack end to end on a
synthetic LeRobot-v3 dataset with a corrupted row location that must raise, the nine cells and the frozen
rules against three planted physics that must come out H_epi / H_gate / H_geo, the same with G2 failing —
which is the branch the real checkpoint takes, where the §8 pivot supplies both the spatial and the
directional clause — the same with 15 % of edits
refused by the model, the reconstructed-edit check (a rebuilt edit reproduces its record's Δ to 0.0), the
closed-loop confirmation rules, and all nine figures.
