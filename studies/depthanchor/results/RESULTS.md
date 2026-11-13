# DEPTHANCHOR results

**Bottom line: H_epi.** Every number below is read from the `metrics.json` named in its row; none is recomputed here. Sessions: `results/depthanchor/preflight/14` (preflight), `results/depthanchor/gates/1` (gates), `results/depthanchor/contrast/1` (contrast), `results/depthanchor/loop/spatial/1`, `results/depthanchor/loop/object/1`, `results/depthanchor/loop/goal/2`, `results/depthanchor/loop/10/2`.

## Gates

| gate | what it decides | value | floor | ceiling | verdict |
|---|---|---|---|---|---|
| G0 | the injection path is the path the expert reads | 1.192e-07 | 0 | 0.0001 | **pass** |
| G1 | the model's depth grid is depth | 0.9661 | 0 | 0.5474 | **pass** |
| G2 | the 128 codes are an order | 10 | 100 | 128 | **fail** |
| G3 | the projection lands where the depth buffer says | 0.4499 | 0 | 1 | **pass** |
| G4a | room above the sampler noise, RGB ceiling | 24.09 | 1 | 3 | **pass** |
| G4b | room above the sampler noise, depth-ablation ceiling | 1.665 | 1 | 3 | **reduced** |

## The checkpoint's own depth gate (weights only)

- per-layer gate heads: 36; config init bias -4 (sigmoid 0.01799)
- trained sigmoid at the bias, min / median / max: 0.0178 / 0.01799 / 0.01826
- artifact: `results/depthanchor/preflight/14/out/provenance.json`

## The known number reproduced

- libero_object: 5/5 episodes under the released deployment path (required 4; the released evaluation lists this suite at 100.0 — its episode protocol is not stated there, so only the rate is comparable)
- artifact: `results/depthanchor/preflight/14/out/loop_rows.json`

## The sign of decoded depth (G1B)

- Spearman(decoded per-cell depth, metric ground truth): -0.9687 over 3 simulator frames
- decoded scale is a disparity (higher = nearer): yes

## The offline contrast

- frozen margin m = 0.1102; recomputed here 0.1102; matches: yes
- rule 1 (read at all): median Δ_shuffle / C = 0.000868 [0.0008, 0.00097] against m = 0.1102 → read = no

| k | Δ target | Δ background | paired target − bg | permutation p | half-width / depth ceiling |
|---|---|---|---|---|---|
| -16 | 0.000112 [0.000102, 0.000131] | 0.000135 [0.000124, 0.000142] | -1.52e-05 [-3.01e-05, -5.67e-06] | 0.06179 | 0.0005361 |
| -8 | 0.000114 [0.000102, 0.000126] | 0.000128 [0.000119, 0.000135] | -1.51e-05 [-2.22e-05, 1.67e-07] | 0.07879 | 0.0004903 |
| -4 | 9.77e-05 [9.03e-05, 0.000105] | 0.000119 [0.000111, 0.000128] | -1.23e-05 [-2.51e-05, -5.74e-06] | 0.0019 | 0.0004248 |
| 4 | 0.000134 [0.000121, 0.000143] | 0.000132 [0.000121, 0.000141] | 2.03e-06 [-1.71e-05, 1.64e-05] | 0.6154 | 0.0007327 |
| 8 | 0.000123 [0.000113, 0.000136] | 0.000137 [0.000122, 0.000151] | -6.18e-06 [-1.96e-05, 5.51e-06] | 0.8834 | 0.0005491 |
| 16 | 0.000125 [0.000113, 0.000144] | 0.000123 [0.000115, 0.000133] | 5.97e-06 [-1.05e-05, 2.36e-05] | 0.3743 | 0.0007465 |


The §8 pivot (each aimed cell takes the code of this frame's own farthest or nearest cell), the PRIMARY contrast when G2 does not pass:

| direction | Δ target | Δ background | paired target − bg | permutation p |
|---|---|---|---|---|
| far | 0.00015 [0.00014, 0.000158] | 0.000157 [0.000146, 0.00017] | -9.85e-06 [-2.38e-05, 6.2e-06] | 0.9473 |
| near | 0.000173 [0.000145, 0.000189] | 0.000199 [0.000177, 0.000216] | -2.57e-05 [-3.83e-05, -1.54e-05] | 0.0013 |

Rule 2 was never evaluated: rule 1 returned its label first, so the decision's `rule2_read_as_map` block is empty and there is no `primary_contrast` field to read. G2 = **fail**, so had rule 2 run, the contrast above — the within-frame extreme swap — is the one §8 makes primary. Every number in this section was computed unconditionally and is reported whatever the label.

### What this could and could not have resolved

- seed floor (median over frames) 0.01439; depth-ablation ceiling 0.02283; RGB ceiling 0.3852, all in primary units
- the |k| = 8 interval's half-width is 1.253e-05, i.e. 0.0005491 of the depth channel's whole dynamic range and 0.000871 of the seed floor
- resolves within the depth channel: yes

- rule 1 (amended, A11): read at all no, read POSITIONALLY no; clears the margin: {"shuffle": false, "const": false, "ablation": false}
- records scored 5040; edits the model would not finish 0 (+0 single-cell); frames usable 120/120


In the per-k and pivot tables the marginal `Δ target` and `Δ background` columns do NOT subtract to the paired column: median(a) − median(b) is not median(a − b), and at |k| = 8 the two differ by more than a factor of two. The paired column is the statistic §6 registers; the marginals are context.

Rule 2b in all three edit families (A20). The predictor is −(realized decoded-depth shift), so a POSITIVE Spearman is the registered direction — told it is farther, commands farther:

| family | target Spearman | permutation p | background \|rho\| 95th pct | clears the null | predictor range | non-zero |
|---|---|---|---|---|---|---|
| k_ladder | -0.473 [-0.552, -0.389] | 0.0004998 | 0.3896 | yes | [-0.6147, 0.744] | 1 |
| pivot_swap (deciding) | -0.651 [-0.719, -0.577] | 0.0004998 | 0.6779 | **no** | [-1.078, 1.533] | 1 |
| pooled | -0.528 [-0.598, -0.459] | 0.0004998 | 0.5371 | **no** | [-1.078, 1.533] | 1 |

- rule 2b (directional, deciding family **pivot_swap**, G2 = fail): Spearman at target cells -0.651 [-0.719, -0.577], within-frame permutation p = 0.0004998, background |Spearman| 95th percentile 0.6779
- rule 4 (anchor concentration): share in T 0.116 [0.0874, 0.128] against a count share of 0.12
- absolute control cells (median over frames, primary units): seed_floor 0.0144 [0.0126, 0.0158]; ceiling_rgb 0.385 [0.358, 0.41]; ceiling_gate0 0.0228 [0.0215, 0.0241]; gate1 0.00654 [0.00617, 0.00674]; shuffle 0.000307 [0.000293, 0.000327]; const 0.001 [0.000951, 0.00104]; random 9.41e-05 [8.23e-05, 0.000105]
- artifact: `results/depthanchor/contrast/1/out/aggregate.json`

Decision notes, verbatim:

- rule 1: no whole-prefix change (shuffle, constant grid, or removing the prefix altogether) clears the seed-floor margin -> H_epi.

## The closed loop

| arm | libero_10 | libero_goal | libero_object | libero_spatial | pooled |
|---|---|---|---|---|---|
| C-const | 10/10 (1) | 9/10 (0.9) | 10/10 (1) | 10/10 (1) | 39/40 (0.97) |
| C-far | 10/10 (1) | 10/10 (1) | 10/10 (1) | 10/10 (1) | 40/40 (1) |
| C-fresh | 10/10 (1) | 9/10 (0.9) | 10/10 (1) | 10/10 (1) | 39/40 (0.97) |
| C-near | 10/10 (1) | 10/10 (1) | 10/10 (1) | 10/10 (1) | 40/40 (1) |
| C-normal | 10/10 (1) | 10/10 (1) | 10/10 (1) | 10/10 (1) | 40/40 (1) |
| C-shuffle | 9/10 (0.9) | 10/10 (1) | 10/10 (1) | 10/10 (1) | 39/40 (0.97) |
| C-stale | 10/10 (1) | 9/10 (0.9) | 10/10 (1) | 10/10 (1) | 39/40 (0.97) |

Rule 3 evaluated under the offline label **H_epi**, pooled over 4 suite(s): **confirmed** (confirms rule 1: False; confirms rule 2b: False; either shift arm separated in either direction: False).

Per suite, same rule: libero_10: confirmed; libero_goal: confirmed; libero_object: confirmed; libero_spatial: confirmed

The loop sessions' own `confirmation` block evaluates the same numbers under H_geo, because a suite can finish before the label exists; both are banked.

## Prediction grid (SPEC §11), filled from the artifacts

| clause | H_geo predicts | H_gate predicts | H_epi predicts | observed |
|---|---|---|---|---|
| Δ_shuffle / C vs m | above | above | within | 0.000868 [0.0008, 0.00097] vs m = 0.1102 |
| Δ_target−8 − Δ_bg−8 (|k| = 8) | > 0 | ≈ 0 | ≈ 0 | -6.18e-06 [-1.96e-05, 5.51e-06] |
| Spearman(depth shift, Δ_z) at target | > 0, above bg | ≈ bg | ≈ 0 | -0.651 [-0.719, -0.577], permutation p = 0.0004998, bg |ρ| P95 = 0.6779 |
| anchor share in T | above count share | ≈ count share | ≈ count share | 0.116 [0.0874, 0.128] vs 0.12 |
| C-shuffle vs C-normal | lower | lower | equal | 39/40 (0.97) vs 40/40 (1.00) |
| C-far, C-near vs C-normal | directional shift, lower | lower, no direction | equal | far 40/40 (1.00), near 40/40 (1.00) vs 40/40 (1.00) |
| C-stale vs C-normal | lower on moving-object tasks | lower or equal | equal | 39/40 (0.97) vs 40/40 (1.00) |

## Figures

- drawn: F1, F2, F3, F4, F5, F6, F7, F8, F9
- gallery: `/work/out/figures/gallery.html` (also in `s3://pg-lineage-769063704696/depthanchor/figures/v1/`)

Two rows of that grid need reading with care.

**The directional row.** H_epi's column says ≈ 0 and the observed Spearman is -0.651 with a within-frame permutation p of 0.0004998, which is not ≈ 0. The relation is real and it is systematic: the larger an edit's realized decoded-depth shift, the further the commanded translation moves along the camera's viewing axis — in the direction OPPOSITE to the geometric prediction, and by the same amount at background cells as at target cells (background \|rho\| 95th percentile 0.6779 against the target's 0.651). Rule 2b asks whether the relation is specific to the cells the gripper is about to reach; it is not. What the label rests on is the MAGNITUDE: the edits move the action by about 1 % of what re-sampling the flow noise does, which is what rule 1 measures and where the two orders of magnitude live.

**The C-stale row.** 29/30 against 30/30 is one episode, and two runs of the same suite under the identical configuration flip 4 of 54 rollouts (7.4 % [2.9, 17.6]); C-fresh, which applies no edit at all, also lost one. A one-episode difference is inside that noise.

## Provenance

```json
{
 "prefixes": {
  "preflight": "results/depthanchor/preflight/14",
  "gates": "results/depthanchor/gates/1",
  "contrast": "results/depthanchor/contrast/1",
  "figures": "results/depthanchor/figures/2",
  "loop": {
   "libero_spatial": "results/depthanchor/loop/spatial/1",
   "libero_object": "results/depthanchor/loop/object/1",
   "libero_goal": "results/depthanchor/loop/goal/2",
   "libero_10": "results/depthanchor/loop/10/2"
  }
 },
 "preflight": {
  "ready_for_gates": true,
  "blockers": [],
  "ready_for_loop": true,
  "loop_blockers": [],
  "checks": {
   "G0": "pass",
   "G1": "pass",
   "G2": "fail",
   "G3": "pass",
   "chosen_convention": "opencv",
   "depth_buffer_indexing": "raw",
   "passing_conventions": [
    "opencv"
   ],
   "dataset_flips_u_v": [
    true,
    true
   ],
   "render_flips_h_v": [
    true,
    true
   ],
   "vertical_render_flip": true,
   "vertical_dataset_v_flip": true,
   "vertical_decisive": true,
   "vertical_dataset_da2_vs_row": 0.7678671844208359,
   "vertical_render_metric_vs_row": -0.8362556392764772,
   "motion_v_flip_disagrees": true,
   "motion_winner": "hflip",
   "motion_median_percentile": 0.925,
   "motion_margin": 0.245,
   "episodes_start_from_shipped_init_states": false,
   "decoded_is_disparity": true,
   "depth_grid_aligned": true,
   "depth_grid_alignment_abs_spearman": {
    "spearman_da2_vs_truth_m": 0.9947852293601075,
    "spearman_da2_vs_truth_hmirror": 0.9781807718812694,
    "spearman_da2_vs_truth_vmirror": 0.8667750828263655
   },
   "depth_grid_alignment_vertical_margin": 0.128010146533742,
   "depth_grid_alignment_horizontal_margin": 0.016604457478838097,
   "loop_successes": 5,
   "recording_wrapper_ok": true,
   "graph_vs_eager_max_abs_delta_norm": null,
   "chosen_cuda_graph": false,
   "seed_change_max_abs_delta_norm": 0.052271246910095215,
   "per_cell_frames_per_suite": 2,
   "projected_gate_hours": 0.76,
   "projected_contrast_hours": 1.09
  }
 },
 "gates": {
  "G0": "pass",
  "room_G4a": "pass",
  "room_G4b": "reduced",
  "m": 0.11022475826579249,
  "rule1_read": false,
  "ready_for_contrast": true,
  "blockers": []
 },
 "contrast": {
  "label": "H_epi",
  "notes": [
   "rule 1: no whole-prefix change (shuffle, constant grid, or removing the prefix altogether) clears the seed-floor margin -> H_epi."
  ],
  "m_frozen": 0.11022475826579249,
  "m_matches_frozen": true,
  "gates": {
   "G0": "pass",
   "G1": "pass",
   "G2": "fail",
   "G3": "pass",
   "G4a": "pass",
   "G4b": "reduced"
  },
  "cross_session_reproducible": true,
  "tail_mismatches": 0,
  "primary_paired_k8": {
   "point": -6.18095509707927e-06,
   "ci95": [
    -1.955879852175713e-05,
    5.510232100884119e-06
   ],
   "n": 120,
   "statistic": "median"
  },
  "primary_paired_k-8": {
   "point": -1.5070444593826933e-05,
   "ci95": [
    -2.2221015145381297e-05,
    1.6705598682165146e-07
   ],
   "n": 120,
   "statistic": "median"
  },
  "primary_contrast": null,
  "pivot_swap": {
   "far": {
    "target": {
     "point": 0.00015011994789044064,
     "ci95": [
      0.00014002763976653416,
      0.00015764576382935048
     ],
     "n": 120,
     "statistic": "median"
    },
    "bg": {
     "point": 0.00015738924654821557,
     "ci95": [
      0.0001458211491505305,
      0.0001696466119028628
     ],
     "n": 120,
     "statistic": "median"
    },
    "paired_target_minus_bg": {
     "point": -9.848534440000845e-06,
     "ci95": [
      -2.3835773269335436e-05,
      6.199915272494147e-06
     ],
     "n": 120,
     "statistic": "median"
    },
    "permutation_p": 0.9473052694730527,
    "n_frames": 120
   },
   "near": {
    "target": {
     "point": 0.00017271752779682477,
     "ci95": [
      0.00014547165483236313,
      0.00018936858202020328
     ],
     "n": 120,
     "statistic": "median"
    },
    "bg": {
     "point": 0.0001986737207820018,
     "ci95": [
      0.00017734033366044363,
      0.0002157707335815454
     ],
     "n": 120,
     "statistic": "median"
    },
    "pair
```

## Correction, 2026-09-09 (DEPTHOPEN): the dataset has 379 data files, not 378

`infra/aws_pg/jobs/depthanchor_preflight.py` passed a hand-typed `n_files=378`, so the row index scanned
`file-000` … `file-377` and `depthanchor_rowindex.json` records "meta references a file-378 that does not
exist". It does exist: 47.3 MB on the Hub at the same revision, holding the 382 rows of episodes 1690-1692
(the Hub lists 379 entries under `data/chunk-000`; the dataset viewer counts all 273,465 rows). POSTCHECK
inherited the same constant, which is why its P4 claim about three absent episodes is retagged.

Nothing here moves: the frozen 120-frame pack is a sample drawn for a battery, not a coverage claim, and it
samples 1,690 of the 1,693 episodes. The false sentence is corrected in `infra/pg/depthanchor_frames.py`.

## Correction, 2026-09-09 (POSTCHECK)

`"episodes_start_from_shipped_init_states": false` above is **wrong**, and the field is left as recorded
because it is what that run wrote. The released episodes DO start from LIBERO's shipped initial states: the
probe that produced 0.085 compared only two of the four orientations. Re-run over all four
(`studies/postcheck/`, cell P5a, 20 episodes against every shipped initial state of each task), the 180°
rotation is the argmax in **20 of 20** episodes at a median correlation of **0.864** — identity −0.227,
vertical +0.423, horizontal −0.157.

No verdict in this document moves. That probe was already abandoned as a gate before the loop ran (the
motion percentile decided the transform, and the closed loop's 180° pack is the same orientation POSTCHECK
confirms); the correction only removes a false reason from the record.


