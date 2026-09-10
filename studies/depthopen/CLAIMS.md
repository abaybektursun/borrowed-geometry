# DEPTHOPEN — claims record

One line per load-bearing claim. Status is `PLANNED` until an artifact carries the number, then `MEASURED`
with the artifact path, or `CANCELLED` with the reason. Prose in this study cites the ID; a claim
contradicted by its own artifact is retagged the day it is found.

Artifact paths are S3 prefixes under `s3://pg-lineage-769063704696/results/depthopen/`, mirrored into
`studies/depthopen/results/<cell>/<attempt>/out/`.

## Substrate — what the arms are trained on

| ID | claim | status | artifact |
|---|---|---|---|
| D-1 | `allenai/MolmoAct2-LIBERO-Dataset` at `fe3ead44` has **379** data parquet files, `file-000` … `file-378`, and no video files: both camera streams are image bytes in the parquet | MEASURED | `data/{1,2}` `stages.enumerate`, `dataset_facts.json` |
| D-2 | All 1,693 listed episodes are present and the files hold all **273,465** rows, exactly `info.json`'s total | MEASURED | `data/{1,2}` `p4_recheck.json` |
| D-3 | **373** of 1,693 episodes have `data/file_index` exactly one lower than the file that holds their rows; `dataset_from_index` and `length` are correct for every episode; **no** episode is listed and absent | MEASURED | `data/{1,2}` `p4_recheck.json` |
| D-4 | The training subset is a self-consistent LeRobot v3 dataset of whole source files, **400 episodes / 65,218 frames in 91 files**, whose meta locates every episode and whose image bytes hash-match the source on 8 sampled episodes | MEASURED | `data/2` `stages.build` |
| D-5 | Depth companions for every subset frame, three columns, 100 codes wide, codes inside the released codebook's range (first file: codes 8–125, buffer equals codes on each episode's first frame, median 13 of 100 cells regenerated) | MEASURED | `data/2` `stages.companions` |
| D-6 | The companion grid agrees with the released fine-tune's own predicted grid on the same frame, above DEPTHANCHOR's G1 bar | MEASURED — see the D-6 section below | `smoke/3` `stages.d6` |

## Gates — before the freeze

| ID | claim | status | artifact |
|---|---|---|---|
| G-smoke | 50 steps of A3 at `device_batch_size=4`: **40.74 GB** reserved against the 46 GB cap, **1.73 s/step**, `step50-merged` written, the export reloads and acts (action (10,7) finite, 100 grid tokens + 1 tail token, realized gate **0.5000037**), and **24 of 24** compared tensors moved (max abs delta 2.1e-4). The loss clause is not readable — see A6 | MEASURED | `smoke/8` `stages.g_smoke` |
| G-grad | **72** distinct gate tensors (36 per-layer `Linear(1024,1)` heads, weight and bias) are trainable and sit in the `action_expert` group alone. The gradient clause is read as a realized update from the arm's own R1, because the base checkpoint has no gate tensors to diff against — see A6 | PARTLY MEASURED | `smoke/8` `stages.g_grad`; realized clause from `arm/A3/*` `stages.r1` |
| G-known | A0 reaches at least 8 of 10 on LIBERO-Object under the 180° transform | PLANNED | `r4/A0/*` `verdict.g_known` |
| G-inject | Identity replay reproduces each arm's own action to 1e-4 on every frame | PLANNED | `arm/*/` `stages.r2.g0_max` |
| R5-flip | The released checkpoint's run-to-run flip rate on the same 200 camera tasks | PLANNED | `r5/released/camera/{1,2}` |
| G-r5 | The R5 path runs end to end: LIBERO-plus at the pinned commit, 10,030 tasks labelled with **0** unmatched names, and the released checkpoint solving **4 of 4** sampled camera-perturbed tasks at 61.7 s each | MEASURED | `r5pre/5` `stages.summary` |

## Arms — the readouts SPEC §3 names

| ID | claim | status | artifact |
|---|---|---|---|
| A-R1 | Each gated arm's per-layer gate after training: bias, its sigmoid, and the gate realized on the 40 held-out frames | PLANNED | `arm/<arm>/*` `stages.r1`, `stages.r2.realized_gate_on_frames` |
| A-R2 | Each arm's shuffle ÷ RGB ceiling against its own margin m, with a frame-bootstrap interval, and removal ÷ seed floor | PLANNED | `arm/<arm>/*` `stages.r2` |
| A-R3 | Each arm's share of action-expert cross-attention on the 100 depth positions, per layer, against the uniform share | PLANNED | `arm/<arm>/*` `stages.r3` |
| A-R4 | Each arm's standard-LIBERO success over 200 episodes with Wilson intervals, per suite and pooled | PLANNED | `r4/<arm>/*` `verdict` |
| A-R5 | A0's and A3's LIBERO-plus camera and layout success | **CANCELLED**: H_better needs a control that can do the task and A0 scores 0 of its first 56 standard-LIBERO episodes; a camera difference between two policies that fail everything is not a robustness measurement | — |
| REF-R5 | The released `MolmoAct2-Think-LIBERO` on the banked 200-task camera sample: **67.5 % [60.7, 73.6]** (135/200), by level 88 / 84 / 76 / 72 / 38 %, by suite spatial 76, goal 74, object 71, libero_10 49. No MolmoAct number on this benchmark existed | MEASURED | `r5/released/camera/1` `verdict` |

## Hypotheses — decided by the frozen rules in SPEC §6

| ID | claim | status | artifact |
|---|---|---|---|
| H-open | A3 or A4 reads the grid by rule 1 and A0 does not | PLANNED | the R2 rows |
| H-need | No arm reads the grid | PLANNED | the R2 rows |
| H-better | The reading arm beats A0 on the camera dimension with a 95 % two-proportion interval excluding 0, above the banked flip rate, and within 8 points of A0 on standard LIBERO | PLANNED | the R4 and R5 rows |
| H-harm | The same measurement with the opposite sign | PLANNED | the R4 and R5 rows |

## Corrections this study made to its parents

| ID | claim | status | artifact |
|---|---|---|---|
| C-1 | DEPTHANCHOR's row index and POSTCHECK's P4 both scanned 378 of 379 data files from a hand-typed count, so `file-378.parquet` was never opened; POSTCHECK's "three episodes absent", its 382-frame gap and its 0–377 numbering are artifacts, and its off-by-one count is 373 rather than 372 | MEASURED | `data/1` `p4_recheck.json`; corrections recorded in both parents' journals |

## D-6, measured before any arm trained

| ID | claim | status | artifact |
|---|---|---|---|
| D-6 | The companion grid is the same object the released fine-tune predicts: per-frame Spearman between the decoded companion depths and the model's own predicted grid **0.994, 0.984, 0.890, 0.970** on four frames of the subset, against shuffled-companion nulls 0.264, 0.051, 0.579, 0.204; exact code agreement 18–67 % of the 100 cells. Median 0.977 against DEPTHANCHOR's 0.55 bar | MEASURED | `smoke/3` `stages.d6` |
