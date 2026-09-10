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
| G-known | **FAILS**: A0 scores **0 of 10** on LIBERO-Object episode 0 against a floor of 8, and **0 of 200** over the full grid (0/50 in each of the four suites) | MEASURED | `r4/A0/1` `verdict.g_known`, `verdict.pooled` |
| G-inject | Identity replay reproduces each arm's own action to **1.2e-07** (A0), **3.5e-06** (A3), **1.2e-07** (A4) — all under 1e-4 | MEASURED | `arm/{A0,A3,A4}/1` `stages.r2.g0_max` |
| R5-flip | The released checkpoint's run-to-run flip rate on the same 200 camera tasks | **CANCELLED**: the second camera run never launched — g6e capacity was short through the retry window — and rule 3, its only consumer, never fired because rule 2 returned `undecidable: no arm has room`. Recorded rather than quietly dropped | — |
| G-r5 | The R5 path runs end to end: LIBERO-plus at the pinned commit, 10,030 tasks labelled with **0** unmatched names, and the released checkpoint solving **4 of 4** sampled camera-perturbed tasks at 61.7 s each | MEASURED | `r5pre/5` `stages.summary` |

## Arms — the readouts SPEC §3 names

| ID | claim | status | artifact |
|---|---|---|---|
| A-R1 | A0: 36 layers, bias −4.00068 … −3.99877 (median −4.0), gate 0.017974 … 0.018008, max abs move from init **0.00123**. A3: bias −1.61e-05 … +3.38e-05 (median 9.6e-07), gate **0.499996 … 0.500008**, max abs move **3.38e-05**. A4: **0 gate tensors**. Realized on the 40 frames: A0 median **0.017951**, A3 median **0.500048** | MEASURED | `arm/{A0,A3,A4}/1` `stages.r1`; realized from `results/realized_gate_on_frames.json` |
| A-R2 | shuffle ÷ ceiling 0.00718 (A0), 0.00671 (A3), 0.00719 (A4) against m 3.327, 2.850, 3.188; removal ÷ floor 0.108, 0.129, 0.044 — all below the bar of 3, so rule 1 returns **`no room`** three times | MEASURED | `arm/{A0,A3,A4}/1` `stages.r2` |
| A-R3 | median depth share **0.1441** (A0) and **0.1462** (A3) against a uniform share of 0.1700 — 0.848× and 0.860×; per layer 0.018–0.253. **A4 CANCELLED**: the probe hooks the depth-gate entry point and an arm with no gate never calls it, the same gap POSTCHECK's `n2_base` left | MEASURED / CANCELLED | `arm/{A0,A3}/1` `stages.r3` |
| A-R4 | **A0 0/200 and A3 0/200**, 0/50 in each of the four suites for both, every episode running its full horizon. The doubled-budget A0 diagnostic scored 0 of the 6 tasks its run completed | MEASURED | `r4/{A0,A3}/1`, `r4/A0-steps5200/1` `verdict` |
| A-R5 | A0's and A3's LIBERO-plus camera and layout success | **CANCELLED**: H_better needs a control that can do the task and A0 scores 0 of its first 56 standard-LIBERO episodes; a camera difference between two policies that fail everything is not a robustness measurement | — |
| REF-R5 | The released `MolmoAct2-Think-LIBERO` on the banked 200-task samples: **camera 67.5 % [60.7, 73.6]** (135/200), by level 88 / 84 / 76 / 72 / 38 %; **layout 86.5 % [81.1, 90.5]** (173/200), by level 87 / 92 / 90 / 85 / 76 %. No MolmoAct number on either dimension existed | MEASURED | `r5/released/{camera,layout}/1` `verdict` |

## Hypotheses — decided by the frozen rules in SPEC §6

| ID | claim | status | artifact |
|---|---|---|---|
| H-open | Not decided by rule 1: no arm has room. Its §11 gate clause **does** resolve — A3's gate stays at 0.5000002, the branch H_open predicted ("above 0.3") rather than H_need's ("below 0.1") | PARTLY MEASURED | `verdict.json` `decided.rule2`, `decided.prediction_grid` |
| H-need | **Not concluded, deliberately.** H_need is a claim about arms that had room and did not read; every arm is `no room`, so rule 2 returns `undecidable: no arm has room` | MEASURED | `verdict.json` `decided.rule2` |
| H-better | **CANCELLED**: its endpoint is a camera-success difference against A0, and A0 scores 0/200 on standard LIBERO. A difference between two policies that fail everything is not a robustness measurement | — |
| H-harm | **CANCELLED** for the same reason as H-better | — |

## Corrections this study made to its parents

| ID | claim | status | artifact |
|---|---|---|---|
| C-1 | DEPTHANCHOR's row index and POSTCHECK's P4 both scanned 378 of 379 data files from a hand-typed count, so `file-378.parquet` was never opened; POSTCHECK's "three episodes absent", its 382-frame gap and its 0–377 numbering are artifacts, and its off-by-one count is 373 rather than 372 | MEASURED | `data/1` `p4_recheck.json`; corrections recorded in both parents' journals |

## D-6, measured before any arm trained

| ID | claim | status | artifact |
|---|---|---|---|
| D-6 | The companion grid is the same object the released fine-tune predicts: per-frame Spearman between the decoded companion depths and the model's own predicted grid **0.994, 0.984, 0.890, 0.970** on four frames of the subset, against shuffled-companion nulls 0.264, 0.051, 0.579, 0.204; exact code agreement 18–67 % of the 100 cells. Median 0.977 against DEPTHANCHOR's 0.55 bar | MEASURED | `smoke/3` `stages.d6` |

## The paired comparison, which the SPEC did not name and the arms made necessary

| ID | claim | status | artifact |
|---|---|---|---|
| P-1 | On the same 40 frames, shuffling the grid moves the action **0.000963** (A0, gate 0.018), **0.001122** (A3, gate 0.5), **0.001037** (A4, no gate). Paired differences: A3−A0 **+0.000103** [−0.0000031, +0.00031] covers zero; A4−A0 **+0.000077** [+0.000028, +0.000170] excludes zero; A4−A3 **−0.000011** [−0.00017, +0.000095] covers zero | MEASURED | `results/paired_A3_vs_A0.json`, `paired_A4_vs_A0.json`, `paired_A4_vs_A3.json` |
| P-2 | `remove` is **not** comparable across A4: for A0 and A3 it forces the gate to 0 (positions present, carrying nothing), for A4 it emits no depth block at all. The gap (0.022 against 0.0094) is a fact about sequence structure | MEASURED | the three arms' `stages.r2.remove_mode` |
