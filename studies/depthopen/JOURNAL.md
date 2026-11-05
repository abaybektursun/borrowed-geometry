# DEPTHOPEN — journal

Dated entries: what changed, why, and what is open. The pre-registration is `SPEC.md`; amendments are
recorded here with the reason before the affected cell runs, never after reading its result.

---

## 2026-09-09 — recon: the three sources this study runs on, read before any design

Worktree `../interp_research-depthopen`, branch `depthopen`, based on `postcheck` so the parents'
instruments (the DEPTHANCHOR battery and loop, POSTCHECK's gate reader and attention probe) are in hand.

The CPU recon job read the three things the SPEC assumes and this control plane had never opened. What it
found, and what each fact settles:

| read | fact | what it settles |
|---|---|---|
| `allenai/molmoact2` at POSTCHECK's pinned `66b87e64` | all four arm flags exist with the names §2 uses: `--action_expert_depth_gate`, `..._per_layer`, `..._init_bias` (default −4.0), `--depth_code_input_noise_rate` (default 0.0) | the five arms are expressible in the makers' launcher, unmodified |
| the same repo, `olmo/models/molmoact2/molmoact2.py:1343` | `get_action_expert_parameters()` **includes** the depth gate, and `--ft_action_expert=true` leaves that group trainable (`olmo/train/optim.py:161`) | G-grad should pass; the run still has to show a nonzero gradient |
| `olmo/data/lerobot_wrapper.py:502` | a dataset spec may carry `@<episode ranges>`, and `LEROBOT_DEPTH_DATA_ROOT` locates the companion dataset | the subset is expressible in a mixture; no fork of the loader |
| `experiments/scripts/merge_lora.py` + `olmo/hf_model/convert_molmoact2_to_hf.py` | LoRA merges into a full checkpoint, and the HF export copies the remote-code files and the tokenizer **and** carries `action_expert_depth_gate*` into `config.json` | every arm can be read by this study's own instruments, which load HF checkpoints |
| `sylvestf/LIBERO-plus` | the benchmark exists as the SPEC describes: `pip install -e .` over LIBERO, assets from `Sylvest/LIBERO-plus`, `libero/libero/benchmark/task_classification.json` mapping task ids to the 7 dimensions and 5 levels, `num_trials_per_task` 1. Its README's own table gives π₀ 13.8 / π₀-Fast 65.1 / OpenVLA-OFT 56.4 camera, which is where §3's headroom numbers come from | R5 is runnable and the reference numbers quoted in the SPEC are the benchmark's own |
| `allenai/MolmoAct2-LIBERO-Dataset` at `fe3ead44` | **379** data parquet files, 34.9 GB, `total_frames` 273,465 — and **no video files at all**: both camera streams are image bytes inside the parquet | the subset needs no video re-encoding, and the file count is not what the parents assumed |

**The file count, and two corrections in the parents.** DEPTHANCHOR's preflight passed a hand-typed
`n_files=378` and POSTCHECK inherited the constant (`postcheck_files.py:38`). `file-378.parquet` exists —
47.3 MB on the Hub at the same revision — and neither study ever opened it. The dataset viewer counts all
273,465 rows against POSTCHECK's 273,083, and the difference of 382 is exactly the listed length of
episodes 1690 + 1691 + 1692, the three POSTCHECK called absent. Both parents are corrected in their own
journals; POSTCHECK's P4 claim is retagged and its unsent message now carries the withdrawal at the top.
This study re-measures those four counts over an **enumerated** listing as stage 2 of its first job,
because it needs the true episode-to-file map anyway.

**A1 (amendment, before any compute): the subset is built, not pointed at.** §4 asks for "a fixed episode
subset drawn by seed, 400 episodes stratified by suite". It is built as a fresh self-consistent LeRobot v3
dataset of whole source data files rather than selected with `@episodes` against the release, because
(a) the release's `meta/episodes` `data/file_index` is wrong for 372 episodes and training must not
locate rows with it, (b) whole files keep the depth companion dataset aligned with the training dataset
with no re-chunking, since the generator works per file, and (c) only a quarter of the release has to be
downloaded. The rebuild copies rows verbatim — image bytes are hash-checked against the source — and
renumbers only `episode_index` and `index`; `meta` is derived from what the copied files contain, and the
`q01`/`q99` the trainer normalizes with are computed over the subset's own rows. The subset-to-source
episode mapping is banked.

**A2 (amendment): suite membership comes from the language string.** Stratification joins on
`meta/episodes`' own `tasks` text against the LIBERO benchmark task lists (banked as
`infra/pg/depthopen_suites.json` from DEPTHANCHOR's camera bank), so no CPU job needs a LIBERO or
robosuite install. POSTCHECK's P5 already showed the language string is the reliable join key in this
release. Files whose episodes straddle two suites are never selected, so a stratum cannot borrow from its
neighbour.

**Offline gate, green before any GPU.** `infra.aws_pg.jobs.depthopen_dryrun` plants an 8-file dataset that
carries the release's own off-by-one, then checks: the rebuilt meta locates every episode (21 mislocated in
the plant, 0 in the rebuild); image bytes and row order survive the copy (sha256 per episode); the
quantiles the trainer needs are written; stratification picks whole files per suite and hits the target;
and — the part that makes it a gate — the verifier **raises** on each of three planted defects (meta
pointing at the wrong file, a reordered episode, an episode listed but absent), and the file enumerator
raises on a gapped listing instead of scanning a truncated one, which is the defect that cost POSTCHECK a
claim.

---

## 2026-09-09 (later) — the substrate is measured, and the parents' file count is corrected from our own scan

`results/depthopen/data/1` enumerated the data files from the Hub listing and re-ran POSTCHECK's own
comparison over all of them. The four counts, against what the parents recorded:

| count | parents (378 files, hand-typed) | DEPTHOPEN (379 files, enumerated) |
|---|---|---|
| episodes listed | 1,693 | 1,693 |
| episodes present | 1,690 | **1,693** |
| rows present | 273,083 | **273,465** — exactly `info.json` |
| `data/file_index` off by one | 372 | **373**, histogram `{1: 373}` |
| `dataset_from_index` / `length` wrong | 0 | 0 |
| listed but absent | 3 | **0** |

First mismatching episode is 3 (listed file 0, actual file 1); the mismatches run 3 to 1690. So the release
has exactly one metadata bug, one episode larger than POSTCHECK reported, and nothing is missing. Both
parents are corrected in their own journals, and POSTCHECK's unsent message now carries the re-measured
sentence.

**The subset.** 91 whole source files → **395 episodes**, per suite 103 / 97 / 94 / 101 (target 100 each).
Selected systematically across each suite's own file range from seed 20260909; files straddling two suites
were not eligible.

**A measured cost, recorded because it will be paid again.** The 91 files came down at **3.2 MB/s** with
`HF_HUB_DISABLE_XET=1` inherited from the lineage program's notes — about 40 minutes for 8 GB, one file at
a time. The flag forces the plain LFS path on a Xet-backed repository. Later runs use
`snapshot_download(allow_patterns=..., max_workers=8)` with Xet left on.

## The instruments, and what gating them found

Everything the study will read is now code, and each piece has a registered failing input:

- **`depthopen_subset.py`** — enumerate (raises on a gapped listing), scan, stratify, rebuild, verify. The
  offline gate plants an 8-file dataset carrying the release's own off-by-one: 21 mislocated episodes in the
  plant, 0 in the rebuild, image bytes hash-equal, and the verifier raises on each of three planted defects.
- **`depthopen_rules.py`** — SPEC §6 rules 1-3, the run-to-run flip rate, and §11's grid. Every branch fires
  on planted numbers: reads, does not read, **no room**, an interval that spans the margin, a cancelled
  readout, H_open, H_need, A0-also-reads, H_better, H_harm, no difference, inside the noise floor, and the
  LIBERO band clause failing. The two-proportion interval is Newcombe's hybrid score.
- **`scripts/depthopen_report.py`** — and gating it earned its keep: the first version kept only the newest
  attempt per cell, so the released checkpoint's **two** camera runs collapsed into one and rule 3's
  noise-floor clause could never fire. It reads every attempt now. A reporting instrument that silently
  drops an input is the same defect class as a gate with no range.
- **`depthopen_train.py`** — the makers' launcher unmodified, with a wrapper that registers the mixture and
  instruments `OptimizerConfig.get_param_groups`, so G-grad reads realized gradient norms rather than
  intent. The stack installs with `--no-deps` and an import probe, so the AMI's CUDA torch is never
  replaced and the dependency list is banked.
- **`depthopen_plus.py`** — LIBERO-plus over the DEPTHANCHOR environment, `--no-deps`, its own
  `extra_requirements.txt` deliberately NOT installed (it pins numpy 1.22, transformers 4.21, opencv 4.6).
  The task labels join on task **name**, and the 200-task samples are drawn once and banked so every model
  is scored on the same tasks.

## Two amendments recorded before any arm trains, because both decisions would otherwise be made after seeing a result

**A3 — what happens if A0 fails G-known.** SPEC §5 says A0 must reach at least 8 of 10 on LIBERO-Object
under the 180° transform "else our fine-tune is broken and no arm is evaluated". At our scale that is a
real possibility rather than a formality: the arms start from `MolmoAct2-Think`, which is not a LIBERO
policy, and train on a few thousand samples against the release's ~320k. Pre-registered now, so it is not a
rule invented after a bad number: **if A0 fails G-known at the first step budget, the budget is doubled
once, for every arm, and A0 is re-run. A second failure stops the study and reports the measurement** —
"our fine-tune does not reach the floor at 2× the first budget", with A0's rate and interval — rather than
evaluating arms whose control cannot do the task. The doubled budget applies to every arm or the arms stop
being comparable at equal steps.

**A4 — what happens if five arms do not fit.** The step budget comes from the smoke's measured seconds per
step. If five arms at that budget exceed the session's GPU hours, the arms are cut in this order and the cut
is stated in the results: **A1 and A2 first** (they only separate the two ingredients if A3 reads and A0
does not), then A4. A0 and A3 are never cut — they are the primary contrast for both H_open and H_better.
Two seeds are attempted only if all five arms fit with room to spare, per §2.

---

## 2026-09-09 (evening) — the substrate landed on the second attempt, and three defects it found in our own code

`results/depthopen/data/2` is the substrate every arm will train on: **400 episodes, 65,218 frames, 91 whole
source files**, verified against its own meta (every episode located) and against the released bytes (image
sha256 equal for 8 sampled episodes). Depth companions are generated by the makers' vendored script, driven
per file.

Three defects, each found by something other than a crash in the science:

**1. A type collision killed attempt 1 one line after the subset was verified.** `stage_build` returned
`{"root": dst, **payload}` and `payload` carries a string `root` for the artifact, so the string won and the
companions stage did path arithmetic on a `str`. The subset had already been built and verified; it died on
the next line and the instance took the built dataset with it. `root` goes last now.

**2. The "seeded" subset draw was not reproducible.** Attempt 1 selected files `[0, 4, 8, …]` and attempt 2
`[2, 6, 10, …]` from the same seed, because `select_files` seeded its per-suite phase with
`abs(hash(suite))` and Python salts `str` hashing per process. Both samplers now use a sha256-derived key,
checked by three separate processes agreeing. The subset in use is the one **banked** in
`data/2/out/selection.json` and uploaded as a dataset, and the data job now accepts `--selection-s3` so a
re-run reads the banked list rather than trusting a redraw — the same discipline the R5 task sample follows.

**3. The LIBERO-plus install probed the wrong package.** Two distributions cannot both own the `libero`
import name: with `hf-libero` in site-packages, `import libero` resolved there, so the import probe passed
while testing the *old* LIBERO. The parent process's check — "does `libero.__file__` sit inside the clone" —
caught it and stopped the job. The install now copies the base asset tree out of the installed package,
uninstalls `hf-libero` (its dependencies stay, which is why it is installed first), puts the clone at the
head of `sys.path` and `PYTHONPATH`, and requires the probe's own output to name the clone.

**Two measured infrastructure numbers, recorded because they change what is affordable.**

| what | measured |
|---|---|
| the 91 selected files, one `hf_hub_download` at a time with `HF_HUB_DISABLE_XET=1` | 8.3 GB at **3.2 MB/s**, ~40 min |
| the same files, one `snapshot_download(allow_patterns, max_workers=8)` with Xet on | 8.3 GB at **123 MB/s**, **67.5 s** |
| depth companions on an A10G, DAv2-B at 518 plus the VQ-VAE at 320, batch 16 | first file 12.5, whole subset **23.5 frames/s** |

The last one settles a question A1 left open: annotating the whole release would be 273,465 frames at the
warm rate ≈ **3.2 GPU-hours**, against **46 minutes** for the subset's 65,218 frames. The subset was not a
convenience.

**The cell finished.** 91 companion files, 65,218 rows, every one carrying `depth_codes`, `buffer_codes` and
`depth_updated_mask` 100 wide with codes inside 8–125; both datasets are uploaded to
`s3://pg-lineage-769063704696/depthopen/{subset,subset_depth}/v1/`, which is what every arm reads.

**What the first companion file says about the pipeline.** Codes span 8–125 inside the released 128-code
book; `buffer_codes` equals `depth_codes` on each episode's first frame, which is what a cold adaptive
buffer must do; and the median frame regenerates **13 of 100** cells, beside POSTCHECK's 17 of 100 measured
in closed loop. The instrument is doing what the released deployment path does.

---

## 2026-09-10 — what it takes to run the makers' trainer, one failure at a time

The training stack is the study's real infrastructure risk and it took six attempts to stand up. Each
failure is recorded because each one is a fact about the released code that its README does not state, and
because the next person pays the same 12 minutes per attempt (47 GB of weights, then the install).

| attempt | died on | the fact |
|---|---|---|
| 1 | `TypeError: unsupported operand type(s) for /: 'str' and 'str'` | ours: a `{"root": dst, **payload}` collision, one line after the subset was verified |
| 2 | `ImportError: cannot import name 'Beaker' from 'beaker'` | the probe loop guessed a distribution name and PyPI's `beaker` is a caching library; the repo means `beaker-py==1.36.2`, declared in its own `train` extra. Fixed structurally: install the makers' declared dependency lists (41 packages, torch/torchvision/numpy dropped) and check torch's version and CUDA availability did not move |
| 3 | `ModuleNotFoundError: cv2` | ours: D-6 decoded parquet images before the depth refs installed OpenCV |
| 4 | `RuntimeError: ffmpeg binary was not found on PATH` | the trainer's torchcodec preflight writes a smoke video before step 0, unconditionally |
| 5 | `TorchCodec preflight failed … "torchcodec": "unavailable"` | the preflight only runs for a torchcodec loading method, and the launcher's default is `torchcodec_exact`. Our subset has no video at all, so `--frame_loading_backend=av` is both correct and sufficient |
| 6 | `KeyError: 'MOLMO_DATA_DIR'` inside `build_train_dataloader` | `get_dataset_by_name` reads that variable on its FIRST line, before any branch, so a LeRobot-only mixture needs it too. Every path the makers' Setup section exports is now set |

Two of the six were ours and four were undocumented requirements of the released code. The install itself is
now a banked artifact: `stages.install` records the declared list, the one leftover the import probe had to
add (`debugpy`), and torch before and after — **2.12.0+cu130, CUDA 13.0, available**, unchanged, which is the
point of installing 41 packages with the torch pins stripped out.

**And a change that makes the next failure cheap.** Every training run now copies its own log into the
banked `out/` directory, which `run_job.sh` syncs every 30 s. Attempt 4's traceback existed only inside
`/work` on a terminated instance and had to be reconstructed from `job.log`.

## LIBERO-plus, three defects of its own

| attempt | died on | the fact |
|---|---|---|
| 1 | `libero still resolves to site-packages` | two distributions cannot own one import name. `hf-libero` has to be uninstalled — after its base asset tree is copied into the clone, because that tree is inside the package |
| 2 | `wand: MagickWand shared library not found` | `wand` is a binding; `libero/libero/envs/env_wrapper.py` imports it at module scope, so without `libmagickwand-dev` **no** environment loads, perturbed or not |
| 2 | the asset mirror held 402 MB, not 6.8 GB | `assets.zip` stores its tree under `inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets/` — a path from the authors' own cluster. Unzipping "into `libero/libero`" as the README says puts the assets nowhere useful. The tree is now located by CONTENT (the directory holding `scenes/`) and the merge must add files or the job raises |
| 3 | `TypeError: … not 'NoneType'` on `libero.__file__` | `libero` is a namespace package in this repository: no top-level `__init__.py`, so only `__path__` says where it came from |

The asset tree is now mirrored in-region at **8.95 GB across 448,802 objects**, so no later R5 run pays the
36 minutes the Hub copy takes at ~3 MB/s.

**A5 (amendment, before any arm trains): `--style_robot_action=0.0`.** The launcher's `--style_robot_action`
defaults to 1.0 while the makers' depth block sets `--style_robot_depth_action=1.0`, so the sampler draws a
mix of action-only and depth-and-action samples. The collator then raises `Examples in batch are missing key
'depth_updated_mask'` as soon as one batch holds one of each — measured at `device_batch_size=2`, which is
why the first batch probe "failed" for a reason that was not memory. Every sample now carries the depth
prefix. This is what a study of that channel wants, it is applied identically to all five arms so it cannot
bias the contrast, and it is one more way A0 is "the released condition at our scale" rather than the release.

---

## 2026-09-10 — what the measured throughput does to the study, written before any arm's numbers

The smoke measured the training rate: **8.1 s/step at `device_batch_size=1`**, 737,458,756 trainable
parameters (LoRA adapters on the VLM, the whole 620M action expert, the LM head), 39.4 GB reserved of the
48 GB card, and the GPU **idle** through most of it — `dmon` shows 0–17 % SM, so the bottleneck is the
dataloader and preprocessor, not compute.

At that rate an arm trained for ~70 minutes sees roughly **500–900 samples**. The release trained 10k steps
at global batch 32, so about **320,000**. That is not §0's "roughly 40× fewer" — it is closer to **380×
fewer**, and the results document will carry the measured number rather than the estimate.

**What that does and does not put out of reach**, decided now rather than after seeing a rate:

- **H_open and H_need do not need a competent policy.** R1 asks whether the gate stayed open, R2 whether
  the action moves when the grid is edited, R3 where the attention goes. A weak policy still answers all
  three, and §6 rule 2 is decided by R2 alone. This is the part of the study our budget can settle.
- **H_better needs a control that can do the task.** Its endpoint is the camera-dimension difference
  against A0, and a difference between two policies that both fail everything is not a measurement of
  robustness. G-known is the gate that says so, and A3's doubling clause is the one escape.
- **So if G-known fails twice, H_better is CANCELLED with the reason** — "no competent control at this
  training scale" — and R5 is not run on the arms. It is still run on the released checkpoint, because that
  row is a measurement no one has published: LIBERO-plus reports π₀, π₀-Fast and OpenVLA-OFT on the camera
  dimension and no MolmoAct number at all.

This is the shape §0 already described ("the released checkpoint is a reference row, not a baseline") and
§5's G-known already anticipated. Recording it here, before the arms, is the difference between a
pre-registered scope limit and an excuse.

**A6 (amendment): two of G-smoke's and G-grad's clauses are read as realized updates, because the
instruments the SPEC assumed do not exist here.**

- *"loss decreasing"* is not readable. The makers' trainer sends per-step loss to W&B and prints only a
  step header to the console (`[step=10/50, eta=2 minutes]`, no metrics), and this study runs with
  `--wandb=null`. Replaced by a **weights diff**: gate, action-expert and LLM tensors compared between the
  base checkpoint and the arm's export, read straight out of the two safetensors files. "Is the fine-tune
  broken" is carried by G-known on the closed loop, where it belongs.
- *"the gate parameters receive nonzero gradient"* cannot be read from per-parameter hooks: under FSDP the
  gradient lands on a flat parameter and **0 of 72** hooks fired while training plainly worked. Replaced by
  the realized update — did the gate's own tensors move between the base and the export. `CLAUDE.md` asks
  for exactly this ("audit realized effects, not intended ones"); the hook count is still banked as
  `hooks_fired` so the artifact says what the instrument saw.
- The same pass also fixes a counting defect: `get_param_groups` is called more than once per run, so the
  probe recorded each gate tensor twice (144 for 36 per-layer heads). Names are deduped before counting.

---

## 2026-09-10 — G-smoke passes; the arms are running

`results/depthopen/smoke/8`, arm A3, 50 steps:

| clause | measured | passes |
|---|---|---|
| peak memory under 46 GB | **40.74 GB** reserved (35.47 allocated) | yes |
| seconds per step | **1.73** at `device_batch_size=4`; batch 2 was 1.36, batch 8 was not tried | recorded |
| the merged checkpoint is written | `step50`, `step50-lora-llm`, `step50-lora-vision`, `step50-merged` | yes |
| reloads through `predict_action` | action (10, 7), finite, mean |a| 0.53, **100 grid tokens and 1 tail token** | yes |
| the model changed | **24 of 24** compared tensors moved, max abs delta 2.1e-4 | yes |

And one number that is the study's premise rather than a gate: the reloaded A3 checkpoint's realized gate on
a held-out frame is **0.5000037**. A3 asked for `init_bias=0.0`, sigmoid(0) = 0.5 exactly, so the gate is
open — and the seventh decimal says it has already started to move.

**G-grad, honestly.** Two of its three clauses pass from the probe: **72** distinct gate tensors (36 per-layer
`Linear(1024, 1)` heads, weight and bias each) are trainable and they sit in the `action_expert` optimizer
group, alone. The third clause — nonzero gradient — is not readable the way the SPEC imagined, and the
weights diff cannot supply it either: the diff compares the arm against `MolmoAct2-Think`, and **the base
checkpoint has no gate tensors at all**, so there is nothing to subtract. The realized-update reading comes
from the arm's own R1 instead: the exported gate bias against the initialization it declared. A3's forward
pass already shows 0.5000037 rather than 0.5, so the answer is "yes, and by about 1e-5 in 50 steps"; the
number of record will be A3's R1 after 2,600 steps.

**The arms.** 2,600 steps at `device_batch_size=4` — **10,400 samples**, about 75 minutes of training each,
same steps, same batch, same seed 20260909 for every arm, computed by
`infra/aws_pg/depthopen_launch_arms.sh` from the smoke's measured rate rather than typed. Against the
release's 10k steps at global batch 32 (320k samples) that is **31× fewer samples**, which is what §0's
"roughly 40×" estimated — the earlier 380× came from the 8.1 s/step measured before amendment A5 fixed the
sample mix.

**The R5 path is proven, and the asset mirror is now cheap.** `r5pre/5` installed LIBERO-plus over the
DEPTHANCHOR environment, joined all **10,030** tasks to their perturbation labels with **zero** unmatched
names, read the banked 200-task samples, and ran the released checkpoint on the first four camera-perturbed
tasks: **4 of 4 solved**, 61.7 s each. The asset tree is 457,672 files; syncing it as loose S3 objects took
about 50 minutes, so the run also wrote a **9.3 GB `assets.tar`**, and the next run restored it from that
single object in about three minutes (`"source": "s3_tarball"`).

At 62 s per task a 200-task run is ~3.4 GPU-hours, which sets the shape of the remaining spend: the reference
row is camera twice plus layout once, and rule 3 needs the camera dimension at the pre-registered n = 200.

---

## 2026-09-10 — A0's R1: the released recipe's gate does not move, reproduced from scratch

A0 is the control — gate on, per layer, init bias −4.0, depth-code noise 0.10, the released condition at our
scale. 2,600 steps, `device_batch_size` 4, seed 20260909, 1.74 s/step, 5,379 s of training, peak 40.74 GB.
Its R1, read out of the exported checkpoint's safetensors by POSTCHECK's own weights-only reader:

| quantity | measured |
|---|---|
| gate layers | 36 |
| bias median | **−4.0** exactly |
| bias range | −4.00068 … −3.99877 |
| max abs bias offset from the −4.0 initialization | **0.00123** |
| gate at zero input | 0.017974 … 0.018008 (sigmoid(−4) = 0.0179862) |
| max abs gate minus initialization | **2.18e-05** |
| gate head weight L2 | 0.00016 … 0.0041 |

**This is POSTCHECK's P1 reproduced by training rather than by reading.** POSTCHECK found the released
`MolmoAct2-Think-LIBERO` sitting within 0.00027 of sigmoid(−4) and could only say the bias had never moved.
A0 says why: train the makers' recipe — this gate initialization with this depth-code noise — and after 2,600
steps the bias is still −4.0 to three decimal places while the heads' weights move a little. The released
checkpoint's closed gate is what that recipe does, not an accident of one run.

**One export detail, checked rather than assumed.** Every arm is evaluated with the RELEASED inference code
(amendment: the training repo's exported `predict_action` has no `enable_adaptive_depth`, which every readout
here needs). The only `config.json` key the released code has and our export lacks is `depth_mode`; it is a
field with default 2 in `configuration_molmoact2.py`, the released checkpoint's own value, and no line of the
modeling or processing code reads it. So the substitution changes the inference path and nothing else.

---

## 2026-09-10 — A0's R2: the battery has NO ROOM at this training scale, and the numbers say why

A0's edit battery on the same 40 held-out frames POSTCHECK used, through the checkpoint's own adaptive-replay
path, `remove` as the gate forced to 0. Medians over frames of |Δ| in the checkpoint's normalized pre-clip
action units:

| cell | median \|Δa\| | ÷ seed floor | ÷ RGB ceiling |
|---|---|---|---|
| identity replay | **0.000000** | 0 | 0 |
| shuffle all 100 depth cells | 0.000963 | 0.0047 | 0.0072 |
| one code everywhere | 0.004737 | 0.023 | 0.030 |
| remove the prefix (gate → 0) | 0.021700 | 0.108 | 0.123 |
| **seed floor** — re-sample the flow noise | **0.187285** | 1 | 1.47 |
| **RGB ceiling** — another task's image | **0.170582** | 0.68 | 1 |

**G-inject passes**: identity replay reproduces the arm's own action to **1.2e-07**, so every ratio above is
measuring an edit and not the injection path.

**And rule 1 says `no room`, which is the pre-registered branch.** The margin `m` — the 95th percentile over
frames of seed floor ÷ RGB ceiling — is **3.33**: for this arm, re-sampling the sampler's own noise moves the
action *more* than swapping in a different task's image. Removal ÷ seed floor is 0.108, far below the 3 that
§5 and §6 rule 1 require before an arm's R2 may be read as "reads" or "does not read". So A0's R2 is
descriptive only, exactly as §5's room clause instructs, and the shuffle number is **not** evidence of
inertness at this scale.

**Why, in one sentence.** A policy trained on 10,400 samples is dominated by its own sampler: DEPTHANCHOR
measured the released checkpoint's RGB ceiling at roughly 0.66 with a seed floor near 0.07, and this arm's
ceiling is 0.171 with a floor of 0.187. The image barely matters yet, so nothing downstream of the image can
be resolved. This is the same wall POSTCHECK's N1 hit on the un-gated base model, and the instrument's own
room clause is what catches it rather than a plausible-looking small number.

**What still answers.** R1 does not need room and gave the study's first real result (A0's gate does not
move). R3 does not need room either. G-known will say whether the policy can do the task at all, and that is
what decides whether H_better is evaluable.

---

## 2026-09-10 — A3's R1: an opened gate stays open, and neither arm's gate is really trained

A3 — gate on, per layer, **init bias 0.0**, no depth-code noise, the primary treatment — after the same 2,600
steps, same batch, same seed:

| quantity | A3 (init 0.0) | A0 (init −4.0) |
|---|---|---|
| gate layers | 36 | 36 |
| bias median | **9.6e-07** | **−4.0** |
| bias range | −1.61e-05 … +3.38e-05 | −4.00068 … −3.99877 |
| max abs offset from its own initialization | **3.38e-05** | **1.23e-03** |
| gate at zero input | **0.499996 … 0.500008** | 0.017974 … 0.018008 |
| max abs gate minus initialization | **8.44e-06** | 2.18e-05 |
| gate head weight L2 (median) | 3.25e-05 | 7.62e-04 |

**§11's first clause, answered.** H_open predicted "A3's median sigmoid stays above 0.3"; H_need predicted
"drifts below 0.1". Observed: **0.5000002**. The opened gate does not drift closed.

**And the sharper reading, which neither hypothesis wrote down:** *neither* arm's gate moves. A0 stays at
−4.0 to three decimals and A3 stays at 0.0 to five. In 2,600 steps this parameter is not learned — it stays
where `--action_expert_depth_gate_init_bias` put it. So the released checkpoint's 1.8 %-open channel is a
property of **the initialization flag**, not of training: POSTCHECK could only say "the bias never moved", and
the two arms together say "it does not move either way, so the flag decides".

That is the recipe-level answer §1 asked for, and it does not depend on R2 having room.

## A rule-2 defect, found by A0's and A3's own numbers

With both arms in rule 1's `no room` branch, my `rule2_hypothesis` would have returned **H_need** — "the
channel stays unused whatever the initialization" — because it tested "no arm reads". That contradicts the
frozen rule above it: SPEC §6 rule 1 says in its own words that an arm below the removal bar is *"no room",
not "does not read"*. H_need is a claim about arms that had room and did not read.

Fixed in the code, and this is a **bug fix rather than a rule change**: the frozen text already forbids the
reading my implementation would have produced. `rule2_hypothesis` now returns
`undecidable: no arm has room` when no arm clears the bar, reports `arms_with_room` and `arms_without_room`
beside the verdict, and reads H_need only from arms that had room. The offline gate now fires that branch and
the mixed case (one arm without room, one with) explicitly.

Found because the critic brief written before the arms ran named this exact failure — "no room must not be
read as does not read" — and then the arms produced it.

---

## 2026-09-10 — the paired comparison: opening the gate 28× changes nothing the action does

Both arms landed in rule 1's `no room` branch, so the ratio-based rule cannot say "reads" or "does not read".
It never forbade the question the arms were built for, though, and the design makes a stronger test available
than the ratios: **every arm ran the battery on the same 40 frames, with the same seeds and the same edits**,
so the effects are paired frame by frame. `scripts/depthopen_paired.py` takes the paired difference with a
frame bootstrap (2,000 resamples), in the checkpoint's own normalized pre-clip action units, absolute.

A3 (gate 0.5000002) minus A0 (gate 0.0179862) — a **28× difference** in the scale applied to the depth
positions' keys and values:

| edit | A3 | A0 | paired difference | 95 % interval | |
|---|---|---|---|---|---|
| remove the depth prefix | 0.022691 | 0.021700 | **+0.00257** | [−0.00053, +0.00428] | covers zero |
| shuffle all 100 cells | 0.001122 | 0.000963 | +0.00010 | [−0.0000031, +0.00031] | covers zero |
| one code everywhere | 0.003806 | 0.004737 | **−0.00102** | [−0.00123, −0.00068] | excludes zero, A3 **smaller** |
| seed floor (re-sample the noise) | 0.175484 | 0.187285 | −0.01939 | [−0.02429, −0.01035] | excludes zero, A3 quieter |
| RGB ceiling (another task's image) | 0.154942 | 0.170582 | −0.00340 | [−0.02710, +0.00942] | covers zero |
| identity replay | 0.000000 | 0.000000 | 0 | — | G-inject on both |

**The gate is not the bottleneck.** Multiplying what the depth prefix contributes by 28 leaves the action's
dependence on that prefix where it was: removing the prefix entirely moves the action 0.0227 with the gate
open and 0.0217 with it nearly shut, and the paired interval on that difference covers zero. The only
difference that excludes zero points the other way — with the gate open, a constant grid perturbs the action
*less*. Attention agrees with the actions: 0.146 of the expert's cross-attention mass on the depth positions
for A3 against 0.144 for A0, both about 0.85× uniform.

**What this is and is not.** It is a matched, paired statement about two arms trained identically on 10,400
samples, and it is the finding this budget can support. It is **not** a statement about a competent policy:
A0 scores 0 successes in its first 19 LIBERO episodes, so nothing here says what an opened gate would do to a
policy that can actually do the task. The right way to read it is the makers' own decision problem — if the
gate were the only thing standing between the expert and the depth channel, opening it would change the
action, and at this scale it does not.

---

## 2026-09-10 — the reference row: MolmoAct2's first LIBERO-plus camera number

`r5/released/camera/1`. The released `MolmoAct2-Think-LIBERO`, one trial per task as the benchmark's protocol
states, on the banked 200-task stratified camera-viewpoint sample, 45 s per task:

| | success |
|---|---|
| **overall** | **67.5 % [60.7, 73.6]** (135/200) |
| level 1 | 88 % (22/25) |
| level 2 | 84 % (38/45) |
| level 3 | 76 % (31/41) |
| level 4 | 72 % (21/29) |
| level 5 | **38 %** (23/60) |
| libero_spatial | 76 % (41/54) |
| libero_goal | 74 % (35/47) |
| libero_object | 71 % (34/48) |
| libero_10 | 49 % (25/51) |

**Why this row matters on its own.** LIBERO-plus publishes camera-dimension numbers for π₀ (13.8 %), π₀-Fast
(65.1 %), OpenVLA-OFT (56.4 %) and OpenVLA-OFT after mixed fine-tuning (92.8 %), and **no MolmoAct number
exists**. This is one, and it puts the released checkpoint above π₀-Fast and OpenVLA-OFT on that dimension
without any perturbation-specific training.

**Stated with its protocol difference.** Their table is over the benchmark's full camera set (1,599 tasks);
this is a 200-task sample drawn once by seed, proportional across the five levels, so it estimates the same
quantity with a ±7-point interval rather than reproducing their denominator. The level curve is the more
robust part of the row: monotone from 88 % at L1 to 38 % at L5, and the hardest level is where more than half
the sample sits.

**It also settles what the arms cannot.** A depth-using policy's robustness to viewpoint was the study's
primary endpoint, and this row is the reference the arms were to be compared against. A0 scores 0 of its first
56 standard-LIBERO episodes, so that comparison is not available at this training scale — the row stands as a
measurement of the released checkpoint, not as a baseline for our arms.

---

## 2026-09-10 — the second reference row, and A4 reaches its readouts

`r5/released/layout/1`. The released checkpoint on the banked 200-task **object-layout** sample, one trial per
task, 39 s each: **86.5 % [81.1, 90.5]** (173/200). By level 87 / 92 / 90 / 85 / 76 %; by suite spatial 98,
object 89, libero_10 87, goal 76.

Beside the camera row (67.5 %), the two reference rows say the released policy is far more robust to where
the objects are than to where the camera is — the same ordering LIBERO-plus reports across models, now with a
MolmoAct number on both dimensions.

**A4's R1 is a null by construction and worth stating as one.** A4 trains with `--action_expert_depth_gate
=false`, so its exported checkpoint has **0 gate tensors** and the reader returns "no gate tensors in this
checkpoint". That is the arm where the depth prefix reaches the expert at full weight, with no scalar in the
way at all, and its R2 is the strongest form of the study's question: 1.0 against A3's 0.5 against A0's
0.018.

---

## 2026-09-10 — A4 closes the argument: 55× more depth, same action

A4 trains with no gate at all, so the depth prefix reaches the action expert at full weight. Its battery,
same 40 frames, same seeds, same edits, `remove` as `enable_depth_reasoning=False` because there is no gate
to zero:

| edit | A0 (gate 0.018) | A3 (gate 0.5) | A4 (no gate) |
|---|---|---|---|
| identity replay | 0.000000 | 0.000000 | 0.000000 |
| **shuffle all 100 cells** | **0.000963** | **0.001122** | **0.001037** |
| one code everywhere | 0.004737 | 0.003806 | 0.003954 |
| remove the prefix | 0.021700 (gate → 0) | 0.022691 (gate → 0) | 0.009437 (**no depth block**) |
| seed floor | 0.187285 | 0.175484 | 0.190191 |
| RGB ceiling | 0.170582 | 0.154942 | 0.174986 |

**The cross-arm number is the shuffle**, because it is the identical operation in all three arms. Paired on
the same frames:

| pair | shuffle difference | 95 % interval | |
|---|---|---|---|
| A3 − A0 (0.5 against 0.018) | +0.000103 | [−0.0000031, +0.00031] | covers zero |
| A4 − A0 (no gate against 0.018) | **+0.000077** | [+0.000028, +0.000170] | excludes zero |
| A4 − A3 (no gate against 0.5) | −0.000011 | [−0.00017, +0.000095] | covers zero |

So across a **55× range** in how much of the depth prefix reaches the expert — 0.018, 0.5, 1.0 — the action's
dependence on the grid's *content* moves by at most 8 % of a number that is itself 0.6 % of the seed floor.
The one interval that excludes zero (A4 over A0) is that 8 %.

**Two readings that would be wrong, and the numbers that forbid them.**

- *"Removing the prefix matters more in the gated arms, so the gate helps."* No: `remove` is a different
  operation in A4. For A0 and A3 it zeroes the gate, leaving all 102 depth positions in the sequence carrying
  nothing; for A4 it emits no depth block at all, so the sequence is shorter. That A0/A3 move more (0.022
  against 0.0094) says zeroed-but-present positions perturb the expert more than absent ones — a statement
  about sequence structure, not about depth content.
- *"A constant grid shows the gate working."* It shows the opposite ordering: the most closed arm responds
  most (A0 0.00474, A4 0.00395, A3 0.00381).

**A4's R3 is CANCELLED, and it is the gap POSTCHECK left open.** The attention probe hooks the depth-gate
entry point, and an arm with no gate never calls it, so `depth_mass` is null. POSTCHECK's `n2_base` failed the
same way on the un-gated base checkpoint. Measuring attention on a gate-less checkpoint needs a probe hooked
to the depth-token mask instead, which neither study has built.

---

## 2026-09-10 — G-known fails: 0 of 200

`r4/A0/1` finished the full standard-LIBERO grid — 4 suites × 10 tasks × 5 initial states, 200 episodes, 50 s
each — with the arm trained on 10,400 samples:

| suite | successes |
|---|---|
| libero_spatial | 0 / 50 |
| libero_object | 0 / 50 |
| libero_goal | 0 / 50 |
| libero_10 | 0 / 50 |
| **pooled** | **0 / 200** |

**G-known reads 0 of 10** on LIBERO-Object's episode-0 set against a floor of 8, and fails. Every episode ran
its full horizon; nothing partial, nothing intermittent.

So the arms cannot do the task, and every readout that compares *policies* rather than *mechanisms* is out of
reach at this budget: **H_better is cancelled**, R5 on the arms is not run, and the ±8-point collapse band in
R4 has nothing to be a band around. This is the pre-registered consequence, not a surprise — §5 wrote G-known
for exactly this, and the 2026-09-10 entry above recorded before any arm ran that H_open and H_need do not
need a competent policy while H_better does.

What survives the failure is everything mechanistic: R1 (the gate is set by the flag, not learned), R2 with
its room clause, the paired comparison across three gate strengths, R3's attention shares, and the two
reference rows measured on the released checkpoint, which is a policy that *can* do the task.

**F6 is not drawn.** SPEC §10's last figure is two rollout films of the same perturbed LIBERO-plus task under
A0 and A3 with the decoded depth grid inset. The arms' R5 is cancelled and both arms score 0 on standard
LIBERO, so the two films would show the same failure twice and say nothing about depth. The drawing code is
in place (`depthopen_figures.draw_f6`, delegating to DEPTHANCHOR's strip drawer) and the R5 job can capture a
film at a named sample index, so the figure is one job away if a future arm can do the task.

---

## 2026-09-10 — the critic pass, and what it changed

An independent model read the artifacts against the brief written before any arm ran
(`handoff/critic_prompt.md`). It recomputed rule 1 for all three arms clause by clause, checked each arm's
margin came from that arm's own file and that the three differ, verified G-inject and the equal budget field
by field, re-derived the paired shuffle differences from `r2_records_*.json` **with its own bootstrap**, and
recomputed both reference rows' rates and Wilson intervals from the rollout records. **Every load-bearing
number was confirmed**, including the conclusion of each interval.

It found three provenance gaps, all now fixed:

1. **`CLAIMS.md` was stale** — twelve lines still said `PLANNED` for measurements sitting in the artifacts.
   Retagged with the numbers, plus two new rows for the paired comparison the SPEC never named.
2. **The run-to-run flip rate was never banked.** The released checkpoint's camera row ran once, not the
   twice §9 asks for, because g6e capacity was short through the retry window. It is now recorded as
   CANCELLED with the reason rather than quietly missing, and the closeout says so under its limits. Rule 3
   was its only consumer and never fired.
3. **`r3_rows_<arm>.json` holds 2,000 of the 7,200 probe rows**, so re-deriving A0's attention median from
   that file alone gives 0.1398 rather than the 0.1441 computed from all of them. The artifact now states its
   own cap, and the closeout warns anyone re-deriving it.

It also caught a **number the study had left on the floor**: `realized_gate_on_frames` was null in every arm
because the job read the battery's diagnostics for it while the value lives on the per-call records. SPEC R1
asks for exactly that quantity — the gate the model actually computes on the 40 held-out frames — and it was
recovered from the banked records without a rerun: **A0 median 0.017951, A3 median 0.500048**, matching each
arm's weights-only reading to five decimals. And it corrected the brief itself, which had mis-grouped A4 as
"init bias −4.0" when A4 has no gate at all.

**A final self-check.** Twenty-two headline numbers in `CLOSEOUT.md` — every ratio, margin, rule verdict,
reference-row count and the 0/200 — were re-read programmatically from `results/verdict.json` and matched.

---

## 2026-09-10 — the doubling clause fires, and the gate still does not move

Amendment A3 pre-registered what to do if A0 fails G-known: double the budget once and re-run. A0 returned
**0 of 10**, so a diagnostic A0 was trained at **5,200 steps** — twice the arms' budget, 20,800 samples,
1.81 s/step — with a labelled checkpoint path so it could not overwrite the equal-budget one every comparison
in this study uses.

| | A0 at 2,600 steps | A0 at 5,200 steps |
|---|---|---|
| bias median | −4.0 | **−4.000002** |
| bias range | −4.00068 … −3.99877 | −4.00102 … −3.99816 |
| max abs move from init | 0.00123 | **0.00184** |
| gate at zero input | 0.017974 … 0.018008 | 0.017968 … 0.018019 |
| gate head weight L2 (median) | 0.00076 | 0.00102 |

**Doubling the budget doubles nothing that matters.** The median bias is unmoved to six decimals and the
worst-moving layer of 36 travels 0.0018 instead of 0.0012. Taking even that largest movement as a constant
rate — 0.0018 per 5,200 steps — a bias of −4.0 would need on the order of **ten million steps** to reach 0.
The gate does not drift open; it is placed by the flag and it stays.

The diagnostic's own G-known run (LIBERO-Object, episode 0 of each of the 10 tasks) is the last cell in
flight. Whatever it returns, the equal-budget comparison in `CLOSEOUT.md` is unchanged: the diagnostic exists
only to test A3's clause, and its checkpoint is banked separately under `seed20260909-steps5200`.

**And the doubled budget does not produce a working policy either.** The diagnostic A0 at 5,200 steps was run
on LIBERO-Object, episode 0 of each task, the same set G-known reads: **0 successes in 6 tasks**, every
episode running its full 220-step horizon at 41 s each. The run ended after 6 of the 10 tasks — the instance
stopped with the job's exit status 0 and no summary stage, so the cell is banked as an incomplete 6, not a
10. It is not re-run: A0 at the equal budget already scored **0 of 50** on this suite, and the diagnostic's
only job was to test A3's clause, which it did.

**So A3's doubling clause is spent.** Its text: "if A0 fails G-known at the first step budget, the budget is
doubled once, for every arm, and A0 is re-run. A second failure stops the study and reports the measurement."
The second failure is here, so no arm is retrained at 5,200 steps and H_better stays cancelled. What the
doubled run bought instead is the sharper statement about the gate: twice the training moves the worst layer's
bias from 0.0012 to 0.0018, and the median not at all.

---

## 2026-09-10 — closed

The last cell landed: **A3's standard-LIBERO row is 0/200**, 0 of 50 in each of the four suites, identical to
A0. The two arms fail the same way, which is all that row can say at a floor of zero.

Every cell the budget could reach is measured, `CLOSEOUT.md` carries the answer with the number that settles
it, the critic pass is done and its three findings adopted, and the report, the six figures and the claims
record are generated from the complete artifact set.

**The study in one line:** the gate is placed by a flag and never moves, and across a 55× range in how much
of the depth prefix reaches the action expert — 0.018, 0.5, none at all — the action's dependence on the
grid's content does not change.

**What it cost:** about 60 GPU-hours across `g6e.2xlarge`, `g6e.4xlarge` and one `g5.xlarge`, over roughly
fifteen wall-clock hours. The binding constraint was g6e **capacity**, not quota or money: every launch in
the second half needed a retry loop, and two cells — the second reference camera run, and arms A1 and A2 —
were lost to it rather than to a decision. Both are recorded as CANCELLED with the reason rather than
dropped.

Handoff at `handoff/2026-09-10_closed.md`.
