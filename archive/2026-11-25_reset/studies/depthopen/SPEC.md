# DEPTHOPEN — does letting the depth grid reach the action expert make a better policy?

## 0. Status, scope, and what "better" can mean here

- Status: **DRAFT pre-registration.** Freeze = tagged commit after the smoke run and the known-number
  reproduction, before any arm's decisive evaluation.
- Parents: `studies/depthanchor/` (the grid is causally inert in the released fine-tune),
  `studies/postcheck/` (the fine-tune's per-layer depth gate sits at its initialization sigmoid(−4) ≈ 0.018;
  the base `MolmoAct2-Think` has no gate; the published recipe sets none; the released fine-tune trains
  with 10 % of depth-code inputs replaced by random codes).
- **Scope statement, before anything else.** The released LIBERO fine-tune trained 10k steps at global batch
  32 on 8 GPUs. Our arms will train roughly 40× fewer samples on one L40S. So no arm here is compared with
  the released checkpoint; every comparison is between our own arms at equal steps, data and seed. The
  released checkpoint is a reference row, not a baseline. Standard LIBERO success is at 97–100 %, where a
  0.9-point difference needs about 4,700 episodes per arm; this study does not claim anything about it
  beyond "no collapse". The place where a depth-using policy could show as better is a perturbation
  benchmark with headroom, and that is the primary endpoint.

## 1. Question, hypotheses, refuting observations

**Question.** If fine-tuning lets the depth prefix reach the action expert, does the policy (a) read the
grid, and (b) become more robust where explicit depth could help, without losing standard LIBERO success?

| hypothesis | claim | refuted by |
|---|---|---|
| H_open | with the gate initialized open (bias 0, sigmoid 0.5) or absent, and no depth-code noise, fine-tuning leaves the channel open and the policy reads the grid: shuffle and removal edits move the action above the seed floor, and attention mass on depth positions rises | every arm's shuffle ratio below its own margin, or the open-initialized gates drifting toward closed |
| H_need | the channel stays unused whatever the initialization, because a fixed-camera tabletop does not need explicit depth | any arm reading the grid by rule 1 |
| H_better | a reading policy is more robust to camera-viewpoint and object-layout perturbations than the control fine-tune, and not worse on standard LIBERO beyond the noise band | camera-dimension success difference with a 95 % interval covering 0, or a standard-LIBERO drop beyond the band |
| H_harm (the boring one) | opening the channel lets monocular-depth errors into the action: under camera perturbation the reading policy is worse | the same measurement, opposite sign; reported in the same register |
| instrument | the fine-tune is broken, the injection path differs per arm, or the gate is not trainable under LoRA | gates G-known, G-inject, G-grad |

**Decision named.** If H_open holds and H_better holds: a one-line recipe change, gate init and no noise,
is worth the 4.4× inference cost of depth on this model, at least under perturbation. If H_open holds and
H_better fails or reverses: explicit depth from a monocular estimator is not the right intermediate for
this policy, and the makers' "interpretable intermediate" cannot be made useful by the gate alone. If
H_need: LIBERO cannot decide the question and a depth-demanding task family is required.

## 2. Arms

All from `allenai/MolmoAct2-Think` at the pinned revision, same LIBERO data with depth companions, same
steps, same seed, LoRA rank 64 on the VLM with the action expert fully trained (the makers' own guidance
for small datasets), `--enable_depth_reasoning=true`, actions continuous.

| arm | gate | gate init bias | depth-code input noise | what it is |
|---|---|---|---|---|
| A0 | on, per layer | −4.0 | 0.10 | the released condition, reproduced at our scale: the control |
| A1 | on, per layer | 0.0 | 0.10 | opened gate, noise as shipped |
| A2 | on, per layer | −4.0 | 0.00 | shipped gate, no noise |
| A3 | on, per layer | 0.0 | 0.00 | opened gate, no noise: the primary treatment |
| A4 | off | — | 0.10 | the base model's own architecture, prefix at full weight |

Two seeds per arm if the smoke run's timing allows; otherwise one seed and the limitation stated. The
primary contrast for H_open is A3 and A4 against A0; for H_better it is A3 against A0. A1 and A2 separate
the two ingredients if A3 reads and A0 does not.

## 3. Measurement

**R1 gate after training** (weights only, gated arms): per-layer sigmoid of bias, and the realized gate on
40 rendered frames, the POSTCHECK P1 instrument unchanged.

**R2 reads the grid** (each arm, the DEPTHANCHOR battery on the same 40 rendered frames from held-out
initial states, through the model's own adaptive-replay path): identity replay; 3 generator seeds; RGB
swap; 4 spatial shuffles; constant median code; removal, as gate forced to 0 for gated arms and
`enable_depth_reasoning=False` for A4. Per-frame medians, ratios to that frame's RGB ceiling and seed
floor, frame-bootstrap intervals. Margin m_arm = 95th percentile over frames of seed floor over RGB ceiling,
computed per arm from its own control cells.

**R3 attention on depth positions** (each arm): per-layer share of the action expert's cross-attention on
the 100 depth positions, the POSTCHECK N2 hook, 20 frames.

**R4 standard LIBERO** (each arm): 4 suites × 10 tasks × 5 episodes = 200 episodes per arm, Wilson
intervals. This is a collapse check only; the band is ±8 points on the pooled rate.

**R5 LIBERO-Plus, camera-viewpoint and object-layout dimensions** (A0, A3, and the released checkpoint as
reference; A4 if it reads): the benchmark's own task files, one trial per task as its protocol states, a
fixed stratified sample of 200 camera tasks and 200 layout tasks drawn once by seed across its five
levels. Success rate with Wilson interval; the A3 − A0 difference with a two-proportion 95 % interval; the
same per level, descriptive. Published headroom on the camera dimension: π₀ 13.8, π₀-Fast 65.1,
OpenVLA-OFT 56.4, OpenVLA-OFT after mixed fine-tuning 92.8; no MolmoAct number exists, so the released
checkpoint's row is measured first.

**Pairing and units.** R2 in the checkpoint's normalized pre-clip action units, as before. R4 and R5 are
success counts. Every number carries its interval; nothing is reported as a fraction of a margin.

## 4. Data and substrate

- Data: `allenai/MolmoAct2-LIBERO-Dataset`, a fixed episode subset drawn by seed, 400 episodes stratified
  by suite, about 65k frames. Row locations come from the data files' own `episode_index` and `index`
  columns, never from `meta/episodes` `data/file_index`, which POSTCHECK showed is off by one.
- Depth companions: the makers' `experiments/scripts/generate_depth_annotation.py` with Depth-Anything-V2
  ViT-B and `vae-final.pt`, on the subset only, on the instance. Output columns `depth_codes`,
  `buffer_codes`, `depth_updated_mask`. One frame's decoded codes are checked against the released
  fine-tune's own predicted grid on the same frame before training (agreement above the G1 bar of
  DEPTHANCHOR, Spearman 0.55 under shuffled bins).
- Training: `allenai/molmoact2` `experiments/launch_scripts/train_lerobot.py` at the pinned commit, one
  process, `--lora_enable=true --lora_rank=64 --ft_action_expert=true --device_batch_size` set by the smoke
  run, `--gradient checkpointing` as exposed, `--seq_len` from the data, the makers' parameter-group
  learning rates. The five arms differ only in `--action_expert_depth_gate`, `--action_expert_depth_gate_per_layer`,
  `--action_expert_depth_gate_init_bias`, `--depth_code_input_noise_rate`.
- Evaluation: the DEPTHANCHOR rollout loop for standard LIBERO; LIBERO-Plus installed as the drop-in
  replacement its repository describes, assets from its Hugging Face release, `num_trials_per_task = 1`.
- Instance: `g6e.2xlarge`. Fresh S3 prefix per attempt. Master seed banked.

## 5. Gates and controls

- **G-smoke.** 50 training steps of A3 on the instance: peak memory under 46 GB, seconds per step
  recorded, loss decreasing, checkpoint saved and reloadable through `predict_action`. Fails → LoRA rank
  or batch reduced and re-run; if nothing fits, the study stops and says so.
- **G-grad.** In the smoke run, the gate parameters receive nonzero gradient under LoRA mode and are in an
  optimizer group; the number of gate parameters with `requires_grad` equals 72 for gated arms. Fails →
  the gate is frozen by the LoRA wrapper, which is itself a finding about the released recipe, and the
  arms are re-specified with the gate explicitly trainable.
- **G-known.** A0 after the full step budget reaches at least 8 of 10 on LIBERO-Object under the 180°
  transform; else our fine-tune is broken and no arm is evaluated.
- **G-inject.** Identity replay reproduces each arm's own action to 1e-4 on every frame.
- **Room, per arm.** Removal over seed floor and RGB ceiling over seed floor, reported before rule 1 is
  read; an arm whose RGB ceiling is under 3× its seed floor is labelled "no room" and its R2 is
  descriptive only, the lesson of POSTCHECK's base-model cell.
- **Shuffle and constant-grid controls** carry the "reads as a map" versus "reads as a bag" distinction as
  before; target-versus-background cells are not run here, since the question is whether the channel
  opens, not where it points.
- **Seed control for R5.** The released checkpoint is evaluated twice on the same 200 camera tasks to
  bank the run-to-run flip rate before any arm difference is read.

## 6. Frozen decision rules (to be frozen after G-smoke, G-grad and the reference R5 row, before any arm's R2)

1. **Reads.** An arm reads the grid if the median over frames of shuffle over RGB ceiling exceeds m_arm
   with the bootstrap interval excluding m_arm, and removal over seed floor exceeds 3. An arm with removal
   over seed floor under 3 is "no room", not "does not read".
2. **H_open** holds if A3 or A4 reads and A0 does not. H_need holds if no arm reads. If A0 also reads at
   our scale, the released condition's inertness is a property of their training scale or data, and
   H_better is still evaluated.
3. **H_better** holds if, for the reading arm against A0, the camera-dimension success difference has a
   95 % two-proportion interval excluding 0 in the positive direction, exceeds the banked run-to-run flip
   rate, and the standard-LIBERO pooled rate is within 8 points of A0. H_harm holds on the negative
   direction under the same rule. Neither holds if the interval covers 0: reported as "no difference at
   n = 200".
4. Layout dimension and per-level results are descriptive.
5. No rule changes after unblinding; a rule found wrong gets a labelled exploratory addendum.

## 7. Power, stated before running

At success near 0.5 and n = 200, the standard error of a difference between two arms is about 5 points, so
rule 3 can detect a difference of roughly 10 points or more. Smaller true effects will read "no difference
at n = 200". Doubling to 400 camera tasks per arm halves the cost per point of resolution and is the
pre-declared extension if the interval is within 3 points of excluding 0.

## 8. Threats to validity

| threat | effect | mitigation |
|---|---|---|
| our scale is far below theirs | arms may all be weak | equal-budget comparison only; released checkpoint as reference row; G-known |
| LoRA freezes the gate | H_open unfalsifiable | G-grad before freeze |
| opened gate hurts through depth errors under perturbation | H_harm | pre-registered, same rule, opposite sign |
| depth companions computed on 180°-rotated dataset images | training and inference see the same orientation, so consistent | the one-frame agreement check against the released model's grid |
| LIBERO-Plus environment differs from the DEPTHANCHOR loop | rollout counts not comparable across evaluators | the released checkpoint run through both; standard LIBERO only through ours |
| single seed | arm differences may be seed noise | two seeds if timing allows; else stated |
| the reading arm reads "as a bag" only | H_better may hold for a non-geometric reason | shuffle versus constant grid reported per arm |

## 9. Runbook

1. Worktree `../interp_research-depthopen`, branch `depthopen`, `.pgvenv` recreated. Seed the base
   checkpoint if absent. Draw the episode subset and the 200-task camera and layout samples by seed; bank.
2. Depth companions on the subset; the one-frame agreement check.
3. G-smoke and G-grad on A3. Timing sets steps and seeds.
4. Reference row: released `MolmoAct2-Think-LIBERO` on the 200 camera tasks, twice; on the 200 layout
   tasks once. Bank the flip rate.
5. Freeze tag.
6. Train A0 and A3 first; G-known on A0; R1, R2, R3 on both; unblind rule 1 and rule 2 for these two.
7. R4 and R5 on A0 and A3. Then A4, A1, A2 in that order, each through R1–R4; R5 on A4 only if it reads.
8. Fill the grid. Different-model critic. Write-up.

## 10. Artifacts and figures

Samples per arm per readout as in DEPTHANCHOR. Figures: gate value per layer per arm (bar per layer, five
arms); the shuffle, constant and removal ratios per arm against each arm's own floor and margin; attention
share on depth positions per layer per arm; standard LIBERO by suite per arm; LIBERO-Plus camera success
by level per arm with intervals; two rollout films of the same perturbed task under A0 and A3 with the
decoded depth grid inset.

## 11. Prediction grid (filled at unblinding)

| clause | H_open predicts | H_need predicts | observed |
|---|---|---|---|
| A3 gates after training | median sigmoid stays above 0.3 | drifts below 0.1 | |
| A3 shuffle over ceiling vs m | above | below | |
| A4 shuffle over ceiling vs m | above | below | |
| A0 shuffle over ceiling vs m | below | below | |
| A3 attention share on depth vs A0 | higher | equal | |
| A3 − A0 camera success | H_better: positive, H_harm: negative | 0 | |
| A3 − A0 standard LIBERO | within 8 | within 8 | |

Director's prior, recorded now: H_open likely for A4 and A3 on rule 1; H_better uncertain, with a real
chance of H_harm on camera perturbation because the monocular estimator's depth changes with viewpoint
in ways the training never showed the expert.

## 12. Budget

| item | estimate |
|---|---|
| depth companions on 65k frames | 1–2 GPU-hours |
| smoke and grad checks | 0.5 GPU-hours |
| five arms, one seed, at the step count the smoke run allows | 8–12 GPU-hours; double for two seeds |
| R1–R3 per arm | 0.4 GPU-hours × 5 |
| R4 standard LIBERO, 200 episodes per arm | ~2 GPU-hours × 5 |
| R5 camera and layout, 400 tasks per evaluated model, three models plus the repeat | ~4 GPU-hours × 4 |
| total, one seed | about 40 GPU-hours over five or six sessions |
