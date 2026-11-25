# POSTCHECK — verify every sentence before it is posted, and run the three cells that could change it

## 0. Status, purpose, rules

- Status: **DRAFT pre-registration.** Freeze = tagged commit before cell N1 runs.
- Purpose: a public message to the MolmoAct2 authors will carry five factual claims. Each is re-measured here
  from a fresh download, with fresh code where the claim allows it, on our own instance, independently of the
  DEPTHANCHOR records. A claim that does not reproduce is not posted. Three further cells run first because
  their outcome changes what the message should say.
- Parents: `studies/depthanchor/` (closed; verdict H_epi; review defects listed in this session's record),
  `studies/nomix/NOTES.md` §9.
- Rules: own worktree `../interp_research-postcheck`, branch `postcheck`. `studies/depthanchor/` is read-only.
  Laptop is a control plane; every download, forward pass and parquet scan runs on an instance through
  `./infra/aws_pg/pg`. Fresh S3 prefix per attempt. Every number below is written from a `metrics.json`; a
  sentence with no artifact is not posted.

## 1. Facts established from the released files (read in this session, cite as such)

| fact | source | exact reading |
|---|---|---|
| the released LIBERO fine-tune has a per-layer depth gate | `allenai/MolmoAct2-Think-LIBERO/config.json` | `action_expert_depth_gate: true`, `..._per_layer: true`, `..._init_bias: -4.0` |
| the base Think checkpoint has no gate | `allenai/MolmoAct2-Think/config.json` | `action_expert_depth_gate: false`, `..._per_layer: false` |
| the published depth fine-tuning command sets no gate flag | `allenai/molmoact2` `experiments/README.md`, "Depth Fine-Tuning" block and the DROID depth command | flags listed: `--enable_depth_reasoning=true --num_depth_tokens=128 --num_depth_tokens_per_image=100 --depth_code_input_noise_rate=0.1 --style_robot_*`; no `--action_expert_depth_gate` |
| the training script defaults the gate off | `experiments/launch_scripts/train_lerobot.py` | `--action_expert_depth_gate` default `False`, `--action_expert_depth_gate_init_bias` default `-4.0`, `--depth_code_input_noise_rate` default `0.0` |
| the gate is a linear layer plus sigmoid on the depth positions' keys and values | `modeling_molmoact2.py` lines 2797–2841, 2990–3018 | `nn.Linear(llm_kv_dim, 1)` per layer, bias reset to the init value, `torch.sigmoid(gate_logits)` |
| the paper's own wording | arXiv 2605.02881 | "The gate is initialized with bias −4, so fine-tuning begins close to the standard action-conditioning path and learns how strongly each expert layer should use the depth prefix." |
| the base checkpoint's normalization tags | `allenai/MolmoAct2-Think/norm_stats.json` | `franka_molmoact, franka_droid, google_robot_fractal, widowx_bridge, so100_so101_molmoact2, google_robot_bc_z, yam_dual_molmoact2`; no `libero` |
| dataset metadata layout | HF tree of `allenai/MolmoAct2-LIBERO-Dataset` | `meta/info.json` (2,653 B), `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/chunk-000/file-000.parquet` (973 kB); data at `data/chunk-000/file-{000..377}.parquet` |

So the sequence, as released: post-training conditioned the action expert on the depth prefix at full weight;
the LIBERO fine-tune wrapped that prefix in a gate initialized at sigmoid(−4) ≈ 0.018 and, by DEPTHANCHOR's
measurement, never opened it. Whether the un-gated post-trained model reads the grid is unknown and is cell N1.

## 2. The claims, each with its verification and its kill condition

Every verification runs on a fresh `snapshot_download` at a pinned revision, recorded with the cell.

**P1 — the gate never trained.** Post wording: "In `MolmoAct2-Think-LIBERO`, the action expert's per-layer
depth gate (`action_expert_depth_gate`, init bias −4) is still within 0.003 of sigmoid(−4) in all 36 layers."
- Verification, weights only, CPU instance: read every `action_expert_depth_gate.*.bias` and `.weight` from the
  safetensors with `safetensors.safe_open`; report per-layer bias, `‖weight‖₂`, and `‖weight‖₂ · median ‖kv‖`
  on 20 real frames' depth-position keys and values so the realized gate output, not only the bias, is stated.
  New code, about 60 lines, independent of DEPTHANCHOR's loader.
- Kill: any layer with realized median gate above 0.05, or any bias more than 0.1 from −4.0. Then the post
  says how many layers moved and by how much, or is dropped.
- Also bank the same read on `allenai/MolmoAct2-Think` (expected: no gate tensors) and on every other
  released Think fine-tune found in the `allenai` collection, so the sentence "in all released Think
  fine-tunes" can be said or not.

**P2 — the fine-tune introduced the gate; the published recipe does not.** Post wording: "The base
`MolmoAct2-Think` has `action_expert_depth_gate: false`; the LIBERO fine-tune has it `true` per layer at
init −4; the published depth fine-tuning command sets no gate flag."
- Verification: the three files in §1, re-fetched at pinned revisions, plus a search of the repository's
  git history and open issues for `action_expert_depth_gate`.
- Kill: a commit, README line or config in the repository that sets the gate for the LIBERO fine-tune.
  Then the wording becomes "the LIBERO recipe sets the gate; the DROID example does not."

**P3 — the grid is inert at inference on the released fine-tune.** Post wording: "Scrambling all 100 depth
cells at inference moves the action command by about 0.1% of what changing the camera image moves it, on
LIBERO frames the model had not seen."
- Verification: DEPTHANCHOR measured this on 120 training frames. Here it is repeated on **rendered frames
  from fresh simulator rollouts**, which the checkpoint never saw: 40 frames, 10 per suite, taken at steps
  0, 20, 40 of held-out-seed episodes under the measured 180° transform. Cells per frame: identity replay;
  3 generator seeds; RGB swap with another task's rendered frame; 4 spatial shuffles; constant median code;
  gate forced to 0. Same injection path, same units, own margin.
- Kill: median shuffle ÷ RGB-swap above 0.01 on rendered frames, ten times the dataset value. Then the post
  gives the rendered number and drops "not seen".

**P4 — the dataset's episode metadata does not locate rows.** Post wording: "In
`MolmoAct2-LIBERO-Dataset`, `meta/episodes` `data/file_index` is wrong for 372 of 1,693 listed episodes,
and 3 listed episodes are absent from the 378 data files."
- Verification, CPU instance, new code: read `meta/episodes/chunk-000/file-000.parquet` and `meta/info.json`;
  scan all 378 `data/chunk-000/file-*.parquet` reading only `episode_index`, `frame_index`, `index`,
  `task_index`; for every listed episode compare the file that actually holds its rows with
  `data/file_index`, and `dataset_from_index` and `length` with the rows' `index` span. Report the four
  counts: episodes listed, episodes present, `file_index` mismatches, `from_index`/`length` mismatches, and
  the identities of the absent episodes.
- Kill: counts differ from 372 and 3. Then the post carries the recounted numbers. If mismatches are 0 the
  claim is dropped and DEPTHANCHOR's D-14 is retagged.
- Also check `info.json`'s episode and frame totals against the scan (DEPTHANCHOR read 1,693 / 273,465
  listed against 1,690 / 273,083 present).

**P5 — the dataset images are the 180° rotation of the raw simulator buffer.** Post wording: "Images in
`MolmoAct2-LIBERO-Dataset` are the 180° rotation of the raw LIBERO render buffer, which the metadata does not
state; the released policy succeeds under that transform and fails under the raw one."
- Verification: two independent instruments, both new code. (a) Direct image match: for 20 episodes, render
  the task's scene from the LIBERO benchmark's shipped initial states and compare with the dataset's first
  frame under the four transforms by normalized pixel correlation; DEPTHANCHOR found the dataset episodes do
  not start from the shipped init states, so this may fail to match, and that outcome is recorded rather
  than forced. (b) Policy arbiter: `MolmoAct2-Think-LIBERO` on LIBERO-Object, 10 episodes under each of the
  four transforms of the render feed; the transform that reaches the card's ceiling is the dataset's.
- Kill: the arbiter passes under a transform other than 180°, or two transforms pass. Then no orientation
  sentence is posted.

**P6 — the paper's +0.9 is inside its own noise.** Not posted. It is arithmetic on their Table, and a public
message that opens with it reads as an attack. It stays in the write-up with the standard-error calculation
shown.

## 3. Cells that could change the message, run before any post

**N1 — does the un-gated post-trained model read its grid?** The decisive new cell. Same edit battery as P3
on `allenai/MolmoAct2-Think` (no gate; prefix enters at full weight), on the same 40 rendered frames plus
the 120 DEPTHANCHOR dataset frames. There is no LIBERO tag in its `norm_stats.json`; two normalizations are
run and both banked: the `franka_molmoact` tag (delta end-effector, horizon 10) and the LIBERO tag copied
from the fine-tune's file. The readout is within-model, so the tag choice cannot create a difference between
edits; success is not measured for the base. "Delete the prefix" here means `enable_depth_reasoning=False`.
- Registered readings. If the base's shuffle ÷ RGB-swap clears its own margin, the LIBERO fine-tune's gate
  closed a channel that post-training had trained open, and the message to the authors becomes "your
  fine-tune recipe disables the depth reading your post-training learned", which is a finding they can act
  on. If the base does not read it either, the prefix was inert before the gate existed, and the gate is
  incidental. Either way the message changes; the current draft is wrong under the first outcome.
- Cost: seed one 21.8 GB checkpoint; ~160 frames × 12 calls ≈ 0.6 GPU-hours.

**N2 — where the action expert's attention goes.** Per layer, the share of cross-attention mass on the 100
depth positions against the image positions and the prompt, for the fine-tune and for the base, on the same
frames. A forward hook on `_prepare_kv_context` and the cross-attention weights; about 80 lines. Reading:
near-zero mass on depth positions in the fine-tune says the channel was never routed; substantial mass with
no output effect says the values carry nothing. Cost: 0.3 GPU-hours. Not posted; it is what the write-up
says about mechanism.

**N3 — what the shipped adaptive mode actually generates.** DEPTHANCHOR did not bank the number of
regenerated cells per call. Re-run the normal arm on 10 LIBERO-Object episodes with the update mask logged
per call: distribution of regenerated cells, seconds per call, and the share of calls that regenerate zero
cells. This is the number behind "100 of 102 tokens" and it is not yet measured in the shipped mode. Cost:
0.3 GPU-hours.

## 4. Controls and gates

- Every P3 and N1 frame carries identity replay (must reproduce to 1e-4), the seed floor, and the RGB
  ceiling; ratios are per-frame medians as in DEPTHANCHOR.
- P1's realized-gate read is the positive control for the weights read: the same code on a tensor of
  zeros must return sigmoid(bias) exactly.
- P4's scanner is checked on a synthetic three-file dataset with one planted mismatch and one planted
  absent episode before it touches the real files.
- P5(b)'s arbiter reproduces the known number: 180° must give at least 8 of 10 on LIBERO-Object, else the
  environment is not the one DEPTHANCHOR validated and nothing else in P5 is trusted.

## 5. Runbook

1. Worktree, branch, `.pgvenv` recreated. Seed `allenai/MolmoAct2-Think` and pin both checkpoints' revisions.
2. CPU cells first, one instance: P1 weights read on both checkpoints; P4 scanner (synthetic test, then real).
3. Render cell: fresh rollouts under the 180° transform to bank the 40 rendered frames; P5(b) arbiter in the
   same job; P5(a) image match.
4. Freeze tag. N1 on the base; P3 on the fine-tune; N2 hooks on both; N3.
5. Fill §6. A different model reads the artifacts. Then, and only then, the post is written from §6.

## 6. Results table (empty until measured)

| claim or cell | measured | matches the draft wording | post as written / reword / drop |
|---|---|---|---|
| P1 gate bias and realized gate, 36 layers | | | |
| P1 other Think fine-tunes | | | |
| P2 recipe versus config | | | |
| P3 shuffle ÷ RGB on rendered frames | | | |
| P4 file_index mismatches, absent episodes | | | |
| P5 transform, arbiter and image match | | | |
| N1 base model shuffle ÷ RGB | | | |
| N2 attention share on depth positions | | | |
| N3 regenerated cells per call | | | |

## 7. What is not posted, whatever the results

The closed-loop episode counts (40 per arm cannot separate anything); "the monitor is useless" (say "the
grid does not affect the action at inference"); any generalization beyond this checkpoint and LIBERO; the
+0.9 arithmetic. The message leads with P1 and P2, which the authors can check in a minute, then P4 and P5,
which cost them nothing to fix, then P3 with its scope, then the link.

## 8. Budget

| item | cost |
|---|---|
| seed base checkpoint | 21.8 GB, one small instance-hour |
| P1, P4 | CPU, under one instance-hour |
| render cell and P5 | ~1 GPU-hour |
| N1, P3, N2, N3 | ~1.5 GPU-hours |
| total | about 3 GPU-hours, two sessions |
